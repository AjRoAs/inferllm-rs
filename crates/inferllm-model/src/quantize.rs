//! GPTQ and AWQ for these models. The algorithms are forja's ([`forja::calibrate`]); here is what
//! depends on the model: which layers share an input and what comes before them.

use crate::Model;
use crate::model::{Attention, Feed, Flow, Layer, Linear, Mixer, NormKind, observe};
use crate::source::{hugging_face_name, without_head};
use forja::calibrate::{Gptq, Gram, Groups, awq_clip, awq_scales};
use forja::io::Weight;
use forja::nn::{Checkpoint, JsonValue, Param, QuantLinear};
use forja::{Error, Result, Tensor, no_grad};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug)]
pub enum Method {
    Gptq(Gptq),
    Awq(Groups),
}

impl Method {
    fn checkpoint(&self) -> Checkpoint {
        match self {
            Method::Gptq(_) => Checkpoint::Gptq,
            Method::Awq(_) => Checkpoint::Awq,
        }
    }
    /// What `config.json` says of the result.
    pub fn config(&self) -> JsonValue {
        without_head(match self {
            Method::Gptq(g) => g.config(),
            Method::Awq(g) => g.awq_config(),
        })
    }
}

/// Quantizes the layers of `model`, which keeps the result, with the text in `chunks` as
/// calibration data. Returns the tensors that change, on the CPU and with the names of Hugging
/// Face. The embedding and the output matrix stay as they are. `each` is called after every layer.
///
/// The text goes through one layer at a time, all of it in the memory of the device: 4 bytes per
/// token and value of the hidden state, and with AWQ also those of the feed-forward layer.
pub fn quantize(
    model: &mut Model,
    chunks: &[Vec<u32>],
    method: Method,
    mut each: impl FnMut(usize),
) -> Result<BTreeMap<String, Tensor>> {
    model.continues()?;
    let c = &model.config;
    if c.delta.is_some() || c.recurrent.is_some() || c.moe.is_some() || c.latent.is_some() || c.looped.is_some() {
        let why = "GPTQ and AWQ of a model with linear or latent attention, Mamba or MoE are not supported";
        return Err(Error::Format(why.into()));
    }
    if c.value_norm || c.sharing > 0 || c.layer_inputs > 0 {
        return Err(Error::Format("GPTQ and AWQ of a model whose layers share caches, normalize the values or get more than the state are not supported".into()));
    }
    let like_llama = c.flow == Flow::Serial && c.norm == NormKind::Rms && c.norm_before && !c.named_by_place;
    if !like_llama || !c.gated || c.clamp.is_some() {
        let why = "GPTQ and AWQ need RMSNorm before attention and before a feed-forward layer with a gate";
        return Err(Error::Format(why.into()));
    }
    no_grad(|| {
        let mut states: Vec<Tensor> = chunks.iter().map(|c| model.embed(c)).collect();
        let mut out = BTreeMap::new();
        for i in 0..model.layers.len() {
            let mut layer = model.layers[i].clone();
            states = match method {
                Method::Gptq(gptq) => gptq_layer(model, &mut layer, states, gptq)?,
                Method::Awq(groups) => awq_layer(model, &mut layer, states, groups, &mut out)?,
            };
            for l in layer.linears() {
                out.extend(tensors(&model.config.arch, l, method.checkpoint())?);
            }
            model.layers[i] = layer;
            each(i);
        }
        Ok(out)
    })
}

/// The tensors of a quantized layer.
fn tensors(arch: &str, l: &Linear, checkpoint: Checkpoint) -> Result<BTreeMap<String, Tensor>> {
    let Weight::Blocks(weight) = &l.weight else {
        unreachable!("{} was quantized", l.name);
    };
    let layer = QuantLinear {
        weight: weight.clone(),
        bias: l.bias.as_ref().map(Param::new),
    };
    let name = hugging_face_name(arch, &l.name).expect("the layers have names");
    layer.save(name.strip_suffix(".weight").unwrap(), checkpoint)
}

/// Rounds the matrices in the order they run, each group with the inputs that the ones before it
/// give once rounded. Returns the outputs of the rounded layer.
fn gptq_layer(
    model: &Model,
    layer: &mut Layer,
    states: Vec<Tensor>,
    gptq: Gptq,
) -> Result<Vec<Tensor>> {
    // Those of a group have the same input.
    for group in [
        &["attn_q", "attn_k", "attn_v"][..],
        &["attn_output"],
        &["ffn_gate", "ffn_up"],
        &["ffn_down"],
    ] {
        let first = layer.linear(group[0]).name.clone();
        let mut gram = Gram::new();
        for x in &states {
            let see = |name: &str, x: &Tensor| {
                if name == first {
                    gram.add(x);
                }
            };
            observe(see, || model.through(layer, x));
        }
        for name in group {
            let l = layer.linear(name);
            l.weight = gptq.quantize(&l.weight.tensor(), &gram)?.into();
        }
    }
    Ok(states.iter().map(|x| model.through(layer, x)).collect())
}

/// Every `step`-th row of some inputs, so that about 512 are left.
fn sample(inputs: &[Tensor]) -> Tensor {
    const ROWS: usize = 512;
    let all: usize = inputs.iter().map(|x| x.shape()[0]).sum();
    let step = (all / ROWS).max(1);
    let mut at = 0;
    let mut parts = Vec::new();
    for x in inputs {
        let rows = x.shape()[0];
        let some: Vec<u32> = (0..rows)
            .filter(|r| (at + r) % step == 0)
            .map(|r| r as u32)
            .collect();
        if !some.is_empty() {
            parts.push(x.select(&some));
        }
        at += rows;
    }
    Tensor::cat(&parts.iter().collect::<Vec<_>>(), 0)
}

/// Mean of the magnitudes of each input.
fn magnitudes(inputs: &[Tensor]) -> Tensor {
    let means: Vec<Tensor> = inputs.iter().map(|x| x.abs().mean_axis(0)).collect();
    let all = Tensor::cat(&means.iter().collect::<Vec<_>>(), 0).mean_axis(0);
    all.reshape(&[all.len()])
}

/// Mean square of the differences between what `run` gives for each input and `exact`.
fn distance(inputs: &[Tensor], exact: &[Tensor], run: impl Fn(&Tensor) -> Tensor) -> f64 {
    let one = |(x, y): (&Tensor, &Tensor)| (&run(x) - y).square().mean();
    let each: Vec<Tensor> = inputs
        .iter()
        .zip(exact)
        .map(|p| one(p).reshape(&[1]))
        .collect();
    // Read once, not after every text.
    Tensor::cat(&each.iter().collect::<Vec<_>>(), 0)
        .mean()
        .item() as f64
}

/// The attention of a layer: [`quantize`] refuses models with layers of another kind.
fn attention(layer: &mut Layer) -> &mut Attention {
    match &mut layer.mixer {
        Mixer::Attention(a) => a,
        Mixer::Delta(_) | Mixer::Recurrent(_) | Mixer::Latent(_) => unreachable!("refused before"),
    }
}

/// The steps of AWQ: factors from what the original layer does, the largest weights clipped, and
/// everything rounded. Returns the outputs of the original layer.
fn awq_layer(
    model: &Model,
    layer: &mut Layer,
    states: Vec<Tensor>,
    groups: Groups,
    out: &mut BTreeMap<String, Tensor>,
) -> Result<Vec<Tensor>> {
    const NAMES: [&str; 4] = ["attn_q", "attn_output", "ffn_gate", "ffn_down"];
    let wanted = NAMES.map(|n| layer.linear(n).name.clone());
    let mut inputs: [Vec<Tensor>; 4] = Default::default();
    let see = |name: &str, x: &Tensor| {
        if let Some(i) = wanted.iter().position(|n| n == name) {
            inputs[i]
                .push(x.reshape(&[x.len() / x.shape()[x.rank() - 1], x.shape()[x.rank() - 1]]));
        }
    };
    let outputs = observe(see, || {
        states.iter().map(|x| model.through(layer, x)).collect()
    });
    drop(states);

    let mut original = layer.clone();
    let whole = attention(&mut original).clone();
    let search = |names: &[&str], x: &[Tensor], run: &dyn Fn(&Layer, &Tensor) -> Tensor| {
        let mut trial = original.clone();
        let weights: Vec<Tensor> = names
            .iter()
            .map(|n| trial.linear(n).weight.tensor())
            .collect();
        let exact: Vec<Tensor> = x.iter().map(|x| run(&original, x)).collect();
        awq_scales(
            groups,
            &weights.iter().collect::<Vec<_>>(),
            &magnitudes(x),
            |rounded| {
                for (name, w) in names.iter().zip(rounded) {
                    trial.linear(name).weight = w.clone().into();
                }
                distance(x, &exact, |x| run(&trial, x))
            },
        )
    };
    let query = search(&["attn_q", "attn_k", "attn_v"], &inputs[0], &|l, h| {
        model.attend(attention(&mut l.clone()), l.window, h)
    })?;
    // Values repeated for several heads cannot take a factor per input of the output matrix.
    let square = whole.v.as_ref().expect("refused before").weight.shape() == whole.out.weight.shape();
    let output = match square {
        true => Some(search(&["attn_output"], &inputs[1], &|l, x| {
            attention(&mut l.clone()).out.forward(x)
        })?),
        false => None,
    };
    let feed = search(&["ffn_gate", "ffn_up"], &inputs[2], &|l, h| {
        model.config.feed(l, h)
    })?;
    let down = search(&["ffn_down"], &inputs[3], &|l, x| match &l.feed {
        Feed::Dense { down, .. } => down.forward(x),
        _ => unreachable!("refused before"),
    })?;

    // Each factor goes into a weight, and out of what makes its input.
    let into = |l: &mut Linear, s: &Tensor| l.weight = (&l.weight.tensor() * s).into();
    let out_of = |l: &mut Linear, s: &Tensor| {
        l.weight = (&l.weight.tensor() / &s.reshape(&[s.len(), 1])).into();
        l.bias = l.bias.as_ref().map(|b| b / s);
    };
    for (norm, s) in [(&mut layer.attn_norm, &query), (&mut layer.ffn_norm, &feed)] {
        let norm = norm.as_mut().expect("refused before");
        norm.scale = &norm.scale / s;
    }
    let mixer = attention(layer);
    for l in [Some(&mut mixer.q), mixer.k.as_mut(), mixer.v.as_mut()].into_iter().flatten() {
        into(l, &query);
    }
    if let Some(s) = &output {
        out_of(mixer.v.as_mut().expect("refused before"), s);
        into(&mut mixer.out, s);
    }
    let Feed::Dense { gate: Some(gate), up, down: ffn_down } = &mut layer.feed else {
        unreachable!("refused before");
    };
    for l in [&mut *gate, &mut *up] {
        into(l, &feed);
    }
    out_of(up, &down);
    into(ffn_down, &down);
    for (name, norm) in [("attn_norm", &layer.attn_norm), ("ffn_norm", &layer.ffn_norm)] {
        let norm = &norm.as_ref().expect("refused before").scale;
        let prefix = wanted[0].strip_suffix("attn_q.weight").unwrap();
        let arch = &model.config.arch;
        let name = hugging_face_name(arch, &format!("{prefix}{name}.weight")).unwrap();
        let norm = norm.to_device(&forja::Device::cpu());
        let offset = crate::arch::named(arch).map_or(0.0, |a| a.norm_offset);
        out.insert(name, if offset != 0.0 { &norm - offset } else { norm });
    }

    let factors = [Some(&query), output.as_ref(), Some(&feed), Some(&down)];
    let samples: Vec<Tensor> = inputs
        .iter()
        .zip(factors)
        .map(|(x, s)| s.map_or_else(|| sample(x), |s| &sample(x) / s))
        .collect();
    drop(inputs);
    for l in layer.linears_mut() {
        // Clipping queries and keys changes their products too much.
        let x = match l.name.rsplit('.').nth(1).unwrap() {
            "attn_q" | "attn_k" => None,
            "attn_v" => Some(&samples[0]),
            "attn_output" => Some(&samples[1]),
            "ffn_down" => Some(&samples[3]),
            _ => Some(&samples[2]),
        };
        let mut w = l.weight.tensor();
        if let Some(x) = x {
            w = awq_clip(groups, &w, x)?;
        }
        l.weight = groups.round(&w)?.into();
    }
    Ok(outputs)
}
