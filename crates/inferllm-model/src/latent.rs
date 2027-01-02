//! Multi-head latent attention, that of DeepSeek V2, V3 and R1 and of Mistral 4: see [`crate::arch`] for the names and
//! `forja::nn::LatentAttention` for the layer to train.
//!
//! Keys and values of all the heads come from a small latent, which is all that the cache has. Each query goes down to the
//! latent, as in llama.cpp, and not the latent of every position up to the heads: `q . (K l) = (q K) . l`.

use crate::model::{Config, Linear, Reader, Shares, Tables};
use forja::io::Weight;
use forja::nn::{AttentionOptions, Yarn};
use forja::{DType, Error, Result, Tensor};

/// The sizes of the attention of DeepSeek.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentShape {
    /// Values of the latent.
    pub rank: usize,
    /// Those of a value in each head.
    pub value: usize,
    /// YaRN's `mscale_all_dim`: with YaRN the scores are multiplied by the square of the magnitude that it gives.
    pub growth: f32,
}

#[derive(Clone)]
pub(crate) struct Latent {
    /// What makes the latent of the queries, and its norm, if they have one.
    down: Option<(Linear, Tensor)>,
    q: Linear,
    /// The latent, and the part of the keys that rotates, which is the same for all the heads.
    kv: Linear,
    norm: Tensor,
    /// Of each head: from the part of a query that does not rotate to the latent, and from the latent to a value.
    keys: Vec<Linear>,
    values: Vec<Linear>,
    pub out: Linear,
}

impl Latent {
    pub fn load(w: &Reader, i: usize, c: &Config) -> Result<Latent> {
        let p = |s: &str| format!("blk.{i}.{s}.weight");
        let l = c.latent.expect("it has latent attention");
        let plain = c.head_dim - c.rope.dims;
        let norm = |s: &str| Ok::<_, Error>(w.tensor(&p(s))?.to_dtype(DType::F32));
        let check = |t: &Weight, name: &str, want: &[usize]| match t.shape() == want {
            true => Ok(()),
            false => Err(Error::Format(format!("{} is {:?}, and not {want:?}", p(name), t.shape()))),
        };
        let named = |name: &str, weight: Weight| Linear { name: p(name), weight, bias: None };
        let (keys, values) = if w.contains(&p("attn_k_b")) {
            let all = |name: &str, want: [usize; 3]| -> Result<Vec<Linear>> {
                let t = w.tensor(&p(name))?;
                check(&t.clone().into(), name, &want)?;
                Ok((0..c.heads).map(|h| named(name, t.narrow_stored(h, 1).squeeze(&[0]).into())).collect())
            };
            (all("attn_k_b", [c.heads, l.rank, plain])?, all("attn_v_b", [c.heads, l.value, l.rank])?)
        } else {
            // The files of Hugging Face and the first ones of llama.cpp have both in one matrix.
            let both = w.weight(&p("attn_kv_b"))?;
            check(&both, "attn_kv_b", &[c.heads * (plain + l.value), l.rank])?;
            if matches!(both, Weight::Lora(_)) {
                return Err(Error::Format(format!("an adapter of {} is not supported", p("attn_kv_b"))));
            }
            let each = |h: usize| {
                let at = h * (plain + l.value);
                // shortcut: those of the keys are used the other way round, which opens them in F32 if they are quantized.
                let key = both.rows(at, plain)?.tensor().to_dtype(DType::F32).transpose(0, 1);
                Ok((named("attn_k_b", key.into()), named("attn_v_b", both.rows(at + plain, l.value)?)))
            };
            (0..c.heads).map(each).collect::<Result<Vec<_>>>()?.into_iter().unzip()
        };
        let down = match w.contains(&p("attn_q_a")) {
            true => Some((Linear::load(w, i, "attn_q_a")?, norm("attn_q_a_norm")?)),
            false => None,
        };
        let q = Linear::load(w, i, if down.is_some() { "attn_q_b" } else { "attn_q" })?;
        check(&q.weight, "attn_q", &[c.heads * c.head_dim, q.weight.shape()[1]])?;
        let kv = Linear::load(w, i, "attn_kv_a_mqa")?;
        check(&kv.weight, "attn_kv_a_mqa", &[l.rank + c.rope.dims, c.embd])?;
        Ok(Latent { down, q, kv, norm: norm("attn_kv_a_norm")?, keys, values, out: Linear::load(w, i, "attn_output")? })
    }

    /// What the heads give, `[rows, heads * value]`, before the last product. `growth` is that of the query of each row.
    pub fn heads(&self, c: &Config, h: &Tensor, tables: &Tables, growth: Option<&Tensor>, shares: &mut Shares) -> Tensor {
        let l = c.latent.expect("it has latent attention");
        let (t, turned) = (h.shape()[0], c.rope.dims);
        let plain = c.head_dim - turned;
        let q = match &self.down {
            Some((down, norm)) => self.q.forward(&down.forward(h).rms_norm(norm, c.eps)),
            None => self.q.forward(h),
        };
        let kv = self.kv.forward(h).reshape(&[1, 1, t, l.rank + turned]);
        let (cos, sin) = &**tables;
        let q = q.reshape(&[1, t, c.heads, c.head_dim]).permute(&[0, 2, 1, 3]);
        let down = each(&self.keys, &q.narrow(3, 0, plain).reshape(&[c.heads, t, plain]));
        let mut q = Tensor::cat(&[&down, &c.rope.rotate(&q.narrow(3, plain, turned), cos, sin)], 3);
        if let Some(growth) = growth {
            q = &q * growth;
        }
        let latent = kv.narrow(3, 0, l.rank).rms_norm(&self.norm, c.eps);
        let k = Tensor::cat(&[&latent, &c.rope.rotate(&kv.narrow(3, l.rank, turned), cos, sin)], 3);
        let growth = if c.rope.yarn.is_some() { Yarn::magnitude(1.0 / c.rope.scale, l.growth) } else { 1.0 };
        let scale = Some(growth * growth / (c.head_dim as f32).sqrt());
        let y = shares.attention([&q, &k, &latent], None, None, None, &AttentionOptions { scale, ..AttentionOptions::causal() });
        let y = each(&self.values, &y.reshape(&[c.heads, t, l.rank]));
        y.permute(&[0, 2, 1, 3]).reshape(&[t, c.heads * l.value])
    }

    pub fn linears(&self) -> Vec<&Linear> {
        let first = self.down.iter().map(|d| &d.0).chain([&self.q, &self.kv, &self.out]);
        first.chain(&self.keys).chain(&self.values).collect()
    }
    pub fn linears_mut(&mut self) -> Vec<&mut Linear> {
        let first = self.down.iter_mut().map(|d| &mut d.0).chain([&mut self.q, &mut self.kv, &mut self.out]);
        first.chain(&mut self.keys).chain(&mut self.values).collect()
    }
    /// Those that are not of a product.
    pub fn tensors(&mut self) -> impl Iterator<Item = &mut Tensor> {
        self.down.iter_mut().map(|d| &mut d.1).chain([&mut self.norm])
    }
}

/// `attn_kv_b` as GGUF has it now: what the keys need, the other way round, and what the values do, with an axis for the
/// heads. Blocks cannot turn round: those of the keys become F16.
pub(crate) fn halves(both: &Tensor, c: &Config) -> Result<[(&'static str, Tensor); 2]> {
    let l = c.latent.ok_or_else(|| Error::Format("attn_kv_b of a model without latent attention".into()))?;
    let (plain, kind) = (c.head_dim - c.rope.dims, both.dtype());
    let each = both.to_dtype(DType::F32).reshape(&[c.heads, plain + l.value, l.rank]);
    let (keys, values) = (each.narrow(1, 0, plain).transpose(1, 2), each.narrow(1, plain, l.value));
    let keys = keys.to_dtype(if kind.is_quantized() { DType::F16 } else { kind });
    Ok([("attn_k_b", keys), ("attn_v_b", values.to_dtype(kind))])
}

/// The product of each head, `[heads, rows, in]`, with its matrix: `[1, heads, rows, out]`.
/// shortcut: a launch for each head; a product in batches of quantized matrices when a GPU shows that it pays.
fn each(all: &[Linear], x: &Tensor) -> Tensor {
    let done = x.device().at_once(&vec![1; all.len()], |h| all[h].forward(&x.narrow(0, h, 1).squeeze(&[0])).unsqueeze(0));
    Tensor::cat(&done.iter().collect::<Vec<_>>(), 0).unsqueeze(0)
}
