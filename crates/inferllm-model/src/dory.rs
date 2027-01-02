//! Dory 2.0 (`dory2`): a model that runs the layers of its middle several times for every token, and
//! so computes more without having more weights. Most layers that mix tokens are gated delta products:
//! the linear attention of [`crate::delta`] with several corrections for each token.
//!
//! The graph is the one of llama.cpp's pull request 32766. Every pass through the middle has its own
//! caches, and tells the layers which one it is by scaling what goes in and out of them. Those factors
//! depend on the number of passes and not on the text, so they are computed once, on loading.

use crate::delta::{DeltaState, convolve, taps};
use crate::model::{Attention, Config, Linear, Reader, Session, observed};
use crate::source::Metadata;
use forja::io::Weight;
use forja::io::gguf::Value;
use forja::nn::{AttentionOptions, Projected};
use forja::{DType, Error, Result, Tensor};

mod kernels;

use kernels::State;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Product,
    Attention,
    Feed,
}

/// Sizes of the gated delta products.
#[derive(Clone, Copy, Debug)]
struct ProductShape {
    /// Heads of the values, and of the queries and keys: each of these serves several of the others.
    heads: usize,
    key_heads: usize,
    /// Values of a query and of a key, and of a value.
    key: usize,
    value: usize,
    /// Tokens that the convolution sees.
    kernel: usize,
    /// Corrections of the memory for each token.
    count: usize,
}

/// How the layers follow one another.
#[derive(Clone, Debug)]
pub struct LoopShape {
    /// Layers before the ones that repeat, and these.
    input: usize,
    middle: usize,
    /// Times that the middle runs.
    pub loops: usize,
    /// The most that the model was trained for.
    pub most: usize,
    condition: usize,
    adapter: bool,
    mixing: bool,
    kinds: Vec<Kind>,
    product: ProductShape,
}

fn bad(why: impl Into<String>) -> Error {
    Error::Format(why.into())
}

impl LoopShape {
    pub(crate) fn from_metadata(g: &Metadata, arch: &str, layers: usize) -> Result<LoopShape> {
        let get = |k: &str| g.get(&format!("{arch}.{k}"));
        let int = |k: &str| {
            let v = get(k).and_then(Value::as_u64);
            v.map(|v| v as usize).ok_or_else(|| bad(format!("missing {arch}.{k}")))
        };
        let positive = |k: &str| match int(k)? {
            0 => Err(bad(format!("{arch}.{k} is 0"))),
            n => Ok(n),
        };
        let kind = |c: char| match c {
            'M' => Ok(Kind::Product),
            '*' => Ok(Kind::Attention),
            '-' => Ok(Kind::Feed),
            c => Err(bad(format!("{arch}.layer_pattern has {c:?}"))),
        };
        let pattern = get("layer_pattern").and_then(Value::as_str).unwrap_or_default();
        let (heads, inner) = (positive("ssm.time_step_rank")?, positive("ssm.inner_size")?);
        let shape = LoopShape {
            input: positive("input_layer_count")?,
            middle: positive("recurrent_layer_count")?,
            loops: positive("num_loops")?,
            most: positive("loop_conditioning.max_loops")?,
            condition: positive("loop_conditioning.hidden_size")?,
            adapter: int("loop_adapter_rank")? > 0,
            mixing: get("loop_input_mixing").and_then(Value::as_bool).unwrap_or(false),
            kinds: pattern.chars().map(kind).collect::<Result<_>>()?,
            product: ProductShape {
                heads,
                key_heads: positive("ssm.group_count")?,
                key: positive("ssm.state_size")?,
                value: inner / heads,
                kernel: positive("ssm.conv_kernel")?,
                count: positive("ssm.householder_count")?,
            },
        };
        let all = shape.input + shape.middle + int("output_layer_count")?;
        if all != layers || shape.kinds.len() != layers || !shape.condition.is_multiple_of(2) {
            return Err(bad(format!("the layers of {arch} do not add up")));
        }
        if !inner.is_multiple_of(heads) || !heads.is_multiple_of(shape.product.key_heads) {
            return Err(bad(format!("the heads of {arch} do not divide its sizes")));
        }
        // Those that llama.cpp takes.
        if shape.product.kernel < 2 || shape.product.count > 16 {
            return Err(bad(format!("the convolution or the corrections of {arch} are out of range")));
        }
        if shape.loops > shape.most {
            return Err(bad(format!("{} loops, and the model takes from 1 to {}", shape.loops, shape.most)));
        }
        let mode = get("recurrent_kv_cache_mode").and_then(Value::as_str);
        if mode.is_some_and(|m| m != "per_loop") {
            return Err(bad(format!("{arch}.recurrent_kv_cache_mode {mode:?} is not supported, only per_loop")));
        }
        Ok(shape)
    }

    /// The layer of each step, and the pass it is in: `None` before the middle.
    fn steps(&self) -> impl Iterator<Item = usize> {
        let (start, end) = (self.input, self.input + self.middle);
        let middle = (0..self.loops).flat_map(move |_| start..end);
        (0..start).chain(middle).chain(end..self.kinds.len())
    }

    /// How many attentions and how many products a token goes through: each has its own cache.
    pub(crate) fn caches(&self) -> [usize; 2] {
        [Kind::Attention, Kind::Product].map(|kind| self.steps().filter(|&i| self.kinds[i] == kind).count())
    }
}

#[derive(Clone)]
struct Product {
    q: Linear,
    k: Linear,
    v: Linear,
    gate: Linear,
    alpha: Linear,
    beta: Linear,
    out: Linear,
    conv: Vec<Tensor>,
    dt: Tensor,
    a: Tensor,
    norm: Tensor,
    /// `1 / sqrt(key)` for each value of a key, and ones for each value of a group of the output.
    unit: Tensor,
    ones: Tensor,
    /// `dt`, `a` and the convolution, for [`kernels::step`].
    fixed: Tensor,
}

impl ProductShape {
    /// Values, keys and queries of a token.
    fn channels(&self) -> usize {
        self.count * self.heads * self.value + (self.count + 1) * self.key_heads * self.key
    }

    /// Values that a sequence keeps: the matrices of the heads and the last inputs of the convolution.
    fn kept(&self) -> usize {
        self.heads * self.key * self.value + (self.kernel - 1) * self.channels()
    }
}

impl Product {
    fn load(w: &Reader, i: usize, c: &ProductShape) -> Result<Product> {
        let linear = |s: &str| Linear::load(w, i, s);
        let values = c.heads * c.value;
        let norm = vector(w, &format!("blk.{i}.ssm_norm.weight"), values)?;
        let conv = taps(w, &format!("blk.{i}.ssm_conv1d.weight"), c.channels(), c.kernel)?;
        let whole = w.tensor(&format!("blk.{i}.ssm_conv1d.weight"))?.to_dtype(DType::F32);
        let dt = vector(w, &format!("blk.{i}.ssm_dt.bias"), c.heads)?;
        let a = vector(w, &format!("blk.{i}.ssm_a"), c.heads)?;
        Ok(Product {
            fixed: Tensor::cat(&[&dt, &a, &whole.reshape(&[c.channels() * c.kernel])], 0),
            q: linear("attn_q")?,
            k: linear("attn_k")?,
            v: linear("attn_v")?,
            gate: linear("attn_gate")?,
            alpha: linear("ssm_alpha")?,
            beta: linear("ssm_beta")?,
            out: linear("ssm_out")?,
            conv,
            dt,
            a,
            unit: Tensor::full(1.0 / (c.key as f32).sqrt(), &[c.key], norm.device()),
            ones: Tensor::full(1.0, &[values / c.key_heads], norm.device()),
            norm,
        })
    }

    /// `h` is `[time, embedding]`.
    fn forward(&self, h: &Tensor, c: &ProductShape, eps: f32, state: &mut DeltaState) -> Tensor {
        let float = |all: [Tensor; 3]| all.map(|y| y.to_dtype(DType::F32));
        let inputs = float(Linear::products([&self.v, &self.k, &self.q], h));
        let gates = float(Linear::products([&self.gate, &self.alpha, &self.beta], h));
        let y = match self.fused(&inputs, &gates, c, eps, state) {
            Some(y) => y,
            None => self.composed(&inputs, &gates, c, eps, state),
        };
        self.out.forward(&y)
    }

    /// In the kernels of [`kernels`], where there are.
    fn fused(&self, inputs: &[Tensor; 3], gates: &[Tensor; 3], c: &ProductShape, eps: f32, state: &mut DeltaState) -> Option<Tensor> {
        let [gate, alpha, beta] = gates;
        let t = gate.shape()[0];
        let kept = state.kept.clone().unwrap_or_else(|| Tensor::zeros(&[c.kept()], gate.device()));
        let y = kernels::step(&kept, inputs.each_ref(), &self.fixed, [alpha, beta], c)?;
        let values = c.heads * c.value;
        let together = values / c.key_heads;
        let done = kernels::gate(&y, gate, &self.norm, together, eps);
        // The answers to a few tokens cost less than a copy without them.
        state.kept = Some(if t <= kernels::FEW_ROWS { y.all.clone() } else { y.all.narrow(0, 0, y.at) });
        if done.is_some() {
            return done;
        }
        let y = gate.swiglu(&y.all.narrow(0, y.at, t * values).reshape(&[t, values]));
        let y = y.reshape(&[t, c.key_heads, together]).rms_norm(&self.ones, eps);
        Some(&y.reshape(&[t, values]) * &self.norm)
    }

    /// The same made of forja's operations.
    fn composed(&self, [v, k, q]: &[Tensor; 3], gates: &[Tensor; 3], c: &ProductShape, eps: f32, state: &mut DeltaState) -> Tensor {
        let [gate, alpha, beta] = gates;
        let (t, m) = (gate.shape()[0], c.count);
        let (keys, values) = (c.key_heads * c.key, c.heads * c.value);
        let x = Tensor::cat(&[v, k, q], 1);
        let (tail, memory) = match state.before.take() {
            Some((tail, memory)) => (tail, Some(memory)),
            None => (Tensor::zeros(&[c.kernel - 1, x.shape()[1]], x.device()), None),
        };
        let seen = Tensor::cat(&[&tail, &x], 0);
        let mixed = convolve(&self.conv, &seen, t, 1).silu();

        // `[heads, corrections, ...]`: those of a token are one after another, as if they were tokens.
        let part = |from: usize, count: usize, heads: usize, size: usize| {
            let x = mixed.narrow(1, from, count * heads * size);
            x.reshape(&[t * count, heads, size]).permute(&[1, 0, 2])
        };
        // `x / sqrt(sum(x^2) + 1e-6)`, whatever the epsilon of the other normalizations is.
        let unit = |x: Tensor| x.rms_norm(&self.unit, 1e-6 / c.key as f32);
        let shared = |x: &Tensor| {
            let each = c.heads / c.key_heads;
            let x = x.unsqueeze(1).expand(&[c.key_heads, each, t * m, c.key]);
            x.reshape(&[c.heads, t * m, c.key])
        };
        let v = part(0, m, c.heads, c.value);
        let k = shared(&unit(part(m * values, m, c.key_heads, c.key)));
        let q = &unit(part(m * (values + keys), 1, c.key_heads, c.key)) * (1.0 / (c.key as f32).sqrt());
        let q = q.unsqueeze(2).expand(&[c.key_heads, t, m, c.key]).reshape(&[c.key_heads, t * m, c.key]);
        let q = shared(&q);

        // The memory forgets once for each token.
        let alpha = alpha + &self.dt;
        let decay = (&alpha.softplus() * &self.a).exp().transpose(0, 1).unsqueeze(2);
        let kept = Tensor::full(1.0, &[c.heads, t, m - 1], x.device());
        let decay = if m > 1 { Tensor::cat(&[&decay, &kept], 2) } else { decay };
        let decay = decay.reshape(&[c.heads, t * m]);
        let gain = beta.sigmoid();
        let gain = gain.reshape(&[t * m, c.heads]).transpose(0, 1);
        let [y, memory] = Tensor::gated_delta([&q, &k, &v], [&decay, &gain], memory.as_ref());
        state.before = Some((seen.narrow(0, t, c.kernel - 1), memory));

        // What it answers after all the corrections of a token.
        let y = y.reshape(&[c.heads, t, m, c.value]).narrow(2, m - 1, 1);
        let y = y.reshape(&[c.heads, t, c.value]).permute(&[1, 0, 2]).reshape(&[t, values]);
        let y = &y * &gate.silu();
        let y = y.reshape(&[t, c.key_heads, values / c.key_heads]).rms_norm(&self.ones, eps);
        &y.reshape(&[t, values]) * &self.norm
    }
}

fn vector(w: &Reader, name: &str, len: usize) -> Result<Tensor> {
    let t = w.tensor(name)?.to_dtype(DType::F32);
    match t.shape() == [len] {
        true => Ok(t),
        false => Err(bad(format!("{name} is {:?}, expected [{len}]", t.shape()))),
    }
}

/// How a pass changes what a layer reads and what it adds.
#[derive(Clone)]
struct Change {
    /// The weights of the normalization, scaled.
    norm: Tensor,
    /// What is added to what the layer reads: the adapter is linear, so what it makes of the shift is here too.
    shift: Tensor,
    gate: Tensor,
    /// What multiplies the middle of the adapter.
    adapter: Option<Tensor>,
}

/// What an adapter adds to `h`.
fn adapted([down, up]: &[Linear; 2], gate: &Tensor, h: &Tensor) -> Tensor {
    up.forward(&(&down.forward(h).to_dtype(DType::F32) * gate)).to_dtype(DType::F32)
}

/// How a pass changes the state on its way in and out of the middle.
struct Pass {
    /// Scale, shift and how much of the input is added. The first pass has none.
    entry: Option<(Tensor, Tensor, Option<Tensor>)>,
    exit: Tensor,
}

enum Mixer {
    Product(Box<Product>),
    Attention(Box<Attention>),
    /// What widens and what narrows.
    Feed(Box<[Linear; 2]>),
}

struct Block {
    norm: Tensor,
    mixer: Mixer,
    adapter: Option<[Linear; 2]>,
    /// For each pass in the middle, one after it and none before.
    changes: Vec<Change>,
}

/// The layers of a model.
pub(crate) struct Looped {
    shape: LoopShape,
    blocks: Vec<Block>,
    passes: Vec<Pass>,
    entry_norm: Tensor,
    update: Linear,
    /// `softplus(state_alpha)`.
    alpha: Tensor,
}

/// The sequences whose rows go through together, with how many each has.
type Own<'a, 'b> = &'a mut [(usize, &'b mut Session)];

impl Looped {
    pub fn load(w: &Reader, c: &Config, shape: &LoopShape) -> Result<Looped> {
        // Not quantized, whatever the user chose for the matrices: this is done once.
        let apply = |name: &str, x: &Tensor| -> Result<Tensor> {
            let [m, b] = ["weight", "bias"].map(|end| w.tensor(&format!("{name}.{end}")));
            let (m, b) = (m?.to_dtype(DType::F32), b?.to_dtype(DType::F32));
            if m.rank() != 2 || m.shape()[1] != x.shape()[1] || b.shape() != [m.shape()[0]] {
                return Err(bad(format!("{name} is {:?} and {:?}", m.shape(), b.shape())));
            }
            Ok(&x.matmul(&m.transpose(0, 1)).reshape(b.shape()) + &b)
        };
        let row = |x: Tensor| x.unsqueeze(0);
        let entry_norm = vector(w, "loop_entry_norm.weight", c.embd)?;
        let device = entry_norm.device().clone();
        let half = shape.condition / 2;
        let condition = |pass: usize| -> Result<Tensor> {
            let progress = (pass + 1) as f64 / shape.loops as f64;
            let budget = shape.loops as f64 / shape.most as f64;
            let mut waves = Vec::with_capacity(4 * half);
            for value in [progress, budget] {
                // Up to 100 radians: in f32 the rounding would reach the logits.
                let at = |i: usize| 100.0 * value * (-(100f64.ln()) / half as f64 * i as f64).exp();
                waves.extend((0..half).map(|i| at(i).cos() as f32));
                waves.extend((0..half).map(|i| at(i).sin() as f32));
            }
            let x = Tensor::from_vec(waves, &[1, 4 * half], &device);
            Ok(row(apply("loop_cond_down", &row(apply("loop_cond_up", &x)?.silu()))?))
        };
        let conditions = (0..shape.loops).map(condition).collect::<Result<Vec<_>>>()?;
        let passes = conditions.iter().enumerate().map(|(k, x)| {
            let mix = || apply("loop_input_mix", x);
            let entry = || -> Result<_> {
                let mix = shape.mixing.then(mix).transpose()?;
                Ok((&apply("loop_entry_gamma", x)? + 1.0, apply("loop_entry_beta", x)?, mix))
            };
            let exit = apply("loop_exit_gate", x)?;
            Ok(Pass { entry: (k > 0).then(entry).transpose()?, exit: if k == 0 { &exit + 1.0 } else { exit } })
        });
        let passes = passes.collect::<Result<Vec<_>>>()?;
        if shape.loops == 1 {
            // They are for the passes after the first.
            for name in ["loop_entry_gamma", "loop_entry_beta"].iter().chain(shape.mixing.then_some(&"loop_input_mix")) {
                ["weight", "bias"].iter().for_each(|end| w.skip(&format!("{name}.{end}")));
            }
        }
        let block = |i: usize| -> Result<Block> {
            let linear = |s: &str| Linear::load(w, i, s);
            let p = |s: &str| format!("blk.{i}.{s}");
            let conditions = match i {
                _ if i < shape.input => &[],
                _ if i < shape.input + shape.middle => &conditions[..],
                _ => &conditions[shape.loops - 1..],
            };
            let mixer = match shape.kinds[i] {
                Kind::Product => Mixer::Product(Box::new(Product::load(w, i, &shape.product)?)),
                Kind::Feed => Mixer::Feed(Box::new([linear("ffn_up")?, linear("ffn_down")?])),
                Kind::Attention => Mixer::Attention(Box::new(Attention {
                    rotates: true,
                    sparse: None,
                    q: linear("attn_q")?,
                    k: Some(linear("attn_k")?),
                    v: Some(linear("attn_v")?),
                    v_norm: None,
                    kv_heads: c.kv_heads,
                    head_dim: c.head_dim,
                    q_norm: None,
                    k_norm: None,
                    out: linear("attn_output")?,
                    sinks: None,
                    gate: None,
                    gated: false,
                })),
            };
            let adapter = || Ok::<_, Error>([linear("loop_adapter_down")?, linear("loop_adapter_up")?]);
            let adapter = (shape.adapter && !conditions.is_empty()).then(adapter).transpose()?;
            let norm = vector(w, &p("attn_norm.weight"), c.embd)?;
            let change = |x: &Tensor| -> Result<Change> {
                let gate = shape.adapter.then(|| apply(&p("loop_adapter_gate"), x)).transpose()?;
                let mut shift = row(apply(&p("loop_beta"), x)?);
                if let (Some(adapter), Some(gate)) = (&adapter, &gate) {
                    shift = &shift + &adapted(adapter, gate, &shift);
                }
                Ok(Change {
                    norm: &norm * &(&apply(&p("loop_gamma"), x)? + 1.0),
                    shift: shift.reshape(&[c.embd]),
                    gate: &apply(&p("loop_gate"), x)? + 1.0,
                    adapter: gate,
                })
            };
            Ok(Block {
                changes: conditions.iter().map(change).collect::<Result<_>>()?,
                norm,
                mixer,
                adapter,
            })
        };
        let update = "state_update.weight";
        Ok(Looped {
            blocks: (0..shape.kinds.len()).map(block).collect::<Result<_>>()?,
            passes,
            entry_norm,
            update: Linear {
                name: update.into(),
                weight: w.weight(update)?,
                bias: Some(vector(w, "state_update.bias", c.embd)?),
            },
            alpha: vector(w, "state_alpha.weight", c.embd)?.softplus(),
            shape: shape.clone(),
        })
    }

    /// The rows `wanted` of the states `x` of the next tokens of each sequence after every layer, or `None` without any.
    pub fn run(&self, c: &Config, mut x: Tensor, own: Own, wanted: &[u32]) -> Option<Tensor> {
        // The next cache of an attention and of a product.
        let mut at = [0, 0];
        let (first, rest) = self.blocks.split_at(self.shape.input);
        let (middle, last) = rest.split_at(self.shape.middle);
        for block in first {
            x = &x + &self.step(c, block, None, x.rms_norm(&block.norm, c.eps), own, &mut at);
        }
        let input = x.clone();
        let mut state = x;
        for (k, pass) in self.passes.iter().enumerate() {
            let entered = &state + &input;
            let mut x = entered.clone();
            if let Some((scale, shift, mix)) = &pass.entry {
                x = &(&x.rms_norm(&self.entry_norm, c.eps) * scale) + shift;
                if let Some(mix) = mix {
                    x = &x + &(&input * mix);
                }
            }
            let mut sum = State::new(x);
            for block in middle {
                let change = &block.changes[k];
                let y = self.step(c, block, Some(change), sum.rms_norm(&change.norm, c.eps), own, &mut at);
                sum.add(y, &change.gate);
            }
            let x = sum.whole();
            let open = &self.update.forward(&entered).to_dtype(DType::F32).sigmoid() * &self.alpha;
            state = &state + &(&(&(x - &state) * &open) * &pass.exit);
        }
        // After the last layer that mixes tokens, the other rows are of no use to anybody.
        let mixes = |b: &Block| !matches!(b.mixer, Mixer::Feed(_));
        let (mixing, alone) = last.split_at(last.iter().rposition(mixes).map_or(0, |i| i + 1));
        let mut last = |x: Tensor, blocks: &[Block], own: Own| {
            let mut sum = State::new(x);
            for block in blocks {
                let change = block.changes.first();
                let y = self.step(c, block, change, sum.rms_norm(change.map_or(&block.norm, |c| &c.norm), c.eps), own, &mut at);
                match change {
                    Some(change) => sum.add(y, &change.gate),
                    None => sum = State::new(sum.whole() + &y),
                }
            }
            sum.whole().clone()
        };
        state = last(state, mixing, own);
        if wanted.is_empty() {
            return None;
        }
        if !wanted.iter().copied().eq(0..state.shape()[0] as u32) {
            state = state.select(wanted);
        }
        Some(last(state, alone, own))
    }

    /// What a layer adds, from the state `h` once normalized.
    fn step(&self, c: &Config, b: &Block, change: Option<&Change>, mut h: Tensor, own: Own, at: &mut [usize; 2]) -> Tensor {
        if let Some(change) = change {
            h = match (&b.adapter, &change.adapter) {
                (Some([down, up]), Some(gate)) => {
                    let low = down.forward(&h).to_dtype(DType::F32);
                    let whole = match (&up.weight, &up.bias) {
                        (Weight::Tensor(w), None) if !observed() => kernels::up(&h, &low, gate, w, &change.shift),
                        _ => None,
                    };
                    whole.unwrap_or_else(|| kernels::sum(&h, &up.forward(&(&low * gate)).to_dtype(DType::F32), &change.shift))
                }
                _ => &h + &change.shift,
            };
        }
        // What each sequence gives with its rows.
        let mut each = |run: &mut dyn FnMut(usize, usize, &mut Session) -> Tensor| {
            let mut from = 0;
            let mut all = Vec::new();
            for (rows, session) in own.iter_mut() {
                all.push(run(from, *rows, session));
                from += *rows;
            }
            match &all[..] {
                [one] => one.clone(),
                all => Tensor::cat(&all.iter().collect::<Vec<_>>(), 0),
            }
        };
        let y = match &b.mixer {
            Mixer::Feed(feed) => {
                let [up, down] = &**feed;
                down.forward(&kernels::square(&up.forward(&h).to_dtype(DType::F32)))
            }
            Mixer::Product(product) => {
                at[1] += 1;
                each(&mut |from, rows, s| {
                    product.forward(&h.narrow(0, from, rows), &self.shape.product, c.eps, &mut s.deltas[at[1] - 1])
                })
            }
            Mixer::Attention(a) => {
                at[0] += 1;
                let [q, k, v] = [Some(&a.q), a.k.as_ref(), a.v.as_ref()].map(|l| l.expect("it has its own").forward(&h));
                let y = each(&mut |from, rows, s| {
                    let [q, k, v] = [&q, &k, &v].map(|x| x.narrow(0, from, rows));
                    let projected = Projected {
                        q: &q,
                        k: &k,
                        v: &v,
                        heads: c.heads,
                        kv_heads: c.kv_heads,
                        biases: None,
                        norms: None,
                        rope: None,
                        rotate_first: false,
                    };
                    s.caches[at[0] - 1].attention_of(&projected, &AttentionOptions::causal())
                });
                a.out.forward(&y)
            }
        };
        y.to_dtype(DType::F32)
    }
}
