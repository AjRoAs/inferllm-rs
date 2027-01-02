//! What a layer of Qwen4 knows of the last tokens by heart: a table with a row for each group of two or three tokens, or
//! rather for a few hashes of them, which is larger than the rest of the model. It stays in the memory of the host, or in
//! its file, and a step reads some rows of it.

use crate::delta::{DeltaState, convolve, taps};
use crate::hyper::{each, norms};
use crate::model::{Config, INPUTS, Linear, Reader};
use forja::io::Weights;
use forja::{DType, Device, Error, Result, Tensor};

#[derive(Clone, Debug, PartialEq)]
pub struct EngramShape {
    /// The layer that reads it.
    pub layer: usize,
    /// Tokens of the longest group.
    pub tokens: usize,
    /// Rows that each group has, one in each of as many parts of the table.
    pub heads: usize,
    /// Values of a row.
    pub row: usize,
    /// States that the convolution sees, one of every `tokens`.
    pub kernel: usize,
    /// The token that ends a text: a group has nothing of those before it.
    pub end: u32,
    /// What each token of a group is multiplied by, the last one first.
    pub factors: Vec<u64>,
    /// Where the parts of the table start, and how many rows they have.
    pub starts: Vec<u64>,
    pub sizes: Vec<u64>,
}

impl EngramShape {
    /// The values that a token gets.
    pub fn width(&self) -> usize {
        self.sizes.len() * self.row
    }

    pub fn check(&self) -> Result<()> {
        let bad = |why: &str| Err(Error::Format(format!("the table of groups of tokens has {why}")));
        // The limits of llama.cpp.
        if !(2..=8).contains(&self.tokens) || self.heads == 0 || self.heads > 64 || self.row == 0 || self.kernel < 2 || self.kernel > 64 {
            return bad("sizes that are not supported");
        }
        let parts = (self.tokens - 1) * self.heads;
        if self.factors.len() != self.tokens || self.starts.len() != parts || self.sizes.len() != parts {
            return bad("other factors or parts than those of its groups");
        }
        // A factor times a token has to be below 2^63, as in transformers.
        if self.factors.iter().any(|&f| f > i64::MAX as u64) || self.sizes.contains(&0) {
            return bad("factors or parts that are not supported");
        }
        let mut all: Vec<(u64, u64)> = self.starts.iter().zip(&self.sizes).map(|(&at, &len)| (at, at.saturating_add(len))).collect();
        all.sort();
        if all.windows(2).any(|w| w[0].1 > w[1].0) || all.iter().any(|&(_, end)| end > i32::MAX as u64) {
            return bad("parts that overlap");
        }
        Ok(())
    }

    /// The rows of each of `tokens`, after those of `before`, the last ones of the text.
    fn rows(&self, before: &[u32], tokens: &[u32]) -> Vec<u32> {
        let text = [before, tokens].concat();
        let mut out = Vec::with_capacity(tokens.len() * self.sizes.len());
        for at in before.len()..text.len() {
            let mut hash = u64::from(text[at]).wrapping_mul(self.factors[0]);
            let mut ended = false;
            for back in 1..self.tokens {
                let token = at.checked_sub(back).map_or(self.end, |i| text[i]);
                ended |= token == self.end;
                hash ^= u64::from(if ended { self.end } else { token }).wrapping_mul(self.factors[back]);
                let parts = (back - 1) * self.heads..back * self.heads;
                out.extend(parts.map(|p| (hash % self.sizes[p] + self.starts[p]) as u32));
            }
        }
        out
    }
}

/// The table, whole or in the pieces that the files of Hugging Face have, and the first row of each.
#[derive(Clone)]
pub(crate) struct Engram {
    pieces: Vec<(usize, Tensor)>,
}

/// The name of a piece of the table.
pub(crate) fn piece(i: usize) -> String {
    INPUTS.replace(".weight", &format!(".{i}.weight"))
}

/// Whether a name is that of a piece of the table.
pub(crate) fn is_piece(name: &str) -> bool {
    let number = name.strip_prefix(INPUTS.trim_end_matches("weight")).and_then(|n| n.strip_suffix(".weight"));
    number.is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

/// The pieces in one table, which is how GGUF has it. `None` if there are none.
pub(crate) fn join(weights: &Weights) -> Result<Option<Tensor>> {
    let (mut bytes, mut rows, mut kind) = (Vec::new(), 0, None);
    for name in (0..).map(piece).take_while(|name| weights.contains(name)) {
        let t = weights.tensor(&name)?;
        let this = (t.dtype(), t.shape()[1]);
        if *kind.get_or_insert(this) != this {
            return Err(Error::Format(format!("{name} is not as the pieces before it")));
        }
        rows += t.shape()[0];
        bytes.extend(t.to_bytes());
    }
    Ok(kind.map(|(dtype, width)| Tensor::from_bytes(&bytes, &[rows, width], dtype, &Device::cpu())))
}

impl Engram {
    pub fn load(w: &Reader, shape: &EngramShape) -> Result<Engram> {
        let (mut pieces, mut rows) = (Vec::new(), 0);
        let whole = w.contains(INPUTS).then(|| INPUTS.to_string());
        let names = whole.into_iter().chain((0..).map(piece).take_while(|name| w.contains(name)));
        for name in names {
            let t = w.tensor_on(&name, &Device::cpu())?;
            if t.rank() != 2 || t.shape()[1] != shape.row {
                return Err(Error::Format(format!("{name} is {:?}, expected rows of {}", t.shape(), shape.row)));
            }
            pieces.push((rows, t));
            rows += pieces[pieces.len() - 1].1.shape()[0];
        }
        let need = shape.starts.iter().zip(&shape.sizes).map(|(at, len)| at + len).max().unwrap_or(0);
        if (rows as u64) < need {
            return Err(Error::Format(format!("{INPUTS} has {rows} rows, and its parts need {need}")));
        }
        Ok(Engram { pieces })
    }

    /// What each of `tokens` gets, `[tokens, width]`, on the host. They go after those of `state`, which then has them too.
    pub fn of(&self, shape: &EngramShape, tokens: &[u32], state: &mut DeltaState) -> Tensor {
        let keep = shape.tokens - 1;
        let before = state.words.take().map_or_else(|| vec![shape.end; keep], |t| t.to_vec().into_iter().map(|t| t as u32).collect());
        let last = [&before, tokens].concat();
        let last = last[last.len() - keep..].iter().map(|&t| t as f32).collect();
        // Every token is a whole number that F32 has.
        state.words = Some(Tensor::from_vec(last, &[keep], &Device::cpu()));
        let rows = shape.rows(&before, tokens);
        let found = match &self.pieces[..] {
            [(_, one)] => one.select_stored(&rows).to_dtype(DType::F32),
            pieces => {
                let of = |row: u32| pieces.partition_point(|(at, _)| *at <= row as usize) - 1;
                let all: Vec<Tensor> = rows.iter().map(|&row| {
                    let (at, t) = &pieces[of(row)];
                    t.select_stored(&[row - *at as u32]).to_dtype(DType::F32)
                }).collect();
                Tensor::cat(&all.iter().collect::<Vec<_>>(), 0)
            }
        };
        found.reshape(&[tokens.len(), shape.width()])
    }
}

/// What the layer does with it: adds to each of its states as much as they agree, and then what a convolution sees of that.
#[derive(Clone)]
pub(crate) struct EngramLayer {
    key: Linear,
    value: Linear,
    key_norm: Tensor,
    state_norm: Tensor,
    conv_norm: Tensor,
    unit: Tensor,
    conv: Vec<Tensor>,
}

impl EngramLayer {
    pub fn load(w: &Reader, i: usize, c: &Config, shape: &EngramShape) -> Result<EngramLayer> {
        let count = c.hyper.map_or(1, |h| h.count);
        let linear = |name: &str, rows: usize| {
            let l = Linear::load(w, i, name)?;
            match l.weight.shape() == [rows, shape.width()] {
                true => Ok(l),
                false => Err(Error::Format(format!("{} is {:?}, expected [{rows}, {}]", l.name, l.weight.shape(), shape.width()))),
            }
        };
        let norm = |name: &str| norms(w, &format!("blk.{i}.ple_norm_{name}.weight"), count, c.embd);
        let key_norm = norm("key")?;
        Ok(EngramLayer {
            key: linear("ple_key", count * c.embd)?,
            value: linear("ple_value", c.embd)?,
            state_norm: norm("query")?,
            conv_norm: norm("conv")?,
            unit: Tensor::ones(&[c.embd], key_norm.device()),
            conv: taps(w, &format!("blk.{i}.ple_conv1d.weight"), count * c.embd, shape.kernel)?,
            key_norm,
        })
    }

    /// The states `x`, `[rows, count * embd]`, with what they take of `found`, which is what [`Engram::of`] gives.
    pub fn forward(&self, c: &Config, x: &Tensor, found: &Tensor, state: &mut DeltaState) -> Tensor {
        let shape = c.engram.as_ref().expect("it has the table");
        let (rows, wide) = (x.shape()[0], x.shape()[1]);
        let key = each(&self.key.forward(found).to_dtype(DType::F32), &self.key_norm, &self.unit, c.eps);
        let value = self.value.forward(found).to_dtype(DType::F32);
        let agree = &(&key * &each(x, &self.state_norm, &self.unit, c.eps)).sum_axis(2) * (1.0 / (c.embd as f32).sqrt());
        let agree = agree.reshape(&[rows, wide / c.embd, 1]);
        let gate = &agree.abs().clamp(1e-6, f32::INFINITY).sqrt() * &agree.sign();
        let taken = (&gate.sigmoid() * &value.unsqueeze(1)).reshape(&[rows, wide]);
        let new = each(&taken, &self.conv_norm, &self.unit, c.eps).reshape(&[rows, wide]);
        let kept = (shape.kernel - 1) * shape.tokens;
        let before = state.taken.take().unwrap_or_else(|| Tensor::zeros(&[kept, wide], x.device()));
        let seen = Tensor::cat(&[&before, &new], 0);
        state.taken = Some(seen.narrow(0, rows, kept));
        &(x + &taken) + &convolve(&self.conv, &seen, rows, shape.tokens).silu()
    }

    pub fn linears(&self) -> [&Linear; 2] {
        [&self.key, &self.value]
    }
    pub fn linears_mut(&mut self) -> [&mut Linear; 2] {
        [&mut self.key, &mut self.value]
    }
    pub fn tensors(&mut self) -> impl Iterator<Item = &mut Tensor> {
        let norms = [&mut self.key_norm, &mut self.state_norm, &mut self.conv_norm, &mut self.unit];
        norms.into_iter().chain(&mut self.conv)
    }
}

/// The factors, and the first row and the size of each part, as transformers makes them from `config.json`: odd numbers
/// that a seed gives, and the first primes from `base` on.
pub(crate) fn constants(vocabulary: u64, tokens: u64, heads: u64, base: u64, seed: u64) -> (Vec<u64>, Vec<u64>, Vec<u64>) {
    const STEP: u64 = 0x9E37_79B9_7F4A_7C15;
    let mixed = |mut v: u64| {
        v = v.wrapping_add(STEP);
        v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        v ^ (v >> 31)
    };
    let half = (i64::MAX as u64 / vocabulary.max(1) / 2).max(1);
    let factors = (1..=tokens).map(|i| 2 * (mixed(seed.wrapping_add(STEP.wrapping_mul(i))) % half) + 1).collect();
    let prime = |n: &u64| *n == 2 || *n > 2 && n % 2 == 1 && (3..).step_by(2).take_while(|d| d * d <= *n).all(|d| !n.is_multiple_of(d));
    let sizes: Vec<u64> = (base..).filter(prime).take(((tokens - 1) * heads) as usize).collect();
    let starts = sizes.iter().scan(0, |at, len| Some(std::mem::replace(at, *at + len))).collect();
    (factors, starts, sizes)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Those that the GGUF file of Qwen4-35B-A3B has.
    #[test]
    fn constants_of_the_published_one() {
        let (factors, starts, sizes) = constants(248320, 3, 8, 10_000_000, 1234);
        assert_eq!(factors, [23703573157769, 20109073645365, 8052911324071]);
        assert_eq!((sizes[0], sizes[1], sizes[15]), (10000019, 10000079, 10000339));
        assert_eq!((starts[0], starts[1], starts[15]), (0, 10000019, 150002747));
    }

    /// A text in parts has the same rows as whole, and nothing of what is before its end.
    #[test]
    fn groups_stop_at_the_end_of_a_text() {
        let (factors, starts, sizes) = constants(100, 3, 2, 50, 7);
        let shape = EngramShape { layer: 0, tokens: 3, heads: 2, row: 4, kernel: 2, end: 9, factors, starts, sizes };
        shape.check().unwrap();
        let text = [5, 6, 9, 7, 8, 4];
        let whole = shape.rows(&[9, 9], &text);
        assert_eq!(whole.len(), 6 * 4);
        assert_eq!(whole[3 * 4..], shape.rows(&[9, 9], &text[3..]));
        assert_eq!(whole[2 * 4..], shape.rows(&text[..2], &text[2..]));
        assert_ne!(whole[2 * 4..3 * 4], shape.rows(&[9, 9], &text[2..3]));
        let mut twice = shape.clone();
        twice.starts[1] = 0;
        assert!(twice.check().is_err());
    }
}
