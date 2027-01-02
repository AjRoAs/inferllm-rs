//! The sparse attention of Qwen4: each token attends to the groups of earlier tokens that an index chooses for it, and to
//! the last ones, which do not fill a group yet. The index has a key for each group, the mean of those of its tokens.
//!
//! Until there are more groups than a token may choose, it is the usual attention.

use crate::model::{Config, Linear, Reader};
use forja::nn::{AttentionOptions, KvCache, attention_with};
use forja::{DType, Error, Result, Tensor};

/// Sizes that all the layers share.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparseShape {
    /// Of the queries of the index, whose keys have one.
    pub heads: usize,
    /// Values of a query and of a key.
    pub key: usize,
    /// Tokens that each one may choose, in whole groups.
    pub budget: usize,
    /// Tokens of a group.
    pub ratio: usize,
}

#[derive(Clone)]
pub(crate) struct Sparse {
    q: Linear,
    k: Linear,
    q_norm: Tensor,
    k_norm: Tensor,
}

/// What a layer remembers of a sequence besides its keys and values.
#[derive(Clone, Default)]
pub(crate) struct Index {
    /// The keys of the groups, `[1, 1, groups, key]`, and a value that nobody reads: only a cache grows without a copy.
    pub keys: KvCache,
    /// The keys of the last tokens before their mean, and the cosines and sines of their positions. It has the rows of a
    /// group less one, and those that are not used are 0.
    pub rest: Option<Tensor>,
    /// To know how many groups a text has.
    pub shape: Option<SparseShape>,
}

/// The tokens that some others attend to.
pub(crate) enum Chosen {
    /// Of a single one: their positions, in any order.
    One(Tensor),
    /// For each row, which ones it sees: `[1, 1, rows, tokens]`.
    Each(Tensor),
}

/// The scores that attention makes at once, at most: each one takes 4 bytes several times.
const SCORES: usize = 1 << 23;

impl Sparse {
    pub fn load(w: &Reader, i: usize, c: &Config, shape: &SparseShape) -> Result<Sparse> {
        let whole = |l: Linear, rows: usize| match l.weight.shape() == [rows, c.embd] {
            true => Ok(l),
            false => Err(Error::Format(format!("{} is {:?}, expected [{rows}, {}]", l.name, l.weight.shape(), c.embd))),
        };
        let all = shape.heads * shape.key;
        let (q, k) = if w.contains(&format!("blk.{i}.indexer.qk_proj.weight")) {
            let [q, k] = Linear::split(w, i, "indexer.qk_proj", [("indexer.q_proj", all), ("indexer.k_proj", shape.key)])?;
            (q, k)
        } else {
            (Linear::load(w, i, "indexer.q_proj")?, Linear::load(w, i, "indexer.k_proj")?)
        };
        let norm = |name: &str| {
            let name = format!("blk.{i}.indexer.{name}.weight");
            let t = w.tensor(&name)?.to_dtype(DType::F32);
            match t.shape() == [shape.key] {
                true => Ok(t),
                false => Err(Error::Format(format!("{name} is {:?}, expected [{}]", t.shape(), shape.key))),
            }
        };
        Ok(Sparse { q: whole(q, all)?, k: whole(k, shape.key)?, q_norm: norm("q_norm")?, k_norm: norm("k_norm")? })
    }

    /// Which of the tokens of a text that has `before` of them each row of `h` attends to. `None` if it is to all those before
    /// it.
    pub fn choose(&self, c: &Config, h: &Tensor, (cos, sin): &(Tensor, Tensor), before: usize, index: &mut Index) -> Option<Chosen> {
        let s = c.sparse.expect("it has sparse attention");
        let rows = h.shape()[0];
        let pairs = cos.shape()[1];
        let new = Tensor::cat(&[&self.k.forward(h).to_dtype(DType::F32), cos, sin], 1);
        let old = before % s.ratio;
        let seen = match &index.rest {
            Some(rest) if old > 0 => Tensor::cat(&[&rest.narrow(0, 0, old), &new], 0),
            _ => new,
        };
        let (full, left) = ((old + rows) / s.ratio, (old + rows) % s.ratio);
        if full > 0 {
            let groups = seen.narrow(0, 0, full * s.ratio).reshape(&[full, s.ratio, s.key + 2 * pairs]);
            let keys = groups.narrow(2, 0, s.key).mean_axis(1).reshape(&[1, 1, full, s.key]).rms_norm(&self.k_norm, c.eps);
            // The position of a group is that of its first token.
            let first = |at: usize| groups.narrow(1, 0, 1).narrow(2, at, pairs).reshape(&[full, pairs]);
            let keys = c.rope.rotate(&keys, &first(s.key), &first(s.key + pairs));
            index.keys.append(&keys, &keys.narrow(3, 0, 1));
        }
        let none = Tensor::zeros(&[s.ratio - 1 - left, s.key + 2 * pairs], h.device());
        index.rest = Some(match left {
            0 => none,
            _ if left + 1 == s.ratio => seen.narrow(0, full * s.ratio, left),
            _ => Tensor::cat(&[&seen.narrow(0, full * s.ratio, left), &none], 0),
        });
        index.shape = Some(s);

        let (tokens, most) = (before + rows, s.budget / s.ratio);
        let groups = tokens / s.ratio;
        if groups <= most {
            return None;
        }
        let (keys, _) = index.keys.get().expect("it has groups");
        let q = self.q.forward(h).to_dtype(DType::F32).reshape(&[1, rows, s.heads, s.key]).permute(&[0, 2, 1, 3]);
        let q = c.rope.rotate(&q.rms_norm(&self.q_norm, c.eps), cos, sin);
        let scores = q.reshape(&[s.heads, rows, s.key]).matmul(&keys.reshape(&[groups, s.key]).transpose(0, 1));
        // Of the order alone: transformers divides them by the root of the size of a key.
        let scores = scores.relu().sum_axis(0).reshape(&[rows, groups]);
        // The groups that the first row has are of all the rows, and of the others each one has those that were full by then.
        let common = (before + 1) / s.ratio;
        let table = |width: usize, on: &dyn Fn(usize, usize) -> bool| {
            let all = (0..rows).flat_map(|i| (0..width).map(move |j| (i, j))).map(|(i, j)| f32::from(on(i, j)));
            Tensor::from_vec(all.collect(), &[rows, width], h.device())
        };
        let scores = match groups - common {
            0 => scores,
            later => {
                let there = table(later, &|i, j| common + j < (before + i + 1) / s.ratio);
                // Those that are not there get less than 0, which is the least of the others.
                let last = &(&(&scores.narrow(1, common, later) + 1.0) * &there) - 1.0;
                if common == 0 { last } else { Tensor::cat(&[&scores.narrow(1, 0, common), &last], 1) }
            }
        };
        let (best, which) = scores.topk(most, 1, true);
        if rows == 1 {
            // There are more groups than it may choose, and all of them are full.
            let offsets = Tensor::arange(0, s.ratio as i32, 1, h.device());
            let ratio = Tensor::from_i32(vec![s.ratio as i32], &[1], h.device());
            let tokens_of = (&(&which.to_dtype(DType::I32).reshape(&[most, 1]) * &ratio) + &offsets).reshape(&[most * s.ratio]);
            let last: Vec<i32> = (groups * s.ratio..tokens).map(|i| i as i32).collect();
            return Some(Chosen::One(match last.len() {
                0 => tokens_of,
                n => Tensor::cat(&[&tokens_of, &Tensor::from_i32(last, &[n], h.device())], 0),
            }));
        }
        let chosen = Tensor::zeros(&[rows, groups], h.device()).scatter_along_axis(1, &which, &best.ge(0.0).to_dtype(DType::F32), false);
        let chosen = chosen.repeat_interleave(s.ratio, 1);
        let start = common * s.ratio;
        let last = table(tokens - start, &|i, j| {
            let own = before + i;
            ((own + 1) / s.ratio * s.ratio..=own).contains(&(start + j))
        });
        let last = match groups - common {
            0 => last,
            later => {
                let some = chosen.narrow(1, start, later * s.ratio);
                match tokens - groups * s.ratio {
                    0 => &last + &some,
                    more => &last + &Tensor::cat(&[&some, &Tensor::zeros(&[rows, more], h.device())], 1),
                }
            }
        };
        let all = match (start, tokens - start) {
            (0, _) => last,
            (_, 0) => chosen,
            _ => Tensor::cat(&[&chosen.narrow(1, 0, start), &last], 1),
        };
        Some(Chosen::Each(all.gt(0.5).reshape(&[1, 1, rows, tokens])))
    }

    pub fn linears(&self) -> [&Linear; 2] {
        [&self.q, &self.k]
    }
    pub fn linears_mut(&mut self) -> [&mut Linear; 2] {
        [&mut self.q, &mut self.k]
    }
    pub fn tensors(&mut self) -> [&mut Tensor; 2] {
        [&mut self.q_norm, &mut self.k_norm]
    }
}

/// The attention of some queries over what [`Sparse::choose`] chose of all the keys and values of a text, these included.
pub(crate) fn attend(cache: &mut KvCache, [q, k, v]: [&Tensor; 3], chosen: &Chosen, options: &AttentionOptions) -> Tensor {
    let chosen = match chosen {
        Chosen::One(at) => return cache.attention_at(q, k, v, at, options),
        Chosen::Each(chosen) => chosen,
    };
    // shortcut: it makes the scores of all the tokens and hides the others, so reading grows with the square of the text, as with
    // the usual attention; a kernel that gathers the chosen ones of each row would not.
    let (k, v) = cache.append(k, v);
    let &[_, heads, rows, head] = q.shape() else { unreachable!("queries with their heads") };
    let (groups, each) = (k.shape()[1], (SCORES / (heads * k.shape()[2])).max(1));
    // The mask already hides the tokens after each one.
    let options = AttentionOptions { causal: false, ..*options };
    let part = |at: usize| {
        let len = each.min(rows - at);
        // The heads that share keys go one after another, as if they were more tokens: repeating the values for each one
        // would take several times the memory of the cache.
        let q = q.narrow(2, at, len).reshape(&[1, groups, heads / groups * len, head]);
        let chosen = Tensor::cat(&vec![&chosen.narrow(2, at, len); heads / groups], 2);
        attention_with(&q, &k, &v, Some(&chosen), &options).reshape(&[1, heads, len, v.shape()[3]])
    };
    let all: Vec<Tensor> = (0..rows).step_by(each).map(part).collect();
    if let [one] = &all[..] { one.clone() } else { Tensor::cat(&all.iter().collect::<Vec<_>>(), 2) }
}

impl Index {
    /// The groups of a text of `len` tokens.
    pub fn groups(&self, len: usize) -> usize {
        self.shape.map_or(0, |s| len / s.ratio)
    }
}
