//! Texts as vectors, and how well a text answers another: with a model that reads in both directions, such as BERT, or
//! with one that writes.

use super::{BATCH, Config, Linear, Model, Norm, Pooling, Reader, TABLE, joined};
use crate::Session;
use forja::io::Weight;
use forja::{DType, Error, Result, Tensor, no_grad};

/// What is done to the embeddings before the first layer.
#[derive(Default, Clone)]
pub(super) struct First {
    positions: Option<Tensor>,
    /// One row for each kind of token: the first text of a pair, and the second.
    kinds: Option<Tensor>,
    norm: Option<Norm>,
}

/// What is done to the vector of a text.
#[derive(Default, Clone)]
pub(super) struct After {
    /// The matrices that Sentence Transformers puts after the model.
    dense: Vec<Linear>,
    /// The first matrix of the classifier, the norm after its activation, and the one that gives the scores.
    hidden: Option<Linear>,
    norm: Option<Tensor>,
    scores: Option<Linear>,
}

impl First {
    pub fn load(w: &Reader, c: &Config) -> Result<First> {
        // GGUF writes a table of one row as a vector.
        let whole = |t: Tensor| t.reshape(&[t.len() / c.embd, c.embd]).to_dtype(DType::F32);
        Ok(First {
            positions: c.learned_positions.then(|| w.tensor("position_embd.weight").map(whole)).transpose()?,
            kinds: if c.norm_first { w.find("token_types.weight")?.map(whole) } else { None },
            norm: c.norm_first.then(|| Norm::load(w, "token_embd_norm", c, w.weights.device_of(TABLE))).transpose()?,
        })
    }
}

impl After {
    pub fn load(w: &Reader) -> Result<After> {
        if w.contains("cls.weight") && !w.contains("cls.output.weight") {
            // Those of Jina's first rerankers, for which llama.cpp gives the scores of another model.
            return bad("the file has only one of the two matrices of its classifier: convert the model again from its directory");
        }
        let dense = ["dense_2", "dense_3"].map(|name| Linear::outside(w, name));
        Ok(After {
            dense: dense.into_iter().filter_map(Result::transpose).collect::<Result<_>>()?,
            hidden: Linear::outside(w, "cls")?,
            norm: w.find("cls.norm.weight")?.map(|t| t.to_dtype(DType::F32)),
            scores: Linear::outside(w, "cls.output")?.map(|mut l| {
                // As a vector if there is only one.
                if let Weight::Tensor(t) = &l.weight && t.shape().len() == 1 {
                    l.weight = t.reshape(&[1, t.len()]).into();
                }
                l
            }),
        })
    }

    /// Leaves in `labels` the names of the classes that it tells apart, and none if it gives only a score.
    pub fn name(&self, labels: &mut Vec<String>) -> Result<()> {
        let rows = self.scores.as_ref().map_or(0, |l| l.weight.shape()[0]);
        match rows {
            0 | 1 => labels.clear(),
            _ if labels.is_empty() => *labels = (0..rows).map(|i| format!("LABEL_{i}")).collect(),
            _ if labels.len() != rows => return bad(format!("the file names {} classes, and its classifier has {rows}", labels.len())),
            _ => {}
        }
        Ok(())
    }

    /// The logits of the classifier for the state that a text leaves.
    fn logits(&self, x: Tensor, c: &Config, scores: &Linear) -> Tensor {
        let mut x = x;
        if let Some(hidden) = &self.hidden {
            x = c.classifier.activation.of(&hidden.forward(&x.to_device(hidden.weight.device())));
        }
        if let Some(norm) = &self.norm {
            x = forja::nn::layer_norm_scaled(&x.to_device(norm.device()), c.eps, norm, None);
        }
        scores.forward(&x.to_device(scores.weight.device())).to_dtype(DType::F32)
    }
}

/// A text to read whole.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Passage {
    pub tokens: Vec<u32>,
    /// From which token on it is the second one of a pair: for those that are alone, their length.
    pub second: usize,
}

impl From<Vec<u32>> for Passage {
    fn from(tokens: Vec<u32>) -> Passage {
        Passage { second: tokens.len(), tokens }
    }
}

fn bad<T>(why: impl Into<String>) -> Result<T> {
    Err(Error::Format(why.into()))
}

impl Model {
    /// Adds what Sentence Transformers has in other files, by their names in GGUF.
    pub(crate) fn add_dense(&mut self, all: &[(String, Tensor)]) {
        let device = self.norm.scale.device();
        for (name, weight) in all.iter().filter(|(name, _)| name.ends_with(".weight")) {
            let bias = all.iter().find(|(other, _)| other.strip_suffix(".bias") == name.strip_suffix(".weight"));
            let bias = bias.map(|(_, t)| t.to_dtype(DType::F32).to_device(device));
            self.after.dense.push(Linear { name: name.clone(), weight: weight.to_dtype(DType::F32).to_device(device).into(), bias });
        }
    }

    /// An error that says why if it cannot write: each token sees those after it, or the file has a classifier and not the
    /// matrix of the output.
    pub fn writes(&self) -> Result<()> {
        if (self.config.causal || self.config.writer.is_some() || self.config.diffusion.is_some()) && self.after.scores.is_none() {
            return Ok(());
        }
        let what = self.scorer().unwrap_or("it only reads, and gives the vector of a text");
        bad(format!("this model ({}) does not write: {what}", self.config.arch))
    }

    /// An error if it writes by [diffusion](crate::diffusion): no token says anything of the next one.
    pub(crate) fn in_order(&self) -> Result<()> {
        match self.config.diffusion {
            None => Ok(()),
            Some(_) => bad(format!("this model ({}) writes by diffusion, and not a token after another", self.config.arch)),
        }
    }

    /// The states of some positions of a text read whole, for [`Model::output`].
    pub(crate) fn states_at(&self, tokens: &[u32], rows: &[u32]) -> Result<Tensor> {
        let x = self.start(&[tokens.to_vec().into()]);
        let mut session = self.session_here(None);
        let x = self.layers((x, tokens), None, &mut [(tokens.len(), &mut session)], 0, None, rows);
        x.map(|x| self.normalized(&x)).ok_or_else(|| Error::Format("no position to read".into()))
    }

    /// Whether it can tell how well a text answers another: [`Model::scores`].
    pub fn ranks(&self) -> bool {
        self.after.scores.is_some() && (self.config.classifier.yes_no || self.config.labels.is_empty())
    }

    /// The classes that it tells apart: see [`Model::classes_of`]. None if it does something else.
    pub fn classes(&self) -> &[String] {
        if self.config.classifier.yes_no { &[] } else { &self.config.labels }
    }

    /// What its classifier does, if it has one.
    fn scorer(&self) -> Option<&'static str> {
        let what = if self.ranks() { "it gives a score to a pair of texts" } else { "it says which class a text is of" };
        self.after.scores.is_some().then_some(what)
    }

    /// The values of each vector of [`Model::vectors`].
    pub fn vector_size(&self) -> usize {
        self.after.dense.last().map_or(self.config.embd, |l| l.weight.shape()[0])
    }

    /// The vector of each text, `[1, size]`, or one for each of its tokens with [`Pooling::None`]. As the model gives them:
    /// see [`normalize`]. It is an error if a text has no tokens or more than the model takes.
    pub fn vectors(&self, texts: &[Passage], pooling: Pooling) -> Result<Vec<Tensor>> {
        if let Some(what) = self.scorer().filter(|_| self.config.pooling.is_none()) {
            return bad(format!("this model ({}) does not give the vector of a text: {what}", self.config.arch));
        }
        let dense = |x| self.after.dense.iter().fold(x, |x: Tensor, l| l.forward(&x.to_device(l.weight.device())));
        no_grad(|| Ok(self.read_whole(texts, pooling)?.into_iter().map(dense).collect()))
    }

    /// How well the second text of each pair answers the first, more if it is higher. Each model has its own scale: only
    /// those of [`Classifier::yes_no`](super::Classifier::yes_no) are probabilities.
    pub fn scores(&self, pairs: &[Passage]) -> Result<Vec<f32>> {
        let (c, after) = (self.config.classifier, &self.after);
        let Some(scores) = &after.scores else {
            return bad(format!("this model ({}) gives no scores: it has no classifier", self.config.arch));
        };
        if !self.ranks() {
            return bad(format!("this model ({}) tells {} classes apart, and does not give a score", self.config.arch, self.classes().len()));
        }
        let one = |x: Tensor| {
            let x = after.logits(x, &self.config, scores);
            if c.yes_no { x.softmax(-1).to_vec()[0] } else { x.to_vec()[0] }
        };
        no_grad(|| Ok(self.read_whole(pairs, c.pooling)?.into_iter().map(one).collect()))
    }

    /// How likely each text, or pair of them, is of each of [`Model::classes`].
    pub fn classes_of(&self, texts: &[Passage]) -> Result<Vec<Vec<f32>>> {
        let (c, after) = (self.config.classifier, &self.after);
        let Some(scores) = after.scores.as_ref().filter(|_| !self.classes().is_empty()) else {
            return bad(format!("this model ({}) does not tell classes apart", self.config.arch));
        };
        let one = |x: Tensor| {
            let x = after.logits(x, &self.config, scores);
            if c.multi_label { x.sigmoid().to_vec() } else { x.softmax(-1).to_vec() }
        };
        no_grad(|| Ok(self.read_whole(texts, c.pooling)?.into_iter().map(one).collect()))
    }

    /// The states of each text after the last norm, already pooled.
    pub(super) fn read_whole(&self, texts: &[Passage], pooling: Pooling) -> Result<Vec<Tensor>> {
        for text in texts {
            if let Some(id) = text.tokens.iter().find(|&&id| id as usize >= self.vocabulary()) {
                return bad(format!("the model has no token {id}"));
            }
            match text.tokens.len() {
                0 => return bad("a text without tokens"),
                n if n > self.config.longest() => {
                    return bad(format!("a text of {n} tokens, and the model takes {}", self.config.longest()));
                }
                _ => {}
            }
        }
        let (mut out, mut rest) = (Vec::new(), texts);
        while let Some(first) = rest.first() {
            // Those that fit in a pass go together.
            let (mut count, mut tokens) = (1, first.tokens.len());
            while let Some(next) = rest.get(count).filter(|next| tokens + next.tokens.len() <= BATCH) {
                (count, tokens) = (count + 1, tokens + next.tokens.len());
            }
            let (now, later) = rest.split_at(count);
            out.extend(self.read_together(now, pooling));
            rest = later;
        }
        Ok(out)
    }

    fn read_together(&self, texts: &[Passage], pooling: Pooling) -> Vec<Tensor> {
        let lengths: Vec<usize> = texts.iter().map(|t| t.tokens.len()).collect();
        let all: usize = lengths.iter().sum();
        let mut wanted: Vec<u32> = Vec::new();
        let mut at = 0;
        for n in &lengths {
            let rows = match pooling {
                Pooling::First => at..at + 1,
                Pooling::Last => at + n - 1..at + n,
                Pooling::None | Pooling::Mean => at..at + n,
            };
            wanted.extend(rows.map(|i| i as u32));
            at += n;
        }
        let x = self.start(texts);
        let mut sessions: Vec<Session> = texts.iter().map(|_| self.session_here(None)).collect();
        let x = if self.config.causal && all > BATCH {
            // Only one text, in parts as in `Model::forward`.
            let parts = (0..all).step_by(BATCH).filter_map(|at| {
                let rows = BATCH.min(all - at);
                let here = at as u32..(at + rows) as u32;
                let wanted: Vec<u32> = wanted.iter().filter(|i| here.contains(i)).map(|i| i - at as u32).collect();
                self.layers((x.narrow(0, at, rows), &texts[0].tokens[at..at + rows]), None, &mut [(rows, &mut sessions[0])], all, None, &wanted)
            });
            joined(parts.collect(), 0)
        } else {
            let mut own: Vec<_> = lengths.iter().copied().zip(&mut sessions).collect();
            let tokens: Vec<u32> = texts.iter().flat_map(|t| t.tokens.iter().copied()).collect();
            self.layers((x, &tokens), None, &mut own, 0, None, &wanted).expect("some rows")
        };
        let x = self.normalized(&x);
        let mut at = 0;
        let each = lengths.iter().map(|&n| {
            let rows = if matches!(pooling, Pooling::First | Pooling::Last) { 1 } else { n };
            at += rows;
            let x = x.narrow(0, at - rows, rows);
            if pooling == Pooling::Mean { x.mean_axis(0).reshape(&[1, self.config.embd]) } else { x }
        });
        each.collect()
    }

    /// The states before the first layer.
    fn start(&self, texts: &[Passage]) -> Tensor {
        let tokens: Vec<u32> = texts.iter().flat_map(|t| t.tokens.iter().copied()).collect();
        let mut x = self.embed(&tokens);
        let rows = |table: &Tensor, rows: Vec<u32>| table.select(&rows).to_device(x.device());
        let positions = self.first.positions.as_ref().map(|table| {
            rows(table, texts.iter().flat_map(|t| 0..t.tokens.len() as u32).collect())
        });
        let kinds = self.first.kinds.as_ref().map(|table| {
            // RoBERTa has only one.
            let second = u32::from(table.shape()[0] > 1);
            let of = |t: &Passage| (0..t.tokens.len()).map(|i| if i < t.second { 0 } else { second }).collect::<Vec<_>>();
            rows(table, texts.iter().flat_map(of).collect())
        });
        for more in [kinds, positions].into_iter().flatten() {
            x = &x + &more;
        }
        match &self.first.norm {
            Some(norm) => self.config.norm(&x, &norm.to_device(x.device())),
            None => x,
        }
    }
}

/// Divides a vector by its norm `p`, 2 for the usual length. As in llama.cpp, 0 makes its largest value 32760, and those
/// below leave it as it is. One of zeros stays so.
pub fn normalize(vector: &mut [f32], p: i32) {
    let all = vector.iter().map(|&x| f64::from(x).abs());
    let length = match p {
        ..0 => return,
        0 => all.fold(0.0, f64::max) / 32760.0,
        _ => all.map(|x| x.powi(p)).sum::<f64>().powf(1.0 / f64::from(p)),
    };
    if length > 0.0 {
        vector.iter_mut().for_each(|x| *x = (f64::from(*x) / length) as f32);
    }
}

#[cfg(test)]
mod tests {
    use super::normalize;

    #[test]
    fn norms() {
        for (p, want) in [(-1, [3.0, -4.0]), (0, [24570.0, -32760.0]), (1, [3.0 / 7.0, -4.0 / 7.0]), (2, [0.6, -0.8])] {
            let mut v = [3.0f32, -4.0];
            normalize(&mut v, p);
            assert!(v.iter().zip(want).all(|(a, b): (&f32, f32)| (a - b).abs() <= 1e-6 * b.abs()), "{p}: {v:?}");
        }
        let mut none = [0.0f32; 2];
        normalize(&mut none, 2);
        assert_eq!(none, [0.0; 2]);
    }
}
