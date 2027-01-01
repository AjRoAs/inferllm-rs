//! Models that read a text whole and then write another one, as T5.
//!
//! What a [`Session`] of one reads is the text, the token that starts the answer ([`Model::prompt`] puts it) and the answer.
//! It notes the tokens of the text until that one comes, and then reads them all at once.

use super::*;

/// How the names of the layers that write start.
pub(super) const WRITER: &str = "dec.";

/// The part of a model that writes what it answers to a text read whole.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Writer {
    pub layers: usize,
    /// The token before the first one that it writes.
    pub start: u32,
    /// Whether the states are made smaller before the output matrix when it is the table of embeddings.
    pub scaled: bool,
}

/// What a layer takes from the text.
#[derive(Clone)]
pub(crate) struct Cross {
    norm: Norm,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
}

/// What a [`Session`] has of a model that reads a text whole before it writes.
#[derive(Clone)]
pub(super) struct Written {
    /// The text, as far as it is known.
    source: Vec<u32>,
    /// That of the layers that write.
    pub(super) session: Session,
}

impl Written {
    pub(super) fn new(session: Session) -> Written {
        Written { source: Vec::new(), session }
    }

    pub(super) fn clear(&mut self) {
        self.source.clear();
        self.session.crossed.clear();
        self.session.back_to(0);
    }
}

impl Cross {
    pub(super) fn load(w: &Reader, i: usize, c: &Config) -> Result<Cross> {
        let linear = |s: &str| Linear::load(w, i, &format!("cross_attn_{s}"));
        let out = linear("o")?;
        Ok(Cross { norm: Norm::load(w, &format!("blk.{i}.cross_attn_norm"), c, out.weight.device())?, q: linear("q")?, k: linear("k")?, v: linear("v")?, out })
    }

    /// What the rows of each sequence add after reading its text.
    pub(super) fn forward(&self, c: &Config, x: &Tensor, shares: &Shares) -> Tensor {
        let rows = x.shape()[0];
        let q = c.split(self.q.forward(&c.norm(x, &self.norm)));
        let options = AttentionOptions { scale: c.score_scale, ..AttentionOptions::default() };
        let mut at = 0;
        let each = shares.own.iter().map(|own| {
            let (k, v) = own.crossed.expect("the text was read");
            at += own.rows;
            attention_with(&q.narrow(2, at - own.rows, own.rows), k, v, None, &options)
        });
        let all = joined(each.collect(), 2);
        self.out.forward(&all.permute(&[0, 2, 1, 3]).reshape(&[rows, c.heads * c.head_dim]))
    }
}

impl Config {
    /// `[1, heads, rows, head]`.
    fn split(&self, x: Tensor) -> Tensor {
        let rows = x.shape()[0];
        x.reshape(&[1, rows, self.heads, self.head_dim]).permute(&[0, 2, 1, 3])
    }

    /// That of the layers that write.
    pub(super) fn of_writer(&self, writer: &Writer, tied: bool) -> Config {
        Config {
            layers: writer.layers,
            unrotated: vec![true; writer.layers],
            windows: vec![None; writer.layers],
            within: WRITER,
            causal: true,
            writer: None,
            // The first T5, whose output matrix is the table of embeddings, and not those after.
            logit_scale: (tied && writer.scaled).then(|| (self.embd as f32).powf(-0.5)),
            ..self.clone()
        }
    }
}

impl Model {
    /// What to read for the model to answer `prompt`: with a token more if it writes only after reading all of it. An error
    /// if it is longer than what it reads.
    pub fn prompt(&self, mut prompt: Vec<u32>) -> Result<Vec<u32>> {
        let Some(writer) = &self.config.writer else { return Ok(prompt) };
        let most = self.config.longest();
        if prompt.len() > most {
            return Err(Error::Format(format!("the prompt has {} tokens, and the model reads {most}", prompt.len())));
        }
        if prompt.contains(&writer.start) {
            return Err(Error::Format(format!("token {}, which starts what the model writes, cannot be in the prompt", writer.start)));
        }
        prompt.push(writer.start);
        Ok(prompt)
    }

    /// If what it writes is another text, and not more of the one that it reads: the tokens of the longest that it reads, and
    /// the one that no text can have, which starts what it writes.
    pub fn answers(&self) -> Option<(usize, u32)> {
        self.config.writer.as_ref().map(|w| (self.config.longest(), w.start))
    }

    /// [`Model::writes`], and an error too if it is an answer to a text read whole: then no token of a text says anything of
    /// the next one. Nor does it if it writes by [diffusion](crate::diffusion).
    pub fn continues(&self) -> Result<()> {
        self.writes()?;
        self.in_order()?;
        match &self.config.writer {
            None => Ok(()),
            Some(_) => Err(Error::Format(format!("this model ({}) reads a text whole and answers it: it does not go on with one", self.config.arch))),
        }
    }

    /// [`Model::forward_batch`] of a model whose layers that write are `writer`.
    pub(super) fn answer(&self, writer: &Model, parts: &mut [Part]) -> Option<Tensor> {
        let start = self.config.writer.as_ref().expect("it has one").start;
        let mut next = Vec::new();
        for Part { tokens, session, logits } in parts {
            session.pos += tokens.len();
            let Written { source, session } = &mut **session.written.as_mut().expect("a session of this model");
            let mut tokens = *tokens;
            if session.crossed.is_empty() {
                let at = tokens.iter().position(|&t| t == start);
                source.extend(&tokens[..at.unwrap_or(tokens.len())]);
                tokens = &tokens[at.unwrap_or(tokens.len())..];
                assert!(*logits <= tokens.len(), "{} has no logits before the token that starts what it writes", self.config.arch);
                if tokens.is_empty() {
                    continue;
                }
                let text = [Passage::from(std::mem::take(source))];
                let seen = self.read_whole(&text, Pooling::None).unwrap_or_else(|e| panic!("{e}")).remove(0);
                let [text] = text;
                *source = text.tokens;
                let each = writer.layers.iter().map(|layer| {
                    let cross = layer.cross.as_ref().expect("it reads the text");
                    let seen = seen.to_device(layer.device());
                    (writer.config.split(cross.k.forward(&seen)), writer.config.split(cross.v.forward(&seen)))
                });
                session.crossed = each.collect();
            }
            next.push(Part { tokens, session, logits: *logits });
        }
        if next.is_empty() { None } else { writer.forward_batch(None, &mut next) }
    }
}
