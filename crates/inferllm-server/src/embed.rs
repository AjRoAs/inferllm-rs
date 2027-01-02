//! The vector of a text and the scores of several for a question: `/v1/embeddings` of OpenAI, `/embedding` of llama.cpp, and
//! `/v1/rerank` of Jina and llama.cpp, which also answers as Text Embeddings Inference if it is asked as there. And the
//! classes of a text: `/classify` of vLLM.

use super::*;
use inferllm_core::{Model, normalize};

/// Texts in a request, as in OpenAI.
const MOST: usize = 2048;
/// Tokens that go to the model at once, for the texts that others write not to wait for a whole request.
const TURN: usize = 512;

/// What is done with some texts.
#[derive(Clone, Copy)]
pub(super) enum Wanted {
    Vectors,
    Scores,
    Classes,
}

impl Wanted {
    /// Of each text, its vectors one after another, or its score.
    pub fn of(self, model: &Model, texts: &[Passage]) -> forja::Result<Vec<Vec<f32>>> {
        match self {
            Wanted::Vectors => {
                let all = model.vectors(texts, model.config.pooling.unwrap_or(Pooling::None))?;
                Ok(all.into_iter().map(|t| t.to_vec()).collect())
            }
            Wanted::Classes => model.classes_of(texts),
            Wanted::Scores => Ok(model.scores(texts)?.into_iter().map(|x| vec![x]).collect()),
        }
    }
}

pub(super) fn is(path: &str) -> bool {
    ["/embedding", "/embeddings", "/v1/embeddings", "/classify"].contains(&path) || ranks(path)
}

fn ranks(path: &str) -> bool {
    ["/rerank", "/reranking", "/v1/rerank", "/v1/reranking"].contains(&path)
}

impl Server<'_> {
    pub(super) fn read(&self, path: &str, body: &Map<String, Json>, gone: &dyn Fn() -> bool) -> Result<Json, Refusal> {
        let now = self.face.strengths();
        if self.adapter.is_some() || self.face.wish.loras.iter().zip(&now).any(|(l, s)| l.strength != *s) {
            return Err(Refusal(501, "only with the adapters that the model was loaded with, and their strengths".into(), None));
        }
        if path == "/classify" {
            self.classify(body, gone)
        } else if ranks(path) {
            self.rank(body, gone)
        } else { self.embed(path == "/v1/embeddings", body, gone)
        }
    }

    fn embed(&self, openai: bool, body: &Map<String, Json>, gone: &dyn Fn() -> bool) -> Result<Json, Refusal> {
        if !self.face.classes.is_empty() && self.face.pooling.is_none() {
            return Err(Refusal(501, "this model says which class a text is of: see /classify".into(), None));
        }
        if self.face.ranks && self.face.pooling.is_none() {
            return Err(Refusal(501, "this model gives scores to pairs of texts: see /v1/rerank".into(), None));
        }
        let pooling = self.face.pooling.unwrap_or(Pooling::None);
        if openai && pooling == Pooling::None {
            let why = "the model does not say what the vector of a text is made of: start the server with --pooling mean, cls or last";
            return bad(why);
        }
        let given = |name: &str| body.get(name).filter(|v| !v.is_null());
        let norm = match given("embd_normalize").map(|v| v.as_i64().and_then(|n| i32::try_from(n).ok())) {
            None => 2,
            Some(Some(n)) => n,
            Some(None) => return bad("embd_normalize must be a whole number"),
        };
        let packed = match given("encoding_format").map(|v| v.as_str()) {
            None | Some(Some("float")) => false,
            Some(Some("base64")) => true,
            _ => return bad("encoding_format must be float or base64"),
        };
        let asked = given("input").or(given("content"));
        let texts = match asked {
            None => return bad("input is required"),
            Some(Json::Array(all)) if all.first().is_some_and(|v| !v.is_number()) => {
                if all.len() > MOST {
                    return bad(format!("more than {MOST} texts in a request"));
                }
                all.iter().map(|v| self.passage(v)).collect::<Result<Vec<_>, _>>()?
            }
            Some(one) => vec![self.passage(one)?],
        };
        let tokens: usize = texts.iter().map(|t| t.tokens.len()).sum();
        let lengths: Vec<usize> = texts.iter().map(|t| t.tokens.len()).collect();
        let mut vectors = self.turns(texts, Wanted::Vectors, gone)?;
        if let Some(size) = given("dimensions") {
            // The first values of a vector are also one in the models trained for that.
            let whole = vectors[0].len();
            match size.as_u64() {
                Some(n) if pooling != Pooling::None && (1..=whole as u64).contains(&n) => {
                    vectors.iter_mut().for_each(|v| v.truncate(n as usize));
                }
                _ => return bad(format!("dimensions must be from 1 to {whole}")),
            }
        }
        if !openai {
            let one = |(index, (mut v, n)): (usize, (Vec<f32>, usize))| {
                let rows: Vec<Json> = match pooling {
                    Pooling::None => v.chunks(v.len() / n).map(Json::from).collect(),
                    _ => {
                        normalize(&mut v, norm);
                        vec![v.into()]
                    }
                };
                json!({"index": index, "embedding": rows})
            };
            return Ok(vectors.into_iter().zip(lengths).enumerate().map(one).collect());
        }
        let one = |(index, mut v): (usize, Vec<f32>)| {
            normalize(&mut v, norm);
            let mut out = json!({"index": index, "object": "embedding"});
            if packed {
                let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                (out["embedding"], out["encoding_format"]) = (base64(&bytes).into(), "base64".into());
            } else {
                out["embedding"] = v.into();
            }
            out
        };
        let data: Vec<Json> = vectors.into_iter().enumerate().map(one).collect();
        Ok(json!({"object": "list", "model": self.name, "data": data, "usage": {"prompt_tokens": tokens, "total_tokens": tokens}}))
    }

    fn classify(&self, body: &Map<String, Json>, gone: &dyn Fn() -> bool) -> Result<Json, Refusal> {
        let classes = &self.face.classes;
        if classes.is_empty() {
            return Err(Refusal(501, "this model does not tell classes apart".into(), None));
        }
        let pair = |v: &Json| match v.as_array().map(Vec::as_slice) {
            Some([Json::String(a), Json::String(b)]) => {
                self.measure(a)?;
                self.measure(b)?;
                self.short(self.tokenizer.pair(a, b, None))
            }
            _ => self.passage(v),
        };
        let texts = match body.get("input") {
            Some(Json::Array(all)) if all.first().is_some_and(|v| !v.is_number()) => {
                if all.len() > MOST {
                    return bad(format!("more than {MOST} texts in a request"));
                }
                all.iter().map(pair).collect::<Result<Vec<_>, _>>()?
            }
            None | Some(Json::Null) => return bad("input is required"),
            Some(one) => vec![self.passage(one)?],
        };
        let tokens: usize = texts.iter().map(|t| t.tokens.len()).sum();
        let all = self.turns(texts, Wanted::Classes, gone)?;
        let one = |(index, probs): (usize, Vec<f32>)| {
            let best = (0..probs.len()).max_by(|&a, &b| probs[a].total_cmp(&probs[b])).unwrap_or(0);
            json!({"index": index, "label": classes[best], "num_classes": probs.len(), "probs": probs})
        };
        let data: Vec<Json> = all.into_iter().enumerate().map(one).collect();
        let id = format!("classify-{:x}-{:x}", self.started, self.answers.fetch_add(1, Relaxed));
        Ok(json!({"id": id, "object": "list", "created": now(), "model": self.name, "data": data, "labels": classes,
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens, "completion_tokens": 0}}))
    }

    fn rank(&self, body: &Map<String, Json>, gone: &dyn Fn() -> bool) -> Result<Json, Refusal> {
        if !self.face.ranks {
            return Err(Refusal(501, "this model has no classifier to give scores with".into(), None));
        }
        let Some(query) = body.get("query").and_then(Json::as_str) else { return bad("query must be a text") };
        // Those who ask as in Text Embeddings Inference expect its answer.
        let theirs = body.contains_key("texts");
        let name = if theirs { "texts" } else { "documents" };
        let given = body.get(name).and_then(Json::as_array).filter(|all| !all.is_empty());
        let documents = given.and_then(|all| all.iter().map(|d| d.as_str().or(d["text"].as_str())).collect::<Option<Vec<&str>>>());
        let Some(documents) = documents else { return bad(format!("{name} must be a list of texts")) };
        if documents.len() > MOST {
            return bad(format!("more than {MOST} texts in a request"));
        }
        let most = match body.get("top_n").filter(|v| !v.is_null()).map(Json::as_u64) {
            None => documents.len(),
            Some(Some(n)) => usize::try_from(n).unwrap_or(usize::MAX),
            Some(None) => return bad("top_n must be a whole number"),
        };
        let whole = flag(body.get("return_text"), "return_text")?;
        let pair = |document: &&str| {
            self.measure(query)?;
            self.measure(document)?;
            self.short(self.tokenizer.pair(query, document, self.face.pairs.as_deref()))
        };
        let pairs = documents.iter().map(pair).collect::<Result<Vec<_>, _>>()?;
        let tokens: usize = pairs.iter().map(|t| t.tokens.len()).sum();
        let scores = self.turns(pairs, Wanted::Scores, gone)?;
        let mut all: Vec<(usize, f32)> = scores.iter().map(|s| s[0]).enumerate().collect();
        all.sort_by(|a, b| b.1.total_cmp(&a.1));
        all.truncate(most);
        if theirs {
            let one = |(index, score): (usize, f32)| {
                let mut out = json!({"index": index, "score": score});
                if whole {
                    out["text"] = documents[index].into();
                }
                out
            };
            return Ok(all.into_iter().map(one).collect());
        }
        let results: Vec<Json> = all.iter().map(|(i, score)| json!({"index": i, "relevance_score": score})).collect();
        Ok(json!({"object": "list", "model": self.name, "results": results, "usage": {"prompt_tokens": tokens, "total_tokens": tokens}}))
    }

    /// One text of a request, as text or as tokens.
    fn passage(&self, v: &Json) -> Result<Passage, Refusal> {
        match v {
            Json::String(text) => {
                self.measure(text)?;
                self.short(self.tokenizer.passage(text))
            }
            v => match self.prompts(Some(v))?.pop() {
                Some(tokens) if v[0].is_number() => self.short(tokens.into()),
                _ => bad("input must be a text, tokens, or a list of them"),
            },
        }
    }

    /// Unlike one that goes on, a text to read can fill the context.
    fn short(&self, text: Passage) -> Result<Passage, Refusal> {
        match text.tokens.len() {
            0 => bad("a text is empty"),
            n => self.fits(n - 1).map(|()| text),
        }
    }

    /// What the model makes of each text, a few at a time.
    fn turns(&self, texts: Vec<Passage>, wanted: Wanted, gone: &dyn Fn() -> bool) -> Result<Vec<Vec<f32>>, Refusal> {
        let closed = || Refusal(503, "the model was unloaded".into(), None);
        let (mut out, mut texts) = (Vec::with_capacity(texts.len()), texts.into_iter().peekable());
        while let Some(first) = texts.next() {
            let mut tokens = first.tokens.len();
            let mut turn = vec![first];
            while let Some(next) = texts.next_if(|next| tokens + next.tokens.len() <= TURN) {
                tokens += next.tokens.len();
                turn.push(next);
            }
            if gone() {
                return Err(Refusal(400, "the client has left".into(), None));
            }
            let (answer, done) = channel();
            self.face.orders.send(Order::Read(turn, wanted, answer)).map_err(|_| closed())?;
            out.extend(done.recv().map_err(|_| closed())?.map_err(|why| Refusal(500, why, None))?);
        }
        Ok(out)
    }
}

/// Bytes as a text, for the answers that ask for it.
fn base64(bytes: &[u8]) -> String {
    const SIGNS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for part in bytes.chunks(3) {
        let all = part.iter().chain(&[0; 2]).take(3).fold(0u32, |all, &b| all << 8 | u32::from(b));
        for i in 0..4 {
            let sign = SIGNS[(all >> (18 - 6 * i)) as usize & 63] as char;
            out.push(if i <= part.len() { sign } else { '=' });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn base64() {
        for (bytes, want) in [("", ""), ("a", "YQ=="), ("ab", "YWI="), ("abc", "YWJj"), ("abcd", "YWJjZA==")] {
            assert_eq!(super::base64(bytes.as_bytes()), want);
        }
        assert_eq!(super::base64(&[255, 254, 253]), "//79");
    }
}
