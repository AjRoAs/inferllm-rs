//! Decisions with any model that writes in order: of a state and some questions, how likely each answer is, in the JSON
//! of Jev. Nothing is written: the model reads the question, and the scores of the labels of its options (`A`, `B`...)
//! as the next token are the answer.
//!
//! The prompts and the sum are those of the method without training (L0) of AnyJev, by Nokia, Apache-2.0:
//! <https://github.com/nokia-applied-research/AnyJev>. The options are read in every rotation, so that each one is once
//! in each place, and the logarithms of their probabilities are averaged: the taste of the model for a letter or a place
//! goes away. Its correction with the answers to other states is not done, because here there is only one.

use forja::{DType, Error, Result};
use inferllm_core::{Model, Template, Tokenizer};
use serde_json::{Map, Value as Json, json};

const SYSTEM: &str = "You are a decision function. You will be given a state and one question. Reply with the answer label \
    only: no words, no punctuation, no explanation.";

fn err(text: impl Into<String>) -> Error {
    Error::Format(text.into())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Choice,
    Noul,
    Score,
}

#[derive(Debug)]
struct Question {
    id: String,
    kind: Kind,
    text: String,
    /// The options, the levels from the lowest one, or yes and no.
    options: Vec<String>,
    /// What the model reads of each option.
    shown: Vec<String>,
}

/// What to decide.
#[derive(Debug)]
pub struct Request {
    state: String,
    questions: Vec<Question>,
}

/// A question as the model reads it once.
struct Prompt {
    tokens: Vec<u32>,
    /// The token that answers each option.
    labels: Vec<u32>,
}

/// The prompts of a [`Request`] for a model.
pub struct Prompts {
    questions: Vec<(Question, Vec<Prompt>)>,
}

/// Fails if `object` has a field that is not one of `known`: ignoring it would give another answer without saying so.
fn only(object: &Map<String, Json>, known: &[&str], what: &str) -> Result<()> {
    match object.keys().find(|key| !known.contains(&key.as_str())) {
        Some(key) => Err(err(format!("{what}: the field {key:?} is not supported"))),
        None => Ok(()),
    }
}

/// JSON as the model reads it: a text as it is, and a conversation as a line for each message.
fn written(value: &Json) -> String {
    let line = |m: &Json| match m.as_object() {
        Some(o) if o.len() == 2 => Some(format!("{}: {}", o.get("role")?.as_str()?, o.get("content")?.as_str()?)),
        _ => None,
    };
    match value {
        Json::Null => String::new(),
        Json::String(text) => text.clone(),
        Json::Array(all) if !all.is_empty() => {
            all.iter().map(line).collect::<Option<Vec<_>>>().map_or_else(|| format!("{value:#}"), |lines| lines.join("\n"))
        }
        _ => format!("{value:#}"),
    }
}

impl Question {
    fn new(id: &str, json: &Json) -> Result<Question> {
        let bad = |what: &str| err(format!("question {id:?}: {what}"));
        let fields = json.as_object().ok_or_else(|| bad("it is not an object"))?;
        only(fields, &["type", "instructions", "criteria"], &format!("question {id:?}"))?;
        let mut text = match &json["instructions"] {
            Json::Null => return Err(bad("it has no instructions")),
            other => written(other),
        };
        let criteria = fields.get("criteria").filter(|c| !c.is_null());
        let described = |name: &str, about: &Json| match about {
            Json::Null => Ok(name.to_string()),
            Json::String(about) => Ok(format!("{name}: {about}")),
            _ => Err(bad(&format!("the description of {name:?} is not a text"))),
        };
        let (kind, options, shown) = match json["type"].as_str() {
            Some("choice") => {
                let all = criteria.and_then(Json::as_object).ok_or_else(|| bad("a choice needs criteria, an object with its options"))?;
                if !(2..=26).contains(&all.len()) {
                    return Err(bad(&format!("{} options, and there can be from 2 to 26", all.len())));
                }
                let shown = all.iter().map(|(name, about)| described(name, about)).collect::<Result<_>>()?;
                (Kind::Choice, all.keys().cloned().collect(), shown)
            }
            Some("score") => {
                let all = criteria.and_then(Json::as_array).ok_or_else(|| bad("a score needs criteria, a list with its levels"))?;
                if !(2..=10).contains(&all.len()) {
                    return Err(bad(&format!("{} levels, and there can be from 2 to 10", all.len())));
                }
                let level = |l: &Json| l.as_str().map(str::to_string).ok_or_else(|| bad("a level is not a text"));
                let levels: Vec<String> = all.iter().map(level).collect::<Result<_>>()?;
                (Kind::Score, levels.clone(), levels)
            }
            Some("noul") => {
                if let Some(criteria) = criteria {
                    let criteria = criteria.as_object().ok_or_else(|| bad("the criteria of a noul are an object"))?;
                    only(criteria, &["true", "false"], &format!("question {id:?}, criteria"))?;
                    for (key, name) in [("true", "Yes"), ("false", "No")] {
                        if let Some(about) = criteria.get(key).filter(|about| !about.is_null()) {
                            text = format!("{text}\n{}", described(name, about)?);
                        }
                    }
                }
                let options = vec!["Yes".to_string(), "No".to_string()];
                (Kind::Noul, options.clone(), options)
            }
            _ => return Err(bad("its type is not choice, noul or score")),
        };
        Ok(Question { id: id.into(), kind, text, options, shown })
    }

    /// The prompt whose options start at the one in `shift`, with `labels` for each place.
    fn prompt(&self, state: &str, shift: usize, labels: &[String]) -> String {
        let n = self.shown.len();
        let state = if state.is_empty() { "(empty)" } else { state };
        let lines = || {
            let line = |(at, label): (usize, &String)| format!("{label}. {}\n", self.shown[(at + shift) % n]);
            labels.iter().enumerate().map(line).collect::<String>()
        };
        let asked = match self.kind {
            Kind::Choice => format!("Options:\n{}Answer with the letter only.", lines()),
            Kind::Noul => format!("Answer {} or {}.", self.shown[shift % n], self.shown[(shift + 1) % n]),
            Kind::Score => {
                let what = if labels[0] == "1" { "number" } else { "letter" };
                format!("Pick the level that applies (the levels are ordered):\n{}Answer with the {what} only.", lines())
            }
        };
        format!("State:\n{state}\n\nQuestion: {}\n{asked}", self.text)
    }

    /// The labels of the places, and the token of each one.
    fn labels(&self, tokenizer: &Tokenizer) -> Result<(Vec<String>, Vec<u32>)> {
        let n = self.options.len();
        let letters = || (b'A'..=b'Z').take(n).map(|c| char::from(c).to_string()).collect::<Vec<_>>();
        let found = |labels: Vec<String>| tokens_of(tokenizer, &labels).map(|ids| (labels, ids));
        match self.kind {
            Kind::Choice => found(letters()),
            Kind::Noul => found(self.options.clone()),
            // Ten levels need a token for 10, which many models do not have.
            Kind::Score => found((1..=n).map(|i| i.to_string()).collect()).or_else(|_| found(letters())),
        }
    }

    /// How sure the model is, and its answer. `probabilities` are those of the options.
    fn answer(&self, probabilities: &[f64], mass: f64) -> Json {
        let n = probabilities.len() as f64;
        let (best, top) = probabilities.iter().enumerate().fold((0, 0.0), |a, (i, &p)| if p > a.1 { (i, p) } else { a });
        let confidence = ((top - 1.0 / n) / (1.0 - 1.0 / n)).clamp(0.0, 1.0);
        let named = |names: Vec<String>| names.into_iter().zip(probabilities).map(|(name, &p)| (name, json!(p))).collect::<Map<_, _>>();
        let places = || (0..self.options.len()).map(|i| i.to_string());
        match self.kind {
            Kind::Choice => json!({"type": "choice", "choice": self.options[best], "probabilities": named(self.options.clone()),
                "confidence": confidence, "label_mass": mass}),
            Kind::Noul => json!({"type": "noul", "noul": probabilities[0], "label_mass": mass}),
            Kind::Score => {
                let score: f64 = probabilities.iter().enumerate().map(|(i, p)| i as f64 * p).sum();
                let legend: Map<_, _> = places().zip(self.options.iter().map(|o| json!(o))).collect();
                json!({"type": "score", "score": score, "legend": legend, "probabilities": named(places().collect()),
                    "confidence": confidence, "label_mass": mass})
            }
        }
    }
}

/// The only token of each label, alone or after a space.
fn tokens_of(tokenizer: &Tokenizer, labels: &[String]) -> Result<Vec<u32>> {
    let mut all = Vec::new();
    for label in labels {
        let one = |text: String| match tokenizer.encode_raw(&text, false)[..] {
            [id] => Some(id),
            _ => None,
        };
        let id = one(label.clone()).or_else(|| one(format!(" {label}")));
        let id = id.ok_or_else(|| err(format!("this model has no token for the answer {label:?}")))?;
        if all.contains(&id) {
            return Err(err(format!("this model has the same token for {label:?} and for another answer")));
        }
        all.push(id);
    }
    Ok(all)
}

fn log_sum_exp(all: impl Iterator<Item = f64> + Clone) -> f64 {
    let top = all.clone().fold(f64::NEG_INFINITY, f64::max);
    top + all.map(|x| (x - top).exp()).sum::<f64>().ln()
}

/// The probability of each option, from the logits that its label had in each rotation: `rotations[s][j]` is that of the
/// option `(j + s) % n`, in the place `j`.
fn combine(rotations: &[Vec<f64>]) -> Vec<f64> {
    let n = rotations[0].len();
    let mut sums = vec![0.0; n];
    for (shift, logits) in rotations.iter().enumerate() {
        let all = log_sum_exp(logits.iter().copied());
        for (j, logit) in logits.iter().enumerate() {
            sums[(j + shift) % n] += (logit - all).max(1e-12f64.ln()) / rotations.len() as f64;
        }
    }
    let all = log_sum_exp(sums.iter().copied());
    sums.iter().map(|sum| (sum - all).exp()).collect()
}

impl Request {
    /// `{"state": ..., "questions": {ID: {"type": "choice"|"noul"|"score", "instructions": ..., "criteria": ...}}}`. Its
    /// `model` is not looked at.
    pub fn new(json: &Json) -> Result<Request> {
        let fields = json.as_object().ok_or_else(|| err("the request is not an object"))?;
        only(fields, &["model", "state", "questions"], "the request")?;
        let state = fields.get("state").ok_or_else(|| err("the request has no state"))?;
        let questions = fields.get("questions").and_then(Json::as_object).filter(|q| !q.is_empty());
        let questions = questions.ok_or_else(|| err("the request has no questions, an object with one or more"))?;
        let questions = questions.iter().map(|(id, q)| Question::new(id, q)).collect::<Result<_>>()?;
        Ok(Request { state: written(state), questions })
    }

    /// What the model will read. It needs no weights, so what is wrong is known before reading them.
    pub fn prompts(self, tokenizer: &Tokenizer, template: &Template) -> Result<Prompts> {
        // An answer that starts with a thought does not start with its label.
        let vars = Map::from_iter([("enable_thinking".to_string(), json!(false))]);
        let mut questions = Vec::new();
        for q in self.questions {
            let (labels, ids) = q.labels(tokenizer)?;
            // The order of the levels says something.
            let shifts = if q.kind == Kind::Score { 1 } else { ids.len() };
            let mut prompts = Vec::new();
            for shift in 0..shifts {
                let user = q.prompt(&self.state, shift, &labels);
                let messages = json!([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]);
                let tokens = tokenizer.encode_chat(&template.render(&messages, &vars, true)?);
                // Yes and no are their own labels: what moves is the order in which they are named.
                let labels = (0..ids.len()).map(|j| ids[if q.kind == Kind::Noul { (j + shift) % ids.len() } else { j }]).collect();
                prompts.push(Prompt { tokens, labels });
            }
            questions.push((q, prompts));
        }
        Ok(Prompts { questions })
    }
}

impl Prompts {
    fn all(&self) -> impl Iterator<Item = &Prompt> {
        self.questions.iter().flat_map(|(_, prompts)| prompts)
    }

    /// The tokens of the longest one.
    pub fn room(&self) -> usize {
        self.all().map(|p| p.tokens.len()).max().unwrap_or(0)
    }

    /// `{"answers": {ID: ...}, "usage": ...}`. `label_mass` is how likely it was that the model answered with one of the
    /// labels: with little, it was going to say something else, and the probabilities say less.
    pub fn answers(&self, model: &Model, cache: Option<DType>) -> Result<Json> {
        model.continues()?;
        if self.room() > model.config.context {
            return Err(err(format!("a question takes {} tokens and the context is {}", self.room(), model.config.context)));
        }
        let (mut session, mut before, mut read) = (model.session(cache), &[][..], 0);
        let mut answers = Map::new();
        for (q, prompts) in &self.questions {
            let (mut rotations, mut mass) = (Vec::new(), 0.0);
            for Prompt { tokens, labels } in prompts {
                // The state is read once if the model can go back. The last token always is, to have its logits.
                let same = before.iter().zip(tokens).take_while(|(a, b)| a == b).count().min(tokens.len() - 1);
                let kept = session.truncate(same);
                let logits = forja::no_grad(|| model.forward(&tokens[kept..], &mut session).to_vec());
                (before, read) = (tokens, read + tokens.len() - kept);
                let of: Vec<f64> = labels.iter().map(|&id| logits[id as usize] as f64).collect();
                let each = (log_sum_exp(of.iter().copied()) - log_sum_exp(logits.iter().map(|&x| x as f64))).exp();
                if !each.is_finite() {
                    return Err(err(format!("question {:?}: the model gives logits that are not numbers", q.id)));
                }
                mass += each / prompts.len() as f64;
                rotations.push(of);
            }
            answers.insert(q.id.clone(), q.answer(&combine(&rotations), mass));
        }
        Ok(json!({"answers": answers, "usage": {"input_tokens": read, "output_tokens": 0}}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn question(json: Json) -> Result<Question> {
        Question::new("q", &json)
    }

    fn close(got: &[f64], want: &[f64]) {
        assert!(got.len() == want.len() && got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-9), "{got:?} {want:?}");
    }

    /// What AnyJev says of its sum: a taste for each place, added to the logits, goes away.
    #[test]
    fn the_place_does_not_matter() {
        let (options, places) = ([1.0, -0.5, 2.0], [3.0, 0.0, -1.0]);
        let rotations: Vec<Vec<f64>> = (0..3).map(|s| (0..3).map(|j| options[(j + s) % 3] + places[j]).collect()).collect();
        let all = log_sum_exp(options.iter().copied());
        close(&combine(&rotations), &options.map(|x| (x - all).exp()));
    }

    #[test]
    fn prompts_are_those_of_anyjev() {
        let letters = ["A", "B"].map(String::from);
        let q = question(json!({"type": "choice", "instructions": "Who?", "criteria": {"sales": null, "help": "it broke"}})).unwrap();
        assert_eq!(
            q.prompt("hi", 1, &letters),
            "State:\nhi\n\nQuestion: Who?\nOptions:\nA. help: it broke\nB. sales\nAnswer with the letter only."
        );
        let q = question(json!({"type": "noul", "instructions": "Angry?"})).unwrap();
        assert_eq!(q.prompt("", 0, &q.options), "State:\n(empty)\n\nQuestion: Angry?\nAnswer Yes or No.");
        assert_eq!(q.prompt("", 1, &q.options), "State:\n(empty)\n\nQuestion: Angry?\nAnswer No or Yes.");
        let q = question(json!({"type": "noul", "instructions": "Angry?", "criteria": {"true": "shouts", "false": null}})).unwrap();
        assert_eq!(q.prompt("", 0, &q.options), "State:\n(empty)\n\nQuestion: Angry?\nYes: shouts\nAnswer Yes or No.");
        let q = question(json!({"type": "score", "instructions": "Urgent?", "criteria": ["no", "yes"]})).unwrap();
        let want = "State:\nhi\n\nQuestion: Urgent?\nPick the level that applies (the levels are ordered):\n1. no\n2. yes\nAnswer with the number only.";
        assert_eq!(q.prompt("hi", 0, &["1", "2"].map(String::from)), want);
        assert!(q.prompt("hi", 0, &letters).ends_with("A. no\nB. yes\nAnswer with the letter only."));
    }

    #[test]
    fn states() {
        let talk = json!([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ñ"}]);
        assert_eq!(written(&talk), "user: hi\nassistant: ñ");
        assert_eq!(written(&json!({"a": "ñ"})), "{\n  \"a\": \"ñ\"\n}");
        // Nothing of a message is lost.
        assert!(written(&json!([{"role": "user", "content": "hi", "name": "Ann"}])).contains("Ann"));
        assert_eq!(written(&Json::Null), "");
    }

    #[test]
    fn answers() {
        let q = question(json!({"type": "score", "instructions": "?", "criteria": ["a", "b", "c"]})).unwrap();
        let got = q.answer(&[0.25, 0.25, 0.5], 1.0);
        assert_eq!((&got["score"], &got["legend"]["2"], &got["probabilities"]["2"]), (&json!(1.25), &json!("c"), &json!(0.5)));
        close(&[got["confidence"].as_f64().unwrap()], &[0.25]);
    }

    #[test]
    fn wrong_requests_are_errors() {
        let many: Map<_, _> = (0..27).map(|i| (i.to_string(), Json::Null)).collect();
        for bad in [
            json!("?"),
            json!({"type": "noul"}),
            json!({"type": "boxes", "instructions": "?"}),
            json!({"type": "choice", "instructions": "?"}),
            json!({"type": "choice", "instructions": "?", "criteria": ["a", "b"]}),
            json!({"type": "choice", "instructions": "?", "criteria": {"a": null}}),
            json!({"type": "choice", "instructions": "?", "criteria": {"a": null, "b": 3}}),
            json!({"type": "choice", "instructions": "?", "criteria": many}),
            json!({"type": "choice", "instructions": "?", "criteria": {"a": null, "b": null}, "multiple": true}),
            json!({"type": "score", "instructions": "?", "criteria": ["a"]}),
            json!({"type": "score", "instructions": "?", "criteria": ["a", 2]}),
            json!({"type": "noul", "instructions": "?", "criteria": {"yes": "a"}}),
        ] {
            assert!(question(bad.clone()).is_err(), "{bad}");
        }
        let fine = json!({"type": "noul", "instructions": "?"});
        assert!(Request::new(&json!({"model": "jev", "state": null, "questions": {"q": fine}})).is_ok());
        for bad in [json!([]), json!({"state": ""}), json!({"state": "", "questions": {}}), json!({"questions": {"q": fine}}),
            json!({"state": "", "questions": {"q": fine}, "files": []})] {
            assert!(Request::new(&bad).is_err(), "{bad}");
        }
    }
}
