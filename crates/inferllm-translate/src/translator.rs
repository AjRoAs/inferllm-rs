//! Text in, text out: tokens, batches, and the bare output of the model.

use crate::llm::{Hints, Llm};
use crate::marian::Marian;
use crate::search::{Hypothesis, Search};
use crate::seq2seq::{Seq2Seq, tidy};
use crate::t5::T5;
use crate::weights::json;
use crate::{Error, Language};
use forja::{DType, Setup};
use spm::Spm;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

pub enum Engine {
    /// An encoder and a decoder, which translate sentences.
    Pair { model: Box<dyn Seq2Seq>, words: Box<Words> },
    /// A language model that is asked for the translation, of whole paragraphs.
    Llm(Box<Llm>),
}

/// How text becomes tokens of a [`Seq2Seq`].
pub enum Words {
    /// The vocabulary joins both languages and numbers its pieces apart from the `.spm` file, so
    /// the search is by text.
    Marian { spm: Spm, ids: HashMap<String, u32>, pieces: Vec<String>, unknown: u32 },
    /// One file for all the languages. The text starts with the token of the one to translate to.
    T5 { spm: Spm, target: String, vocabulary: usize },
}

pub struct Translator {
    pub engine: Engine,
    pub from: Language,
    pub to: Language,
    /// A language model only uses the limit of length.
    pub search: Search,
    /// Sentences translated at once. More are faster on a GPU, and take more memory. A language
    /// model takes them one by one.
    pub batch: usize,
    /// Called after each batch with how many of the sentences are done, and how many there are. What
    /// loses a mark is translated again, and counts again from the start.
    pub progress: Option<Progress>,
    path: PathBuf,
    on_cpu: bool,
    device: forja::Device,
    /// The type products compute in.
    compute: DType,
}

/// See [`Translator::progress`].
pub type Progress = Box<dyn Fn(usize, usize) + Send + Sync>;

fn spm(path: &Path) -> Result<Spm, Error> {
    let bytes = std::fs::read(path).map_err(|e| Error::File(path.to_path_buf(), e))?;
    Spm::from_bytes(&bytes).map_err(|e| Error::Model(format!("{}: {e}", path.display())))
}

impl Translator {
    /// Opens the directory of a model of Hugging Face, or a GGUF file of a language model, to
    /// translate between two languages given by their codes. `config.json` says the kind of model.
    pub fn open(path: &Path, from: &str, to: &str, setup: &Setup) -> Result<Translator, Error> {
        let kind = match path.is_dir() {
            true => json(&path.join("config.json"))?["model_type"].as_str().unwrap_or("").to_string(),
            false => String::new(),
        };
        setup.check_parts(&[])?;
        let engine = match kind.as_str() {
            "marian" => {
                let model = Marian::load(path, &setup.clone().whole()?)?;
                let words = Words::marian(path, model.config.vocabulary)?;
                Engine::Pair { model: Box::new(model), words: Box::new(words) }
            }
            "t5" => {
                let model = T5::load(path, &setup.clone().whole()?)?;
                let spm = spm(&path.join("spiece.model"))?;
                let words = Words::T5 { spm, target: String::new(), vocabulary: model.config.vocabulary };
                Engine::Pair { model: Box::new(model), words: Box::new(words) }
            }
            _ => Engine::Llm(Box::new(Llm::open(path, from, to, setup)?)),
        };
        let search = match &engine {
            Engine::Pair { model, .. } => Search::of(model.as_ref()),
            Engine::Llm(_) => Search { beams: 1, max_length: 1024, length_penalty: 1.0 },
        };
        let on_cpu = setup.device.name().starts_with("CPU");
        let batch = match &engine {
            _ if on_cpu => 8,
            // What it keeps of 32 long sentences takes 3 GiB more, and gains a tenth.
            Engine::Pair { words, .. } if matches!(**words, Words::T5 { .. }) => 16,
            _ => 32,
        };
        let mut translator = Translator {
            engine,
            from: Language::Other,
            to: Language::Other,
            search,
            batch,
            progress: None,
            path: path.into(),
            on_cpu,
            device: setup.device.clone(),
            compute: setup.compute,
        };
        translator.between(from, to)?;
        Ok(translator)
    }

    /// Changes the languages, given by their codes, without reading the weights again. An OPUS-MT
    /// has only its own pair, and takes any code.
    pub fn between(&mut self, from: &str, to: &str) -> Result<(), Error> {
        match &mut self.engine {
            Engine::Pair { words, .. } => {
                if let Words::T5 { spm, target, vocabulary } = words.as_mut() {
                    let token = format!("<2{}>", to.replace('-', "_"));
                    if spm.id(&token).is_none_or(|id| id as usize >= *vocabulary) {
                        return Err(Error::Language { code: to.into(), model: self.path.clone() });
                    }
                    *target = token;
                }
            }
            Engine::Llm(llm) => llm.between(from, to, &self.path)?,
        }
        (self.from, self.to) = (Language::from_code(from), Language::from_code(to));
        Ok(())
    }

    /// The tokens that the model reads to translate a text.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, Error> {
        self.encode_with(text, &Hints::default())
    }

    /// The same, with what a language model has to take into account. The others ignore it.
    pub fn encode_with(&self, text: &str, hints: &Hints) -> Result<Vec<u32>, Error> {
        match &self.engine {
            Engine::Pair { model, words } => {
                let settings = model.settings();
                let mut out = words.encode(text, &[settings.eos, settings.pad]);
                out.push(settings.eos);
                Ok(out)
            }
            Engine::Llm(llm) => llm.encode(text, hints),
        }
    }

    pub fn decode(&self, tokens: &[u32]) -> String {
        match &self.engine {
            Engine::Pair { model, words } => words.decode(tokens, &[model.settings().eos, model.settings().pad]),
            Engine::Llm(llm) => llm.decode(tokens),
        }
    }

    /// Whether a text is short enough to translate it whole. Models with an encoder were trained on
    /// sentences and tend to skip parts of longer texts.
    pub(crate) fn fits(&self, text: &str) -> bool {
        match &self.engine {
            Engine::Pair { model, words } => words.encode(text, &[]).len() < 256.min(model.settings().max_positions),
            Engine::Llm(llm) => llm.length(text) <= 384.min(self.search.max_length / 2),
        }
    }

    /// Hypotheses for every tokenized sentence, best first.
    pub fn hypotheses(&self, sentences: &[Vec<u32>]) -> Result<Vec<Vec<Hypothesis>>, Error> {
        let done = Mutex::new(0);
        let tell = |more: usize| {
            if let Some(progress) = &self.progress {
                // Held while telling, so that the numbers come in order.
                let mut done = done.lock().unwrap();
                *done += more;
                progress(*done, sentences.len());
            }
        };
        let model = match &self.engine {
            Engine::Pair { model, .. } => model.as_ref(),
            Engine::Llm(llm) => {
                let answer = |s: &Vec<u32>| {
                    let tokens = forja::autocast(self.compute, || llm.answer(s, self.search.max_length))?;
                    tidy(&self.device);
                    tell(1);
                    Ok(vec![Hypothesis { tokens, score: 0.0 }])
                };
                return sentences.iter().map(answer).collect();
            }
        };
        let limit = model.settings().max_positions;
        if let Some(s) = sentences.iter().find(|s| s.len() > limit) {
            return Err(Error::TooLong { tokens: s.len(), limit });
        }
        // Similar lengths together: less padding, and searches that end at the same time.
        let mut order: Vec<usize> = (0..sentences.len()).collect();
        order.sort_by_key(|&i| sentences[i].len());
        let mut out = vec![Vec::new(); sentences.len()];
        let run = |group: &[usize]| {
            let batch: Vec<&[u32]> = group.iter().map(|&i| sentences[i].as_slice()).collect();
            let out = forja::autocast(self.compute, || self.search.run(model, &batch));
            tidy(&self.device);
            tell(group.len());
            out
        };
        let groups: Vec<&[usize]> = order.chunks(self.batch.max(1)).collect();
        let workers = if self.on_cpu { groups.len().min(rayon::current_num_threads()) } else { 1 };
        let done: Vec<Vec<Vec<Hypothesis>>> =
            if workers < 2 { groups.iter().map(|g| run(g)).collect() } else { self.spread(&groups, workers, &run) };
        for (group, hypotheses) in groups.iter().zip(done) {
            group.iter().zip(hypotheses).for_each(|(&i, h)| out[i] = h);
        }
        Ok(out)
    }

    /// Runs the groups on several workers, each with its share of the threads: a product of a few
    /// rows gains little from many threads, and whole batches do not wait for each other.
    fn spread<T: Send>(&self, groups: &[&[usize]], workers: usize, run: &(dyn Fn(&[usize]) -> T + Sync)) -> Vec<T> {
        let threads = rayon::current_num_threads();
        // The longest first, so that none is left alone at the end.
        let taken = AtomicUsize::new(0);
        let mut done: Vec<(usize, T)> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|w| {
                    let share = threads / workers + (w < threads % workers) as usize;
                    let taken = &taken;
                    scope.spawn(move || {
                        let pool = rayon::ThreadPoolBuilder::new().num_threads(share).build().expect("threads");
                        let mut mine = Vec::new();
                        while let Some(i) = (groups.len() - 1).checked_sub(taken.fetch_add(1, Relaxed)) {
                            mine.push((i, pool.install(|| run(groups[i]))));
                        }
                        mine
                    })
                })
                .collect();
            handles.into_iter().flat_map(|h| h.join().expect("a worker panicked")).collect()
        });
        done.sort_by_key(|(i, _)| *i);
        done.into_iter().map(|(_, t)| t).collect()
    }

    /// The translation that the model gives to each sentence, with nothing done before or after.
    pub fn sentences(&self, sentences: &[&str]) -> Result<Vec<String>, Error> {
        let tokens = sentences.iter().map(|s| self.encode(s)).collect::<Result<Vec<_>, _>>()?;
        let all = self.hypotheses(&tokens)?;
        Ok(all.iter().map(|h| h.first().map_or(String::new(), |h| self.decode(&h.tokens))).collect())
    }
}

/// The codes of the languages that a [`Words::T5`] can translate to, from its `spiece.model`.
pub fn t5_languages(dir: &Path) -> Result<Vec<String>, Error> {
    let spm = spm(&dir.join("spiece.model"))?;
    let code = |id: u32| {
        let code = spm.piece(id)?.text.strip_prefix("<2")?.strip_suffix('>')?;
        // Others ask for a script, a country or a task.
        let language = code.split('_').next()?;
        let fine = (2..=3).contains(&language.len()) && language.chars().all(|c| c.is_ascii_lowercase());
        fine.then(|| code.to_string())
    };
    Ok((0..spm.len() as u32).filter_map(code).collect())
}

impl Words {
    /// `vocab.json` and `source.spm`.
    fn marian(dir: &Path, vocabulary: usize) -> Result<Words, Error> {
        let spm = spm(&dir.join("source.spm"))?;
        let path = dir.join("vocab.json");
        let mut pieces = vec![String::new(); vocabulary];
        let mut ids = HashMap::new();
        for (piece, id) in json(&path)?.as_object().into_iter().flatten() {
            let id = id.as_u64().filter(|&id| id < pieces.len() as u64);
            let id = id.ok_or_else(|| Error::Model(format!("{}: wrong id of {piece:?}", path.display())))?;
            pieces[id as usize] = piece.clone();
            ids.insert(piece.clone(), id as u32);
        }
        let unknown = ids.get("<unk>").copied();
        let unknown = unknown.ok_or_else(|| Error::Model(format!("{}: no <unk>", path.display())))?;
        Ok(Words::Marian { spm, ids, pieces, unknown })
    }

    /// Special tokens written in the text are only text.
    fn encode(&self, text: &str, special: &[u32]) -> Vec<u32> {
        match self {
            Words::Marian { spm, ids, unknown, .. } => {
                let id = |t: spm::Token| ids.get(&t.text).copied().filter(|id| !special.contains(id));
                spm.encode(text).into_iter().map(|t| id(t).unwrap_or(*unknown)).collect()
            }
            // As the reference: spaces in a row are one, and none at the end, where it would be a token.
            Words::T5 { spm, target, .. } => {
                let words: Vec<&str> = text.split(' ').filter(|w| !w.is_empty()).collect();
                spm.encode_ids(&format!("{target} {}", words.join(" ")))
            }
        }
    }

    fn decode(&self, tokens: &[u32], special: &[u32]) -> String {
        match self {
            Words::Marian { pieces, unknown, .. } => {
                let text: String = (tokens.iter().filter(|&t| !special.contains(t) && t != unknown))
                    .map(|&t| pieces[t as usize].as_str())
                    .collect();
                text.replace(spm::SPACE, " ").trim().to_string()
            }
            Words::T5 { spm, .. } => {
                let known: Vec<u32> = tokens.iter().copied().filter(|t| !special.contains(t)).collect();
                spm.decode(&known).trim().to_string()
            }
        }
    }
}
