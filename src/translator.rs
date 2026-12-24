//! Text in, text out: tokens, batches, and the bare output of the model.

use crate::marian::{Marian, json};
use crate::search::{Hypothesis, Search};
use crate::{Error, Language};
use forja::{DType, Setup};
use spm::Spm;
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

pub struct Translator {
    pub model: Marian,
    pub from: Language,
    pub to: Language,
    pub search: Search,
    /// Sentences translated at once. More are faster on a GPU, and take more memory.
    pub batch: usize,
    on_cpu: bool,
    /// The type products compute in.
    compute: DType,
    spm: Spm,
    ids: HashMap<String, u32>,
    pieces: Vec<String>,
    unknown: u32,
}

impl Translator {
    /// Opens a model directory of Hugging Face: `config.json`, `vocab.json`, `source.spm` and the
    /// weights.
    pub fn open(dir: &Path, from: Language, to: Language, setup: &Setup) -> Result<Translator, Error> {
        setup.check_parts(&[])?;
        let setup = setup.clone().whole()?;
        let model = Marian::load(dir, &setup)?;
        let path = dir.join("source.spm");
        let bytes = std::fs::read(&path).map_err(|e| Error::File(path.clone(), e))?;
        let spm = Spm::from_bytes(&bytes).map_err(|e| Error::Model(format!("{}: {e}", path.display())))?;
        let path = dir.join("vocab.json");
        let mut pieces = vec![String::new(); model.config.vocabulary];
        let mut ids = HashMap::new();
        for (piece, id) in json(&path)?.as_object().into_iter().flatten() {
            let id = id.as_u64().filter(|&id| id < pieces.len() as u64);
            let id = id.ok_or_else(|| Error::Model(format!("{}: wrong id of {piece:?}", path.display())))?;
            pieces[id as usize] = piece.clone();
            ids.insert(piece.clone(), id as u32);
        }
        let unknown = ids.get("<unk>").copied();
        let unknown = unknown.ok_or_else(|| Error::Model(format!("{}: no <unk>", path.display())))?;
        let search = model.default_search();
        let on_cpu = setup.device.name().starts_with("CPU");
        let batch = if on_cpu { 8 } else { 32 };
        Ok(Translator { model, from, to, search, batch, on_cpu, compute: setup.compute, spm, ids, pieces, unknown })
    }

    /// The tokens of a sentence, `</s>` included.
    pub fn encode(&self, sentence: &str) -> Vec<u32> {
        // The vocabulary joins both languages and numbers its pieces apart from the `.spm` file, so
        // the search is by text. Special tokens written in the text are only text.
        let special = [self.model.config.eos, self.model.config.pad];
        let id =
            |t: spm::Token| self.ids.get(&t.text).copied().filter(|id| !special.contains(id)).unwrap_or(self.unknown);
        let mut out: Vec<u32> = self.spm.encode(sentence).into_iter().map(id).collect();
        out.push(self.model.config.eos);
        out
    }

    pub fn decode(&self, tokens: &[u32]) -> String {
        let c = &self.model.config;
        let text: String = (tokens.iter().filter(|&&t| t != c.eos && t != c.pad && t != self.unknown))
            .map(|&t| self.pieces[t as usize].as_str())
            .collect();
        text.replace(spm::SPACE, " ").trim().to_string()
    }

    /// Hypotheses for every tokenized sentence, best first.
    pub fn hypotheses(&self, sentences: &[Vec<u32>]) -> Result<Vec<Vec<Hypothesis>>, Error> {
        let limit = self.model.config.max_positions;
        if let Some(s) = sentences.iter().find(|s| s.len() > limit) {
            return Err(Error::TooLong { tokens: s.len(), limit });
        }
        // Similar lengths together: less padding, and searches that end at the same time.
        let mut order: Vec<usize> = (0..sentences.len()).collect();
        order.sort_by_key(|&i| sentences[i].len());
        let mut out = vec![Vec::new(); sentences.len()];
        let run = |group: &[usize]| {
            let batch: Vec<&[u32]> = group.iter().map(|&i| sentences[i].as_slice()).collect();
            forja::autocast(self.compute, || self.model.search(&batch, &self.search))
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
        let tokens: Vec<Vec<u32>> = sentences.iter().map(|s| self.encode(s)).collect();
        let all = self.hypotheses(&tokens)?;
        Ok(all.iter().map(|h| h.first().map_or(String::new(), |h| self.decode(&h.tokens))).collect())
    }
}
