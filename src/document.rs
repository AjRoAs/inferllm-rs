//! [`Translator::translate`]: whole texts, with what has to come out as it went in.

use crate::protect::Protector;
use crate::search::Hypothesis;
use crate::text::{halve, split_line, split_sentences};
use crate::translator::Translator;
use crate::{Error, numbers};
use std::ops::Range;

#[derive(Debug, Clone, Default)]
pub struct Options {
    pub protector: Protector,
    /// Reads consecutive lines as one paragraph, for texts cut at a fixed width.
    pub join_lines: bool,
}

/// A number of the source that the translation lacks and could not be put back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Warning {
    pub number: String,
    pub source: String,
    pub translation: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Output {
    pub text: String,
    pub warnings: Vec<Warning>,
}

/// A sentence for the model, with its protected parts.
struct Job {
    source: String,
    spans: Vec<Range<usize>>,
}

/// A piece of the output: text that is copied, or the result of a job.
enum Part {
    Copy(String),
    Job(usize),
}

impl Translator {
    /// Translates a text of any length. Lines, indentation, list marks and empty lines stay as they
    /// are; protected parts (see [`Protector`]) come out unchanged, and numbers keep their value.
    pub fn translate(&self, text: &str, options: &Options) -> Result<Output, Error> {
        let text = if options.join_lines { join_lines(text) } else { text.to_string() };
        let mut parts = Vec::new();
        let mut jobs = Vec::new();
        let mut fenced = false;
        for line in text.split_inclusive('\n') {
            // Code blocks of Markdown.
            let fence = line.trim_start().starts_with("```");
            if fence || fenced {
                fenced ^= fence;
                parts.push(Part::Copy(line.to_string()));
                continue;
            }
            let (head, body, tail) = split_line(line);
            parts.push(Part::Copy(head.to_string()));
            let mut at = 0;
            for r in split_sentences(body, self.from) {
                parts.push(Part::Copy(body[at..r.start].to_string()));
                at = r.end;
                let sentence = &body[r];
                self.plan(sentence, &options.protector.find(sentence), &mut parts, &mut jobs);
            }
            parts.push(Part::Copy(body[at..].to_string()));
            parts.push(Part::Copy(tail.to_string()));
        }

        let mut warnings = Vec::new();
        let done = self.run(&jobs, &mut warnings)?;
        let text = parts.into_iter().map(|p| match p {
            Part::Copy(s) => s,
            Part::Job(i) => done[i].clone(),
        });
        Ok(Output { text: text.collect(), warnings })
    }

    /// Splits a sentence into what is copied and what is translated.
    fn plan(&self, sentence: &str, spans: &[Range<usize>], parts: &mut Vec<Part>, jobs: &mut Vec<Job>) {
        if !has_words(sentence, spans) {
            parts.push(Part::Copy(sentence.to_string()));
            return;
        }
        // Tags around the sentence are not part of it.
        let tag = |r: &Range<usize>| sentence[r.clone()].starts_with('<');
        let (mut start, mut end, mut inner) = (0, sentence.len(), spans);
        while let [first, rest @ ..] = inner
            && tag(first)
            && sentence[start..first.start].trim().is_empty()
        {
            (start, inner) = (first.end, rest);
        }
        while let [rest @ .., last] = inner
            && tag(last)
            && sentence[last.end..end].trim().is_empty()
        {
            (end, inner) = (last.start, rest);
        }
        start += sentence[start..end].len() - sentence[start..end].trim_start().len();
        end = start + sentence[start..end].trim_end().len();
        let inside = |r: Range<usize>| -> Vec<Range<usize>> {
            let inner = inner.iter().filter(|s| r.start <= s.start && s.end <= r.end);
            inner.map(|s| s.start - r.start..s.end - r.start).collect()
        };
        let job = Job { source: sentence[start..end].to_string(), spans: inside(start..end) };
        parts.push(Part::Copy(sentence[..start].to_string()));
        if self.encode(&mask(&job, Marks::Letters).0).len() <= self.longest() {
            parts.push(Part::Job(jobs.len()));
            jobs.push(job);
        } else {
            // What does not fit is translated in halves.
            let cut = start + halve(&job.source, &job.spans);
            let next = cut + sentence[cut..end].len() - sentence[cut..end].trim_start().len();
            self.plan(&sentence[start..cut], &inside(start..cut), parts, jobs);
            parts.push(Part::Copy(sentence[cut..next].to_string()));
            self.plan(&sentence[next..end], &inside(next..end), parts, jobs);
        }
        parts.push(Part::Copy(sentence[end..].to_string()));
    }

    /// Longest sentence that is translated whole, in tokens. The models were trained on sentences,
    /// not on paragraphs, and tend to skip parts of longer ones.
    fn longest(&self) -> usize {
        256.min(self.model.config.max_positions)
    }

    fn run(&self, jobs: &[Job], warnings: &mut Vec<Warning>) -> Result<Vec<String>, Error> {
        let mut out = vec![None; jobs.len()];
        for style in [Marks::Letters, Marks::Brackets] {
            let left: Vec<usize> = (0..jobs.len()).filter(|&i| out[i].is_none()).collect();
            let masked: Vec<(String, Vec<String>)> = left.iter().map(|&i| mask(&jobs[i], style)).collect();
            let tokens: Vec<Vec<u32>> = masked.iter().map(|(text, _)| self.encode(text)).collect();
            for ((&i, (text, marks)), hypotheses) in left.iter().zip(&masked).zip(self.hypotheses(&tokens)?) {
                out[i] = self.choose(&jobs[i], text, marks, &hypotheses, warnings);
            }
        }
        // What is left lost a mark both times.
        (out.into_iter().zip(jobs)).map(|(o, job)| o.map_or_else(|| self.around(job, warnings), Ok)).collect()
    }

    /// Of the hypotheses with every mark, the first with every number, or else the first. `None` if
    /// all lack a mark.
    fn choose(
        &self,
        job: &Job,
        masked: &str,
        marks: &[String],
        hypotheses: &[Hypothesis],
        warnings: &mut Vec<Warning>,
    ) -> Option<String> {
        let mut best: Option<(String, numbers::Check)> = None;
        for h in hypotheses {
            let text = self.decode(&h.tokens);
            if !marks.iter().all(|m| appears_once(&text, m)) {
                continue;
            }
            let check = numbers::check(masked, self.from, &text, self.to);
            let perfect = check.missing.is_empty();
            if perfect || best.is_none() {
                best = Some((text, check));
            }
            if perfect {
                break;
            }
        }
        let (text, check) = best?;
        if let Some(fixed) = numbers::repair(&text, &check, self.from, self.to) {
            return Some(unmask(&fixed, marks, job));
        }
        let text = unmask(&text, marks, job);
        warnings.extend(check.missing.into_iter().map(|n| Warning {
            number: n.text,
            source: job.source.clone(),
            translation: text.clone(),
        }));
        Some(text)
    }

    /// Translates what is between the protected parts, each stretch on its own. The order of the
    /// source stays, which may not be the best one, but nothing is lost.
    fn around(&self, job: &Job, warnings: &mut Vec<Warning>) -> Result<String, Error> {
        let mut out = String::new();
        let mut at = 0;
        let end = job.source.len()..job.source.len();
        for r in job.spans.iter().cloned().chain([end]) {
            let between = &job.source[at..r.start];
            let words = between.trim_matches(|c: char| !c.is_alphanumeric());
            if has_words(words, &[]) {
                let start = between.find(words).unwrap();
                let inner = Job { source: words.to_string(), spans: Vec::new() };
                out.push_str(&between[..start]);
                out.push_str(&self.run(&[inner], warnings)?[0]);
                out.push_str(&between[start + words.len()..]);
            } else {
                out.push_str(between);
            }
            out.push_str(&job.source[r.clone()]);
            at = r.end;
        }
        Ok(out)
    }
}

fn has_words(text: &str, protected: &[Range<usize>]) -> bool {
    text.char_indices().any(|(i, c)| c.is_alphabetic() && !protected.iter().any(|r| r.contains(&i)))
}

/// What stands for a protected part inside the model. Of 21 kinds tried in 150 sentences from
/// Spanish and the best 7 in 150 from English, letters came out whole in 146 and 148, and brackets
/// in 150 and 143.
#[derive(Clone, Copy)]
enum Marks {
    /// `XYZ`, `XKW`... They read as names, and do not mix with the numbers.
    Letters,
    /// `[0]`, `[1]`...
    Brackets,
}

/// The sentence with marks that it did not have, and the marks.
fn mask(job: &Job, style: Marks) -> (String, Vec<String>) {
    let candidate = |i: usize| match style {
        Marks::Letters => {
            const NAMES: [&str; 5] = ["XYZ", "XKW", "QZX", "ZKX", "KQZ"];
            // Beyond, the digits of `i` in letters.
            let spelled = || i.to_string().bytes().map(|d| char::from(b"XZKQWJVBDG"[(d - b'0') as usize])).collect();
            NAMES.get(i).map_or_else(spelled, |s| s.to_string())
        }
        Marks::Brackets => format!("[{i}]"),
    };
    let mut marks: Vec<String> = Vec::new();
    let mut fresh = (0..).map(candidate).filter(|m| m.len() >= 3 && !job.source.contains(m.as_str()));
    let mut text = String::new();
    let mut at = 0;
    for r in &job.spans {
        let apart = |m: &String| marks.iter().all(|o| !o.contains(m.as_str()) && !m.contains(o.as_str()));
        let mark = fresh.find(apart).expect("there is always another mark");
        text.push_str(&job.source[at..r.start]);
        text.push_str(&mark);
        at = r.end;
        marks.push(mark);
    }
    text.push_str(&job.source[at..]);
    (text, marks)
}

/// Puts the protected parts in place of their marks, in one pass: a part may contain a mark.
fn unmask(text: &str, marks: &[String], job: &Job) -> String {
    let mut found: Vec<(usize, usize)> =
        marks.iter().enumerate().filter_map(|(k, m)| Some((text.find(m.as_str())?, k))).collect();
    found.sort();
    let mut out = String::new();
    let mut at = 0;
    for (i, k) in found {
        out.push_str(&text[at..i]);
        out.push_str(&job.source[job.spans[k].clone()]);
        at = i + marks[k].len();
    }
    out + &text[at..]
}

/// As a word of its own.
fn appears_once(text: &str, mark: &str) -> bool {
    let mut found = text.match_indices(mark);
    let (Some((i, _)), None) = (found.next(), found.next()) else { return false };
    let letter = |c: Option<char>| c.is_some_and(char::is_alphanumeric);
    !letter(text[..i].chars().next_back()) && !letter(text[i + mark.len()..].chars().next())
}

/// Joins the lines of each paragraph. Lines with a list or heading mark start their own.
fn join_lines(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        let (head, body, _) = split_line(line);
        let joins = !body.is_empty() && head.trim().is_empty();
        let previous = out.trim_end_matches(['\n', '\r']);
        if joins && out[previous.len()..].matches('\n').count() == 1 && !previous.is_empty() {
            out.truncate(previous.trim_end().len());
            out.push(' ');
            out.push_str(line.trim_start());
        } else {
            out.push_str(line);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(source: &str) -> Job {
        Job { spans: Protector::default().find(source), source: source.to_string() }
    }

    #[test]
    fn paragraphs() {
        let text = "Una frase\ncortada en\ntres.\n\nOtra\r\n  más.\n- lista\n- dos\n\n\nFin\n";
        assert_eq!(join_lines(text), "Una frase cortada en tres.\n\nOtra más.\n- lista\n- dos\n\n\nFin\n");
    }

    #[test]
    fn marks() {
        let j = job("Ver a.com, XYZ y b.com [0]");
        let (text, marks) = mask(&j, Marks::Letters);
        assert_eq!(text, "Ver XKW, XYZ y QZX [0]");
        assert_eq!(unmask("See QZX and XKW", &marks, &j), "See b.com and a.com");
        assert_eq!(mask(&j, Marks::Brackets).0, "Ver [1], XYZ y [2] [0]");
        let j = job(&"a.com ".repeat(300));
        for style in [Marks::Letters, Marks::Brackets] {
            let (text, marks) = mask(&j, style);
            assert_eq!(marks.len(), 300);
            assert!(marks.iter().all(|m| appears_once(&text, m)));
            assert_eq!(unmask(&text, &marks, &j), j.source);
        }
        assert!(!appears_once("los XYZs", "XYZ") && !appears_once("XYZ XYZ", "XYZ") && !appears_once("", "XYZ"));
    }
}
