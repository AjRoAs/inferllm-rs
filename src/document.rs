//! [`Translator::translate`]: whole texts, with what has to come out as it went in.

use crate::glossary::{Glossary, capitalized, mentions};
use crate::llm::Hints;
use crate::protect::Protector;
use crate::search::Hypothesis;
use crate::text::{halve, split_line, split_sentences};
use crate::translator::{Engine, Translator};
use crate::{Error, numbers};
use std::ops::Range;

#[derive(Debug, Clone, Default)]
pub struct Options {
    pub protector: Protector,
    /// Terms whose translation is decided.
    pub glossary: Glossary,
    /// How many lines before each one, without counting the empty ones, are given to the model to
    /// understand it. Only for language models.
    pub context: usize,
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

/// A part of a text that the model does not decide.
#[derive(Debug, Clone, PartialEq)]
struct Span {
    range: Range<usize>,
    /// What comes out in its place.
    out: String,
    /// Whether it is a term of the glossary, and not something to keep.
    term: bool,
}

/// What the model translates at once, a sentence or a paragraph, with its fixed parts.
struct Job {
    source: String,
    spans: Vec<Span>,
    context: String,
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
        let paragraphs = matches!(self.engine, Engine::Llm(_));
        if options.context > 0 && !paragraphs {
            return Err(Error::Unsupported("only language models use the lines before as context"));
        }
        let text = if options.join_lines { join_lines(text) } else { text.to_string() };
        let mut parts = Vec::new();
        let mut jobs = Vec::new();
        let mut fenced = false;
        let mut before: Vec<String> = Vec::new();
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
            let context = before[before.len().saturating_sub(options.context)..].join("\n");
            if options.context > 0 && has_words(body, &[]) {
                before.push(body.to_string());
            }
            // A language model understands each sentence better with those around it.
            let whole = 0..body.len();
            let units = if paragraphs { vec![whole] } else { split_sentences(body, self.from) };
            for r in units.into_iter().filter(|r| !r.is_empty()) {
                parts.push(Part::Copy(body[at..r.start].to_string()));
                at = r.end;
                let sentence = &body[r];
                self.plan(sentence, &spans(sentence, options), &context, &mut parts, &mut jobs);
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
    fn plan(&self, sentence: &str, spans: &[Span], context: &str, parts: &mut Vec<Part>, jobs: &mut Vec<Job>) {
        if !has_words(sentence, spans) {
            parts.push(Part::Copy(replaced(sentence, spans)));
            return;
        }
        // Tags around the sentence are not part of it.
        let tag = |s: &Span| !s.term && sentence[s.range.clone()].starts_with('<');
        let (mut start, mut end, mut inner) = (0, sentence.len(), spans);
        while let [first, rest @ ..] = inner
            && tag(first)
            && sentence[start..first.range.start].trim().is_empty()
        {
            (start, inner) = (first.range.end, rest);
        }
        while let [rest @ .., last] = inner
            && tag(last)
            && sentence[last.range.end..end].trim().is_empty()
        {
            (end, inner) = (last.range.start, rest);
        }
        start += sentence[start..end].len() - sentence[start..end].trim_start().len();
        end = start + sentence[start..end].trim_end().len();
        let inside = |r: Range<usize>| -> Vec<Span> {
            let inner = inner.iter().filter(|s| r.start <= s.range.start && s.range.end <= r.end);
            inner.map(|s| Span { range: s.range.start - r.start..s.range.end - r.start, ..s.clone() }).collect()
        };
        let job =
            Job { source: sentence[start..end].to_string(), spans: inside(start..end), context: context.to_string() };
        parts.push(Part::Copy(sentence[..start].to_string()));
        if self.fits(&mask(&job, Marks::Letters).0) {
            parts.push(Part::Job(jobs.len()));
            jobs.push(job);
        } else {
            // What does not fit is translated in halves.
            let fixed: Vec<Range<usize>> = job.spans.iter().map(|s| s.range.clone()).collect();
            let cut = start + halve(&job.source, &fixed);
            let next = cut + sentence[cut..end].len() - sentence[cut..end].trim_start().len();
            self.plan(&sentence[start..cut], &inside(start..cut), context, parts, jobs);
            parts.push(Part::Copy(sentence[cut..next].to_string()));
            self.plan(&sentence[next..end], &inside(next..end), context, parts, jobs);
        }
        parts.push(Part::Copy(sentence[end..].to_string()));
    }

    fn run(&self, jobs: &[Job], warnings: &mut Vec<Warning>) -> Result<Vec<String>, Error> {
        let mut out = vec![None; jobs.len()];
        let styles = match self.engine {
            Engine::Pair { .. } => &[Marks::Letters, Marks::Brackets][..],
            Engine::Llm(_) => &[Marks::None, Marks::Letters, Marks::Brackets],
        };
        for &style in styles {
            let left: Vec<usize> = (0..jobs.len()).filter(|&i| out[i].is_none()).collect();
            let masked: Vec<(String, Vec<String>)> = left.iter().map(|&i| mask(&jobs[i], style)).collect();
            let hypotheses = |told: bool| -> Result<Vec<Vec<Hypothesis>>, Error> {
                let tokens = left.iter().zip(&masked).map(|(&i, (text, _))| {
                    let terms = jobs[i].spans.iter().filter(|s| s.term && matches!(style, Marks::None));
                    let mut terms: Vec<_> =
                        terms.map(|s| (jobs[i].source[s.range.clone()].to_string(), s.out.clone())).collect();
                    terms.sort();
                    terms.dedup();
                    let context = if told { jobs[i].context.clone() } else { String::new() };
                    self.encode_with(text, &Hints { terms, context })
                });
                self.hypotheses(&tokens.collect::<Result<Vec<_>, _>>()?)
            };
            let mut all = hypotheses(false)?;
            if matches!(style, Marks::None) && left.iter().any(|&i| !jobs[i].context.is_empty()) {
                // Models translate the context too now and then, or instead of the text: what they
                // do with it only counts if it is the same sentence as without it.
                for (plain, told) in all.iter_mut().zip(hypotheses(true)?) {
                    if same_sentence(&self.decode(&plain[0].tokens), &self.decode(&told[0].tokens)) {
                        *plain = told;
                    }
                }
            }
            for ((&i, (text, marks)), hypotheses) in left.iter().zip(&masked).zip(all) {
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
            // A paragraph is a line.
            let text = if text.contains('\n') { text.split_whitespace().collect::<Vec<_>>().join(" ") } else { text };
            let kept = match marks {
                [] => job.spans.iter().all(|s| s.kept(job, &text)),
                _ => marks.iter().all(|m| appears_once(&text, m)),
            };
            if !kept {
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
        let (text, mut check) = best?;
        numbers::rewrite(&mut check, masked, self.from, &text, self.to);
        if let Some(fixed) = numbers::repair(&text, &check, self.from, self.to) {
            return Some(started(unmask(&fixed, marks, job), job));
        }
        let text = started(unmask(&text, marks, job), job);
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
        let end = Span { range: job.source.len()..job.source.len(), out: String::new(), term: false };
        for span in job.spans.iter().chain([&end]) {
            let r = &span.range;
            let between = &job.source[at..r.start];
            let words = between.trim_matches(|c: char| !c.is_alphanumeric());
            if has_words(words, &[]) {
                let start = between.find(words).unwrap();
                let inner = Job { source: words.to_string(), spans: Vec::new(), context: job.context.clone() };
                out.push_str(&between[..start]);
                out.push_str(&self.run(&[inner], warnings)?[0]);
                out.push_str(&between[start + words.len()..]);
            } else {
                out.push_str(between);
            }
            out.push_str(&span.out);
            at = r.end;
        }
        Ok(out)
    }
}

impl Span {
    /// Whether a translation made without marks has it: as many times as the source for what is
    /// kept, and at least once for a term, which may be a pronoun the second time.
    fn kept(&self, job: &Job, translation: &str) -> bool {
        if self.term {
            return mentions(translation, &self.out);
        }
        let same = job.spans.iter().filter(|s| !s.term && s.out == self.out).count();
        translation.matches(self.out.as_str()).count() >= same
    }
}

/// Whether two translations are of the same text: about as long, and with words in common. The
/// limits are from 400 lines of FLORES-200 (docs/RESULTADOS.md).
fn same_sentence(a: &str, b: &str) -> bool {
    // Where words have no spaces between them, each letter is one.
    let alone =
        |c: char| matches!(c, '\u{e00}'..='\u{eff}' | '\u{1000}'..='\u{109f}' | '\u{1780}'..='\u{17ff}' | '\u{2e80}'..);
    let words = |s: &str| -> Vec<String> {
        let mut out = vec![String::new()];
        for c in s.chars() {
            if alone(c) || !c.is_alphanumeric() {
                out.push(String::new());
            }
            if c.is_alphanumeric() {
                out.last_mut().expect("never empty").extend(c.to_lowercase());
            }
        }
        out.retain(|w| !w.is_empty());
        out
    };
    let (length_a, length_b) = (a.chars().count(), b.chars().count());
    let alike = |x: usize, y: usize| 4 * x <= 5 * y + 40;
    let (words_a, mut words_b) = (words(a), words(b));
    let total = words_a.len() + words_b.len();
    let mut common = 0;
    for w in &words_a {
        if let Some(i) = words_b.iter().position(|x| x == w) {
            words_b.swap_remove(i);
            common += 1;
        }
    }
    alike(length_a, length_b) && alike(length_b, length_a) && 20 * common >= 3 * total
}

/// The fixed parts of a text, in order and disjoint. What is kept goes before the glossary.
fn spans(text: &str, options: &Options) -> Vec<Span> {
    let kept = options.protector.find(text).into_iter();
    let mut out: Vec<Span> =
        kept.map(|range| Span { out: text[range.clone()].to_string(), range, term: false }).collect();
    for (range, translation) in options.glossary.find(text) {
        if out.iter().all(|s| s.range.end <= range.start || range.end <= s.range.start) {
            out.push(Span { range, out: translation, term: true });
        }
    }
    out.sort_by_key(|s| s.range.start);
    out
}

/// The text with its fixed parts as they come out.
fn replaced(text: &str, spans: &[Span]) -> String {
    let mut out = String::new();
    let mut at = 0;
    for s in spans {
        out.push_str(&text[at..s.range.start]);
        out.push_str(&s.out);
        at = s.range.end;
    }
    out + &text[at..]
}

fn has_words(text: &str, fixed: &[Span]) -> bool {
    text.char_indices().any(|(i, c)| c.is_alphabetic() && !fixed.iter().any(|s| s.range.contains(&i)))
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
    /// The text as it is, for models that copy what they should and are told the glossary.
    None,
}

/// The sentence with marks that it did not have, and the marks.
fn mask(job: &Job, style: Marks) -> (String, Vec<String>) {
    if matches!(style, Marks::None) {
        return (job.source.clone(), Vec::new());
    }
    let candidate = |i: usize| match style {
        Marks::Letters => {
            const NAMES: [&str; 5] = ["XYZ", "XKW", "QZX", "ZKX", "KQZ"];
            // Beyond, the digits of `i` in letters.
            let spelled = || i.to_string().bytes().map(|d| char::from(b"XZKQWJVBDG"[(d - b'0') as usize])).collect();
            NAMES.get(i).map_or_else(spelled, |s| s.to_string())
        }
        _ => format!("[{i}]"),
    };
    let mut marks: Vec<String> = Vec::new();
    let mut fresh = (0..).map(candidate).filter(|m| m.len() >= 3 && !job.source.contains(m.as_str()));
    let mut text = String::new();
    let mut at = 0;
    for r in job.spans.iter().map(|s| &s.range) {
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
        out.push_str(&job.spans[k].out);
        at = i + marks[k].len();
    }
    out + &text[at..]
}

/// The translation with a capital letter if a term of the glossary in lower case came to start it
/// and the source starts with one.
fn started(text: String, job: &Job) -> String {
    let first = |s: &str| s.chars().find(|c| c.is_alphabetic());
    let term = job.spans.iter().any(|s| s.term && text.starts_with(&s.out) && s.out.to_lowercase() == s.out);
    match term && first(&job.source).is_some_and(char::is_uppercase) {
        true => capitalized(&text),
        false => text,
    }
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
        Job { spans: spans(source, &Options::default()), source: source.to_string(), context: String::new() }
    }

    #[test]
    fn paragraphs() {
        let text = "Una frase\ncortada en\ntres.\n\nOtra\r\n  más.\n- lista\n- dos\n\n\nFin\n";
        assert_eq!(join_lines(text), "Una frase cortada en tres.\n\nOtra más.\n- lista\n- dos\n\n\nFin\n");
    }

    #[test]
    fn terms_start_sentences() {
        let pair = |a: &str, b: &str| (a.to_string(), b.to_string());
        let options = Options {
            glossary: Glossary::new([pair("banco", "pantry"), pair("teléfono", "iPhone")]),
            ..Options::default()
        };
        let job = |s: &str| Job { spans: spans(s, &options), source: s.to_string(), context: String::new() };
        let start = |text: &str, source: &str| started(text.to_string(), &job(source));
        assert_eq!(start("pantry opens.", "El banco abre."), "Pantry opens.");
        assert_eq!(start("pantry opens", "el banco abre"), "pantry opens");
        assert_eq!(start("iPhone rings.", "El teléfono suena."), "iPhone rings.");
        assert_eq!(start("the pantry", "El banco"), "the pantry");
    }

    #[test]
    fn same_sentences() {
        let plain = "Then he called his family.";
        assert!(same_sentence(plain, "After that, she called her family."));
        assert!(same_sentence("The bank was wet.", "The bench was wet."));
        assert!(same_sentence("他累了。", "她累了。"));
        // The context instead of the text, and both.
        assert!(!same_sentence(
            "She was exhausted and went to sleep.",
            "My sister María returned yesterday from a trip."
        ));
        assert!(!same_sentence(plain, "Dr. Ruiz operated for six hours. After that, she called her family."));
        assert!(!same_sentence(plain, ""));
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
