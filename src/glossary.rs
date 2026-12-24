//! Terms with a translation that the user decides.

use crate::protect::whole;
use std::ops::Range;

/// Terms and their translations.
#[derive(Debug, Clone, Default)]
pub struct Glossary {
    /// Longest first.
    terms: Vec<(String, String)>,
}

impl Glossary {
    pub fn new(terms: impl IntoIterator<Item = (String, String)>) -> Glossary {
        let trimmed = terms.into_iter().map(|(a, b)| (a.trim().to_string(), b.trim().to_string()));
        let mut terms: Vec<(String, String)> = trimmed.filter(|(a, b)| !a.is_empty() && !b.is_empty()).collect();
        terms.sort_by_key(|(a, _)| std::cmp::Reverse(a.len()));
        Glossary { terms }
    }

    /// Reads `term = translation`, one in each line. Empty lines and those that start with `#` do
    /// not count. The error is the number of a line without `=`.
    pub fn parse(text: &str) -> Result<Vec<(String, String)>, usize> {
        let lines = text.lines().map(str::trim).enumerate().filter(|(_, l)| !l.is_empty() && !l.starts_with('#'));
        lines.map(|(i, l)| Glossary::pair(l).ok_or(i + 1)).collect()
    }

    /// Reads `term = translation`.
    pub fn pair(text: &str) -> Option<(String, String)> {
        let (a, b) = text.split_once('=')?;
        let (a, b) = (a.trim(), b.trim());
        (!a.is_empty() && !b.is_empty()).then(|| (a.to_string(), b.to_string()))
    }

    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    /// Where the terms appear in `text` as whole words, in order and disjoint, and what goes in
    /// their place. The case of the first letter does not matter: a term that starts a sentence
    /// gives a translation that starts one.
    pub(crate) fn find(&self, text: &str) -> Vec<(Range<usize>, String)> {
        let mut out: Vec<(Range<usize>, String)> = Vec::new();
        for (term, translation) in &self.terms {
            let first = term.chars().next().expect("terms are not empty");
            let raised = capitalized(term);
            let variants = [(term.as_str(), translation.clone()), (raised.as_str(), capitalized(translation))];
            let count = if first.is_lowercase() { 2 } else { 1 };
            for (term, translation) in &variants[..count] {
                for (start, _) in text.match_indices(term) {
                    let range = start..start + term.len();
                    let free = out.iter().all(|(r, _)| range.end <= r.start || r.end <= range.start);
                    if free && whole(text, &range) {
                        out.push((range, translation.clone()));
                    }
                }
            }
        }
        out.sort_by_key(|(r, _)| r.start);
        out
    }
}

pub(crate) fn capitalized(text: &str) -> String {
    let mut chars = text.chars();
    chars.next().map_or(String::new(), |c| c.to_uppercase().chain(chars).collect())
}

/// Whether a translation has a term, whatever its case. It may be part of a longer word: a plural
/// is also the term.
pub(crate) fn mentions(translation: &str, term: &str) -> bool {
    translation.to_lowercase().contains(&term.to_lowercase())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terms() {
        let g = Glossary::new(
            [("red", "grid"), ("red neuronal", "neural network"), ("ACME", "Acme Inc.")]
                .map(|(a, b)| (a.to_string(), b.to_string())),
        );
        let text = "Red neuronal en la red de ACME, no en redes ni en Acme. éred";
        let found: Vec<(&str, String)> = g.find(text).into_iter().map(|(r, t)| (&text[r], t)).collect();
        let want = [("Red neuronal", "Neural network"), ("red", "grid"), ("ACME", "Acme Inc.")];
        assert_eq!(found, want.map(|(a, b)| (a, b.to_string())));
        assert!(mentions("The Grids", "grid") && !mentions("The net", "grid"));
    }

    #[test]
    fn files() {
        let pair = |a: &str, b: &str| (a.to_string(), b.to_string());
        assert_eq!(
            Glossary::parse("# equipo\n\nred = grid\r\n a b=c = d \n"),
            Ok(vec![pair("red", "grid"), pair("a b", "c = d")])
        );
        assert_eq!(Glossary::parse("red = grid\nnada\n"), Err(2));
        assert_eq!(Glossary::parse("= grid"), Err(1));
    }
}
