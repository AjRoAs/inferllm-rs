//! Parts of a text that must come out as they went in: URLs, addresses, markup, code, variables
//! and the terms that the user names.

use regex_lite::Regex;
use std::ops::Range;
use std::sync::OnceLock;

/// Endings that make `name.ending` a domain or a file, and not two words without a space.
const ENDINGS: &str = "com|org|net|edu|gov|gob|mil|int|info|io|ai|app|dev|es|ar|mx|cl|co|pe|uy|ve|us|uk|eu|fr|de|it|pt|br|\
html?|php|js|ts|rs|py|sh|c|h|cpp|java|json|toml|ya?ml|xml|csv|txt|md|pdf|docx?|xlsx?|pptx?|png|jpe?g|gif|svg|mp[34]|wav|\
zip|gz|tar|exe|gguf|safetensors";

fn pattern() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        let parts = [
            r#"(?:[A-Za-z][A-Za-z0-9+.-]*://|www\.|mailto:)[^\s<>"«»“”]+"#,
            r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+",
            r"<!--.*?-->|</?[A-Za-z][^<>]*>",
            r"&(?:#[0-9]+|#x[0-9A-Fa-f]+|[A-Za-z][A-Za-z0-9]*);",
            r"`+[^`]+`+",
            r"\$?\{\{?[^{}]*\}?\}",
            r"%(?:[0-9]+\$)?[0-9.]*(?:l?[sdiufxX]|@)",
            r"[@#][A-Za-z0-9_\u{00C0}-\u{024F}]+",
            &format!(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*\.(?:{ENDINGS})\b(?:/[^\s<>]*)?"),
            // SentencePiece reads `29¾` as `293⁄4` and `10²` as `102`.
            r"(?:[0-9][0-9.,]*)?[\u{BC}-\u{BE}\u{2150}-\u{215E}]",
            r"(?:[0-9][0-9.,]*|[A-Za-z]{1,3})[\u{B2}\u{B3}\u{B9}\u{2070}-\u{2079}\u{207B}]+",
            r"[^\s™®©]+[™®©]",
        ];
        Regex::new(&parts.join("|")).unwrap()
    })
}

/// Finds the protected parts of a text.
#[derive(Debug, Clone, Default)]
pub struct Protector {
    /// Longest first.
    terms: Vec<String>,
}

impl Protector {
    /// `terms` are kept wherever they appear as whole words with the same letter case: names of
    /// brands or products.
    pub fn new(terms: impl IntoIterator<Item = String>) -> Protector {
        let mut terms: Vec<String> = terms.into_iter().filter(|t| !t.trim().is_empty()).collect();
        terms.sort_by_key(|t| std::cmp::Reverse(t.len()));
        Protector { terms }
    }

    /// The protected ranges of `text`, in order and disjoint.
    pub fn find(&self, text: &str) -> Vec<Range<usize>> {
        let mut out: Vec<Range<usize>> = Vec::new();
        for term in &self.terms {
            for (start, _) in text.match_indices(term.as_str()) {
                let range = start..start + term.len();
                if whole(text, &range) {
                    add(&mut out, range);
                }
            }
        }
        let mut at = 0;
        while let Some(m) = pattern().find_at(text, at) {
            let range = m.start()..m.start() + trimmed(m.as_str());
            at = if valid(text, &range) {
                add(&mut out, range.clone());
                range.end
            } else {
                m.start() + text[m.start()..].chars().next().unwrap().len_utf8()
            };
        }
        out.sort_by_key(|r| r.start);
        out
    }
}

fn add(out: &mut Vec<Range<usize>>, range: Range<usize>) {
    // A term inside a URL is part of it: the wider range wins.
    if out.iter().any(|r| r.start <= range.start && range.end <= r.end) {
        return;
    }
    out.retain(|r| !(range.start <= r.start && r.end <= range.end));
    if !range.is_empty() && out.iter().all(|r| range.end <= r.start || r.end <= range.start) {
        out.push(range);
    }
}

fn before(text: &str, i: usize) -> char {
    text[..i].chars().next_back().unwrap_or(' ')
}

/// Whether the range does not start or end in the middle of a word.
pub(crate) fn whole(text: &str, r: &Range<usize>) -> bool {
    let edge = |inside: char, outside: char| !(inside.is_alphanumeric() && outside.is_alphanumeric());
    let part = &text[r.clone()];
    edge(part.chars().next().unwrap(), before(text, r.start))
        && edge(part.chars().next_back().unwrap(), text[r.end..].chars().next().unwrap_or(' '))
}

/// Length of a match without the punctuation of the sentence that follows it.
fn trimmed(s: &str) -> usize {
    if s.starts_with(['<', '`', '&', '{', '$', '%']) || s.ends_with(['™', '®', '©']) {
        return s.len();
    }
    let mut s = s;
    while let Some(c) = s.chars().next_back() {
        let extra = match c {
            '.' | ',' | ';' | ':' | '!' | '?' | '\'' | '*' | '…' | '’' => true,
            ')' => s.matches(')').count() > s.matches('(').count(),
            ']' => s.matches(']').count() > s.matches('[').count(),
            _ => false,
        };
        if !extra {
            break;
        }
        s = &s[..s.len() - c.len_utf8()];
    }
    s.len()
}

fn valid(text: &str, r: &Range<usize>) -> bool {
    let part = &text[r.clone()];
    let (first, previous) = (part.chars().next().unwrap_or(' '), before(text, r.start));
    match first {
        '<' | '&' | '`' | '{' | '$' => true,
        // `20 %d`, but not `20%de`.
        '%' => !previous.is_alphanumeric() && text[r.end..].chars().next().is_none_or(|c| !c.is_alphanumeric()),
        // `#1` is a number, not a label.
        '@' | '#' => !previous.is_alphanumeric() && part[1..].contains(char::is_alphabetic),
        _ => part.ends_with(['™', '®', '©']) || whole(text, r),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found<'a>(text: &'a str, terms: &[&str]) -> Vec<&'a str> {
        let p = Protector::new(terms.iter().map(|t| t.to_string()));
        p.find(text).into_iter().map(|r| &text[r]).collect()
    }

    #[test]
    fn patterns() {
        for (text, want) in [
            (
                "Ver https://es.wikipedia.org/wiki/Mercurio_(planeta)?a=1&b=2#x, por favor.",
                &["https://es.wikipedia.org/wiki/Mercurio_(planeta)?a=1&b=2#x"][..],
            ),
            (
                "(www.example.com). Escriba a ana.lopez+x@correo.com.ar!",
                &["www.example.com", "ana.lopez+x@correo.com.ar"],
            ),
            (
                "Un <b class=\"x\">texto</b> &amp; &#169; <br/>",
                &["<b class=\"x\">", "</b>", "&amp;", "&#169;", "<br/>"],
            ),
            (
                "Use `cargo build` y {nombre}, {{ x }}, ${HOME}, %s y %1$d",
                &["`cargo build`", "{nombre}", "{{ x }}", "${HOME}", "%s", "%1$d"],
            ),
            ("El 20%de 3 < 5 y 7 > 2; el 100% sigue", &[]),
            ("@ana y #TraducciónLibre, el #1", &["@ana", "#TraducciónLibre"]),
            ("Abra config.json o example.com/a. Fin.Luego EE.UU. fue", &["config.json", "example.com/a"]),
            ("Con Kleenex® y Lego™.", &["Kleenex®", "Lego™"]),
            ("Mide 29¾ por 1.024½, ½ taza, 10² km², 5·10⁻³ m³.", &["29¾", "1.024½", "½", "10²", "km²", "10⁻³", "m³"]),
        ] {
            assert_eq!(found(text, &[]), want, "{text}");
        }
    }

    #[test]
    fn terms() {
        assert_eq!(
            found("La Manzana Azul y Manzana, no Manzanares", &["Manzana", "Manzana Azul"]),
            ["Manzana Azul", "Manzana"]
        );
        assert_eq!(found("Vea https://acme.com/Acme de Acme.", &["Acme"]), ["https://acme.com/Acme", "Acme"]);
        assert_eq!(found("C++ y C", &["C++"]), ["C++"]);
    }
}
