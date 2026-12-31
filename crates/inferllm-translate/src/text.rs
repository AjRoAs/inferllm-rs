//! Lines, list marks and sentences.

use crate::Language;
use std::ops::Range;

/// A line in parts: what goes before the text (indentation, list and heading marks), the text, and
/// the spaces and line break after it.
pub(crate) fn split_line(line: &str) -> (&str, &str, &str) {
    let body = line.trim_end();
    let tail = &line[body.len()..];
    let mut start = 0;
    loop {
        let rest = &body[start..];
        let spaces = rest.len() - rest.trim_start().len();
        let rest = &rest[spaces..];
        let mark = mark(rest);
        // A mark needs something after it.
        if mark == 0 || rest[mark..].trim_start().is_empty() {
            start += spaces;
            break;
        }
        start += spaces + mark;
    }
    (&body[..start], &body[start..], tail)
}

/// Length of the list, quote or heading mark that `text` starts with, 0 if none.
fn mark(text: &str) -> usize {
    let first = text.chars().next().unwrap_or(' ');
    let run = match first {
        '>' => return 1,
        '#' => text.len() - text.trim_start_matches('#').len(),
        '-' | '*' | '+' | '•' | '·' | '–' | '—' | '◦' | '▪' => first.len_utf8(),
        '0'..='9' => {
            let digits = text.bytes().take_while(u8::is_ascii_digit).count();
            match text.as_bytes().get(digits) {
                Some(b'.' | b')') if digits <= 3 => digits + 1,
                _ => return 0,
            }
        }
        _ => return 0,
    };
    if text[run..].starts_with([' ', '\t']) { run } else { 0 }
}

/// Never the end of a sentence, in lower case and without the last period.
const SPANISH: &[&str] = &[
    "sr", "sra", "sres", "sras", "srta", "dr", "dra", "dres", "prof", "profa", "ing", "lic", "arq", "gral", "cnel",
    "tte", "cap", "sgto", "pág", "págs", "núm", "núms", "nro", "art", "arts", "fig", "figs", "vol", "vols", "ej", "av",
    "avda", "cía", "aprox", "tel", "ee", "ff", "vs", "mons", "ud", "uds", "vd", "vds", "sta", "sto", "dpto", "depto",
    "ed", "cf", "máx", "mín", "ref",
];
const ENGLISH: &[&str] = &[
    "mr", "mrs", "ms", "dr", "prof", "st", "gen", "col", "lt", "sgt", "capt", "rev", "hon", "sen", "rep", "gov", "fig",
    "figs", "vol", "vols", "pp", "eq", "eqs", "vs", "approx", "dept", "e.g", "i.e", "cf", "ca", "ed", "eds", "messrs",
    "mt", "ft",
];
/// Only before a number.
const BEFORE_NUMBER: &[&str] = &["no", "nos", "n.º", "nº", "p", "pp", "art", "sec", "ch"];

fn closes(c: char) -> bool {
    matches!(c, '"' | '\'' | '”' | '’' | '»' | '›' | ')' | ']' | '*' | '_')
}

/// The sentences of a line, as byte ranges without the spaces between them.
///
/// A sentence ends in `.`, `!`, `?` or `…`, with the quotes that close after it, before a space and
/// something that is not in lower case. Initials and usual abbreviations do not end one.
pub fn split_sentences(line: &str, language: Language) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let mut start = line.len() - line.trim_start().len();
    let chars: Vec<(usize, char)> = line.char_indices().collect();
    let mut i = 0;
    while i < chars.len() {
        if !matches!(chars[i].1, '.' | '!' | '?' | '…') {
            i += 1;
            continue;
        }
        let first = i;
        while i < chars.len() && matches!(chars[i].1, '.' | '!' | '?' | '…') {
            i += 1;
        }
        let single_period = i - first == 1 && chars[first].1 == '.';
        while i < chars.len() && closes(chars[i].1) {
            i += 1;
        }
        let end = chars.get(i).map_or(line.len(), |c| c.0);
        let rest = &line[end..];
        let next = rest.trim_start();
        if next.is_empty() || next.len() == rest.len() {
            continue;
        }
        let after = next.trim_start_matches(|c: char| !c.is_alphanumeric()).chars().next().unwrap_or(' ');
        if after.is_lowercase() || (single_period && abbreviated(&line[start..chars[first].0], after, language)) {
            continue;
        }
        out.push(start..end);
        start = line.len() - next.len();
    }
    let end = line.trim_end().len();
    if start < end {
        out.push(start..end);
    }
    out
}

/// Whether the period after `before` belongs to its last word.
fn abbreviated(before: &str, after: char, language: Language) -> bool {
    let word = before.rsplit(char::is_whitespace).next().unwrap_or("");
    let word = word.trim_start_matches(|c: char| !c.is_alphanumeric());
    let lower = word.to_lowercase();
    if after.is_numeric() && BEFORE_NUMBER.contains(&lower.as_str()) {
        return true;
    }
    // Initials: `J. Pérez`, `U.S. Army`.
    if !word.is_empty() && word.split('.').all(|p| p.chars().count() == 1 && p.chars().all(char::is_uppercase)) {
        return true;
    }
    let list = match language {
        Language::Spanish => [SPANISH, &[]],
        Language::English => [ENGLISH, &[]],
        Language::Other => [SPANISH, ENGLISH],
    };
    list.concat().contains(&lower.as_str())
}

/// Where to cut a text in two near its middle: after `;` or `:`, after a comma, or at a space.
/// Without any, between two characters. Never inside a protected part, nor at an end. For sentences
/// longer than the model takes.
pub(crate) fn halve(text: &str, protected: &[Range<usize>]) -> usize {
    let middle = text.len() / 2;
    let free = |i: &usize| *i > 0 && !protected.iter().any(|r| r.start < *i && *i < r.end);
    let near = |ok: &dyn Fn(char) -> bool| {
        let cuts = text.char_indices().filter(|&(_, c)| c.is_whitespace()).map(|(i, _)| i).filter(free);
        cuts.filter(|&i| text[..i].chars().next_back().is_some_and(ok)).min_by_key(|i| i.abs_diff(middle))
    };
    let quarter = text.len() / 4;
    near(&|c| matches!(c, ';' | ':' | '.' | '?' | '!'))
        .filter(|i| i.abs_diff(middle) < quarter)
        .or_else(|| near(&|c| c == ',').filter(|i| i.abs_diff(middle) < quarter))
        .or_else(|| near(&|_| true))
        .or_else(|| text.char_indices().map(|(i, _)| i).filter(free).min_by_key(|i| i.abs_diff(middle)))
        .expect("a text of one character does not need cutting")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(line: &str, language: Language) -> Vec<&str> {
        split_sentences(line, language).into_iter().map(|r| &line[r]).collect()
    }

    #[test]
    fn sentences() {
        use Language::*;
        for (language, want) in [
            (Spanish, &["Hola.", "¿Qué tal?", "¡Bien!", "Adiós"][..]),
            (Spanish, &["El Sr. Pérez vive en EE. UU. desde 1998.", "Tiene 3.5 millones."]),
            (Spanish, &["Vio al Dr. J. R. Gómez en la pág. 12.", "Nada más."]),
            (Spanish, &["«Ya no lo son.»", "Eso dijo… y se fue.", "Fin…", "Otra vez."]),
            (Spanish, &["Cuesta $ 1.234,50.", "20 personas fueron."]),
            (Spanish, &["Llegó a las 5 p. m.", "El tren salió."]),
            (English, &["He met Mr. Smith of the U.S. Army.", "\"Really?\"", "Yes."]),
            (English, &["See No. 5, e.g. Fig. 3.", "No.", "Why not?!", "(Because.)", "OK"]),
            (English, &["Version 2.5.1 is at example.com. it works"]),
        ] {
            assert_eq!(split(&want.join("  "), language), want);
        }
        assert!(split("   ", Spanish).is_empty() && split("", Spanish).is_empty());
        assert_eq!(split("  ... ", Spanish), ["..."]);
    }

    #[test]
    fn lines() {
        for (line, want) in [
            ("  - Hola. \r\n", ("  - ", "Hola.", " \r\n")),
            ("## 1. Título\n", ("## 1. ", "Título", "\n")),
            ("> > cita", ("> > ", "cita", "")),
            ("—Hola —dijo.", ("", "—Hola —dijo.", "")),
            ("1998. Fue así", ("", "1998. Fue así", "")),
            ("-5 grados", ("", "-5 grados", "")),
            ("3.5 millones", ("", "3.5 millones", "")),
            ("---\n", ("", "---", "\n")),
            (" - ", (" ", "-", " ")),
            ("#etiqueta", ("", "#etiqueta", "")),
            ("\n", ("", "", "\n")),
        ] {
            assert_eq!(split_line(line), want);
        }
    }

    #[test]
    fn halves() {
        let at = |t: &str| halve(t, &[]);
        assert_eq!(at("uno dos, tres cuatro"), "uno dos,".len());
        assert_eq!(at("uno dos tres cuatro"), "uno dos".len());
        assert_eq!(at("ññññ"), 4);
        assert_eq!(halve("uno <a b c d e> f", std::slice::from_ref(&(4..15))), 3);
        for t in ["ab", " b", "a ", "ñ日"] {
            let i = at(t);
            assert!(i > 0 && i < t.len() && t.is_char_boundary(i));
        }
    }
}
