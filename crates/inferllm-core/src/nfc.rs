//! Unicode's NFC: accents written as characters of their own join their letters. Many a `tokenizer.json` asks for it, and some for
//! NFKC, which also writes wide letters, ligatures and the like as plain ones.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::LazyLock;

/// Written by scripts/gen_nfc.py.
const DATA: &str = include_str!("../assets/nfc.txt");

#[derive(Default)]
struct Tables {
    parts: HashMap<char, (char, Option<char>)>,
    plain: HashMap<char, Vec<char>>,
    joined: HashMap<(char, char), char>,
    classes: HashMap<char, u8>,
}

static TABLES: LazyLock<Tables> = LazyLock::new(|| {
    let mut t = Tables::default();
    let char = |hex: &str| u32::from_str_radix(hex, 16).ok().and_then(char::from_u32).expect("nfc.txt");
    for line in DATA.lines().filter(|l| !l.starts_with('#')) {
        let words: Vec<&str> = line.split(' ').collect();
        if let Some((first, last)) = words[0].split_once('-') {
            let class = words[1].parse().expect("nfc.txt");
            t.classes.extend((char(first)..=char(last)).map(|c| (c, class)));
            continue;
        }
        if words[1] == "~" {
            t.plain.insert(char(words[0]), words[2..].iter().map(|w| char(w)).collect());
            continue;
        }
        let (c, a) = (char(words[0]), char(words[1]));
        let b = words.get(2).filter(|w| **w != "!").map(|w| char(w));
        t.parts.insert(c, (a, b));
        if let (Some(b), false) = (b, words.contains(&"!")) {
            t.joined.insert((a, b), c);
        }
    }
    t
});

// Hangul syllables are computed: a first consonant, a vowel and maybe a last consonant.
const SYLLABLES: u32 = 0xac00;
const FIRST: u32 = 0x1100;
const VOWEL: u32 = 0x1161;
const LAST: u32 = 0x11a7;

fn decompose(c: char, out: &mut Vec<char>) {
    let code = c as u32;
    if let '\u{ac00}'..='\u{d7a3}' = c {
        let s = code - SYLLABLES;
        let last = (!s.is_multiple_of(28)).then_some(LAST + s % 28);
        out.extend([Some(FIRST + s / 588), Some(VOWEL + s % 588 / 28), last].into_iter().flatten().filter_map(char::from_u32));
    } else if let Some(&(a, b)) = TABLES.parts.get(&c) {
        decompose(a, out);
        out.extend(b);
    } else {
        out.push(c);
    }
}

fn compose(a: char, b: char) -> Option<char> {
    let (x, y) = (a as u32, b as u32);
    match (a, b) {
        ('\u{1100}'..='\u{1112}', '\u{1161}'..='\u{1175}') => {
            char::from_u32(SYLLABLES + ((x - FIRST) * 21 + y - VOWEL) * 28)
        }
        ('\u{ac00}'..='\u{d7a3}', '\u{11a8}'..='\u{11c2}') if (x - SYLLABLES).is_multiple_of(28) => {
            char::from_u32(x + y - LAST)
        }
        _ => TABLES.joined.get(&(a, b)).copied(),
    }
}

fn class(c: char) -> u8 {
    TABLES.classes.get(&c).copied().unwrap_or(0)
}

/// Letters and their marks apart, the marks in their order. With `plain`, as NFKC has them.
fn apart(text: &str, plain: bool) -> Vec<char> {
    let mut chars = Vec::with_capacity(text.len());
    for c in text.chars() {
        match TABLES.plain.get(&c).filter(|_| plain) {
            Some(all) => chars.extend(all),
            None => decompose(c, &mut chars),
        }
    }
    for marks in chars.chunk_by_mut(|&a, &b| class(a) > 0 && class(b) > 0) {
        marks.sort_by_key(|&c| class(c));
    }
    chars
}

/// Unicode's NFD: the contrary of [`nfc`].
pub fn nfd(text: &str) -> String {
    apart(text, false).into_iter().collect()
}

pub fn nfkc(text: &str) -> Cow<'_, str> {
    if text.is_ascii() {
        return Cow::Borrowed(text);
    }
    Cow::Owned(join(apart(text, true)))
}

pub fn nfc(text: &str) -> Cow<'_, str> {
    // Nothing below U+0300 changes, which is most of the text there is.
    if text.chars().all(|c| c < '\u{300}') {
        return Cow::Borrowed(text);
    }
    Cow::Owned(join(apart(text, false)))
}

fn join(chars: Vec<char>) -> String {
    let mut out: Vec<char> = Vec::with_capacity(chars.len());
    // The last character that marks can join, and the class of the last one written.
    let (mut start, mut last) = (None, 0);
    for c in chars {
        let this = class(c);
        if let Some(at) = start
            && (last == 0 || last < this)
            && let Some(joined) = compose(out[at], c)
        {
            out[at] = joined;
            continue;
        }
        if this == 0 {
            start = Some(out.len());
        }
        last = this;
        out.push(c);
    }
    out.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The answers are those of Python's `unicodedata`.
    #[test]
    fn as_unicodedata() {
        for (text, want) in [
            ("cafe\u{301} n\u{303}", "café ñ"),
            ("\u{301}a", "\u{301}a"),
            // Marks in another order, one that does not join, and one that another of its class keeps away.
            ("a\u{302}\u{323}", "\u{1ead}"),
            ("a\u{327}\u{301}", "\u{e1}\u{327}"),
            ("a\u{305}\u{301}", "a\u{305}\u{301}"),
            // Three characters in one, one that is another, and one that is not composed again.
            ("e\u{304}\u{301}", "\u{1e17}"),
            ("\u{212b}", "\u{c5}"),
            ("\u{958}", "\u{915}\u{93c}"),
            ("\u{1112}\u{1161}\u{11ab}\u{1100}\u{1173}\u{11af}", "한글"),
            ("\u{ac00}\u{11a8}\u{11a8}", "각\u{11a8}"),
            ("日本語 🦀", "日本語 🦀"),
        ] {
            assert_eq!(nfc(text), want, "{text:?}");
            assert_eq!(nfc(want), want);
            assert_eq!(nfc(&nfd(text)), want);
        }
        assert_eq!(nfd("\u{1e17}\u{323}각"), "e\u{323}\u{304}\u{301}\u{1100}\u{1161}\u{11a8}");
        assert_eq!(nfkc("ﬁ Ａ½ ﾊﾟ \u{1e9b}\u{323} ㈎ \u{fb2c}é"), "fi A1⁄2 パ \u{1e69} (가) \u{5e9}\u{5bc}\u{5c1}é");
    }
}
