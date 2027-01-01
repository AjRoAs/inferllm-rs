//! The WordPiece of BERT (`tokenizer.ggml.model = bert`): words and signs apart, and from each word the longest
//! token that starts it, again and again. As the `tokenizers` library and the original, where llama.cpp does not
//! agree with them: it also takes away the marks that have a width, as the vowels of Hindi, and has no limit for
//! the length of a word.

use super::spm::SPACE;
use std::collections::HashMap;
use unicode_properties::{GeneralCategory, GeneralCategoryGroup, UnicodeGeneralCategory};

/// A longer word is unknown.
pub const LONGEST: usize = 100;

pub struct WordPiece {
    pub lowercase: bool,
    pub strip_accents: bool,
    pub unknown: u32,
    /// No token has more bytes.
    pub longest: usize,
}

fn is_chinese(c: char) -> bool {
    matches!(
        c as u32,
        0x4e00..=0x9fff | 0x3400..=0x4dbf | 0x20000..=0x2a6df | 0x2a700..=0x2b73f | 0x2b740..=0x2b81f
        // Not U+2B820, where the block starts: `tokenizers` has it wrong, and the models were made with that.
        | 0x2b920..=0x2ceaf | 0xf900..=0xfaff | 0x2f800..=0x2fa1f
    )
}

impl WordPiece {
    fn words(&self, text: &str) -> Vec<String> {
        let mut clean = String::with_capacity(text.len());
        for c in text.chars() {
            match c {
                '\t' | '\n' | '\r' => clean.push(' '),
                '\u{fffd}' => {}
                // `tokenizers` leaves those that are not assigned, unlike the original.
                c if c.general_category_group() == GeneralCategoryGroup::Other
                    && c.general_category() != GeneralCategory::Unassigned => {}
                c if c.is_whitespace() => clean.push(' '),
                c if is_chinese(c) => clean.extend([' ', c, ' ']),
                c => clean.push(c),
            }
        }
        if self.strip_accents {
            clean = crate::nfc::nfd(&clean);
            clean.retain(|c| c.general_category() != GeneralCategory::NonspacingMark);
        }
        if self.lowercase {
            clean = clean.chars().flat_map(char::to_lowercase).collect();
        }
        let sign = |c: char| {
            c.is_ascii_punctuation() || c.general_category_group() == GeneralCategoryGroup::Punctuation
        };
        let words = clean.split_whitespace().flat_map(|w| w.split_inclusive(sign));
        let apart = words.flat_map(|w| {
            let last = w.char_indices().next_back().filter(|&(_, c)| sign(c)).map_or(w.len(), |(i, _)| i);
            <[&str; 2]>::from(w.split_at(last))
        });
        apart.filter(|w| !w.is_empty()).map(str::to_string).collect()
    }

    /// Appends the ids of `text`. In `ids`, as in GGUF, the tokens that start a word have [`SPACE`] before them,
    /// and the others no `##`.
    pub fn encode(&self, text: &str, ids: &HashMap<String, u32>, out: &mut Vec<u32>) {
        for word in self.words(text) {
            let before = out.len();
            let whole = format!("{SPACE}{word}");
            let mut start = 0;
            if word.chars().count() > LONGEST {
                out.push(self.unknown);
                continue;
            }
            while start < whole.len() {
                // That sign in the text is not the one that starts a word.
                let inside = start == 0 || !whole[start..].starts_with(SPACE);
                let ends = (start + 1..=whole.len().min(start + self.longest)).rev();
                let mut found = ends.filter(|&end| inside && whole.is_char_boundary(end));
                match found.find_map(|end| Some((end, *ids.get(&whole[start..end])?))) {
                    Some((end, id)) => {
                        out.push(id);
                        start = end;
                    }
                    None => {
                        out.truncate(before);
                        out.push(self.unknown);
                        break;
                    }
                }
            }
        }
    }
}
