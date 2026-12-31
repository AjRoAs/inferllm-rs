//! What SentencePiece does to a text before splitting it.

use crate::{Error, SPACE};

/// Replacements of characters, compiled by the trainer: a double-array trie (Darts) from the
/// original bytes to an offset into a pool of zero-terminated strings.
#[derive(Debug, Clone)]
pub struct Charsmap {
    units: Vec<u32>,
    pool: Vec<u8>,
}

impl Charsmap {
    /// `precompiled_charsmap` of a model file: the size of the trie in bytes, the trie, the pool.
    pub fn new(blob: &[u8]) -> Result<Charsmap, Error> {
        let bad = || Error("the character map is damaged".into());
        let (size, rest) = blob.split_at_checked(4).ok_or_else(bad)?;
        let size = u32::from_le_bytes(size.try_into().unwrap()) as usize;
        let (trie, pool) = rest.split_at_checked(size).ok_or_else(bad)?;
        // Lookups read a string up to its zero, so the pool must end in one.
        if !size.is_multiple_of(4) || std::str::from_utf8(pool).is_err() || pool.last() != Some(&0) {
            return Err(bad());
        }
        let units = trie.as_chunks().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        Ok(Charsmap { units, pool: pool.to_vec() })
    }

    /// The longest entry that `text` starts with: its length and its replacement.
    fn longest(&self, text: &[u8]) -> Option<(usize, &str)> {
        let offset = |unit: u32| ((unit >> 10) << ((unit & (1 << 9)) >> 6)) as usize;
        let mut found = None;
        let mut node = offset(*self.units.first()?);
        for (i, &b) in text.iter().enumerate() {
            node ^= b as usize;
            let Some(&unit) = self.units.get(node) else { break };
            if unit & 0x8000_00ff != u32::from(b) {
                break;
            }
            node ^= offset(unit);
            if unit & (1 << 8) != 0 {
                let Some(&leaf) = self.units.get(node) else { break };
                found = Some((i + 1, (leaf & 0x7fff_ffff) as usize));
            }
        }
        let (len, start) = found?;
        let tail = self.pool.get(start..)?;
        let end = tail.iter().position(|&b| b == 0)?;
        Some((len, std::str::from_utf8(&tail[..end]).ok()?))
    }
}

/// The defaults are those of the file format.
#[derive(Debug, Clone)]
pub struct Normalizer {
    pub charsmap: Option<Charsmap>,
    /// Puts a space before the first word, so that it splits as in the middle of a text.
    pub add_first_space: bool,
    /// Trims the text and joins runs of spaces.
    pub remove_extra_spaces: bool,
    /// Writes spaces as [`SPACE`].
    pub escape_spaces: bool,
    /// User-defined pieces, longest first: they pass unchanged.
    symbols: Vec<String>,
}

impl Default for Normalizer {
    fn default() -> Normalizer {
        Normalizer {
            charsmap: None,
            add_first_space: true,
            remove_extra_spaces: true,
            escape_spaces: true,
            symbols: Vec::new(),
        }
    }
}

impl Normalizer {
    pub(crate) fn set_symbols(&mut self, mut symbols: Vec<String>) {
        symbols.sort_by_key(|s| std::cmp::Reverse(s.len()));
        self.symbols = symbols;
    }

    /// Length of the user-defined piece at the start of `text`.
    pub(crate) fn symbol_at(&self, text: &str) -> Option<usize> {
        self.symbols.iter().find(|s| text.starts_with(s.as_str())).map(String::len)
    }

    pub(crate) fn strips_first_space(&self) -> bool {
        self.add_first_space || self.remove_extra_spaces
    }

    /// The next stretch of `text` and what replaces it.
    fn step<'a>(&'a self, text: &'a str) -> (usize, &'a str) {
        if let Some(len) = self.symbol_at(text) {
            return (len, &text[..len]);
        }
        if let Some(found) = self.charsmap.as_ref().and_then(|c| c.longest(text.as_bytes())) {
            // A damaged map could cut a character in two.
            if text.is_char_boundary(found.0) {
                return found;
            }
        }
        let len = text.chars().next().unwrap().len_utf8();
        (len, &text[..len])
    }

    pub fn normalize(&self, mut text: &str) -> String {
        let mut out = String::with_capacity(text.len() + text.len() / 4 + 3);
        if self.remove_extra_spaces {
            while !text.is_empty() {
                let (len, new) = self.step(text);
                if new != " " {
                    break;
                }
                text = &text[len..];
            }
        }
        if text.is_empty() {
            return out;
        }
        let space = if self.escape_spaces { SPACE } else { ' ' };
        if self.add_first_space {
            out.push(space);
        }
        let mut after_space = self.remove_extra_spaces;
        while !text.is_empty() {
            let (len, mut new) = self.step(text);
            text = &text[len..];
            // Also inside a replacement: some symbols become a space and an accent.
            while after_space && new.starts_with(' ') {
                new = &new[1..];
            }
            if new.is_empty() {
                continue;
            }
            for c in new.chars() {
                out.push(if c == ' ' { space } else { c });
            }
            after_space = self.remove_extra_spaces && new.ends_with(' ');
        }
        if self.remove_extra_spaces {
            out.truncate(out.trim_end_matches(space).len());
        }
        out
    }
}
