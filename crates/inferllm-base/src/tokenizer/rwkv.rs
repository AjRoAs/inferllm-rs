//! The tokenizer of RWKV (`tokenizer.ggml.model = rwkv`): the longest token that the rest of the text starts with,
//! again and again. Tokens are bytes, which the file has written as Python writes them.

use std::collections::HashMap;

pub struct Rwkv {
    ids: HashMap<Vec<u8>, u32>,
    longest: usize,
}

/// `\xe4\n` as its bytes.
pub fn unescape(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len());
    let mut left = text.as_bytes();
    while let Some((&b, rest)) = left.split_first() {
        left = rest;
        if b != b'\\' {
            out.push(b);
            continue;
        }
        let (&b, rest) = left.split_first()?;
        left = rest;
        out.push(match b {
            b't' => b'\t',
            b'n' => b'\n',
            b'r' => b'\r',
            b'x' => {
                let (hex, rest) = left.split_at_checked(2)?;
                left = rest;
                u8::from_str_radix(str::from_utf8(hex).ok()?, 16).ok()?
            }
            other => other,
        });
    }
    Some(out)
}

impl Rwkv {
    /// Fails if there is a byte that no token starts to cover: a text with it would lose it.
    pub fn new(tokens: impl Iterator<Item = (Vec<u8>, u32)>) -> Result<Rwkv, String> {
        let ids: HashMap<Vec<u8>, u32> = tokens.filter(|t| !t.0.is_empty()).collect();
        if let Some(b) = (0..=255u8).find(|&b| !ids.contains_key(&[b][..])) {
            return Err(format!("no token for the byte {b}"));
        }
        let longest = ids.keys().map(Vec::len).max().unwrap_or(0);
        Ok(Rwkv { ids, longest })
    }

    pub fn encode(&self, text: &str, out: &mut Vec<u32>) {
        let mut left = text.as_bytes();
        while !left.is_empty() {
            let lengths = (1..=left.len().min(self.longest)).rev();
            let found = lengths.filter_map(|n| Some((n, *self.ids.get(&left[..n])?))).next();
            let (n, id) = found.expect("there is a token for each byte");
            out.push(id);
            left = &left[n..];
        }
    }
}
