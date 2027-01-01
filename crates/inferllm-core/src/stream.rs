//! Text that comes out token by token. A token can end in the middle of a character, and a text that
//! must stop at some words can show the start of one before it is known to be one.

/// Turns the bytes of tokens into text.
#[derive(Clone, Debug, Default)]
pub struct TextStream {
    stops: Vec<String>,
    /// The start of a character.
    bytes: Vec<u8>,
    /// Text that may be the start of one of `stops`.
    held: String,
    /// The one of `stops` that came.
    word: Option<String>,
    /// Whether nothing has come of a text that is not more of another.
    fresh: bool,
}

impl TextStream {
    /// The text ends before the first of `stops`; empty ones do not count.
    pub fn new(mut stops: Vec<String>) -> TextStream {
        stops.retain(|s| !s.is_empty());
        TextStream { stops, ..TextStream::default() }
    }

    /// Without the space that the first word brings, if this text goes after no other: see
    /// [`Model::answers`](crate::Model::answers).
    pub fn alone(mut self, alone: bool) -> TextStream {
        self.fresh = alone;
        self
    }

    /// Whether one of the stops has come. Nothing comes out after it.
    pub fn stopped(&self) -> bool {
        self.word.is_some()
    }

    /// The stop that has come.
    pub fn word(&self) -> Option<&str> {
        self.word.as_deref()
    }

    /// The text that is certain after these bytes. What is not valid UTF-8 becomes U+FFFD, as
    /// `String::from_utf8_lossy` writes it.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        let space = !bytes.is_empty() && std::mem::take(&mut self.fresh) && bytes[0] == b' ';
        self.bytes.extend_from_slice(&bytes[usize::from(space)..]);
        let mut whole = 0;
        while let Err(e) = std::str::from_utf8(&self.bytes[whole..]) {
            whole += e.valid_up_to();
            match e.error_len() {
                Some(n) => whole += n,
                None => break,
            }
        }
        if std::str::from_utf8(&self.bytes[whole..]).is_ok() {
            whole = self.bytes.len();
        }
        let text = String::from_utf8_lossy(&self.bytes[..whole]).into_owned();
        self.bytes.drain(..whole);
        self.pass(&text)
    }

    /// What was held when no more tokens come.
    pub fn finish(&mut self) -> String {
        let rest = String::from_utf8_lossy(&std::mem::take(&mut self.bytes)).into_owned();
        let text = self.pass(&rest);
        text + &std::mem::take(&mut self.held)
    }

    fn pass(&mut self, text: &str) -> String {
        if self.stopped() {
            return String::new();
        }
        self.held += text;
        let found = self.stops.iter().filter_map(|s| Some((self.held.find(s.as_str())?, s)));
        if let Some((at, word)) = found.min_by_key(|&(at, _)| at) {
            self.word = Some(word.clone());
            let mut out = std::mem::take(&mut self.held);
            out.truncate(at);
            return out;
        }
        let may_stop = |rest: &str| self.stops.iter().any(|s| s.starts_with(rest));
        let mut starts = self.held.char_indices().map(|(i, _)| i);
        let longest = self.stops.iter().map(String::len).max().unwrap_or(0);
        let len = self.held.len();
        let keep = starts.find(|&i| len - i < longest && may_stop(&self.held[i..])).unwrap_or(len);
        let held = self.held.split_off(keep);
        std::mem::replace(&mut self.held, held)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all(stops: &[&str], parts: &[&[u8]]) -> (Vec<String>, String, bool) {
        let mut s = TextStream::new(stops.iter().map(|s| s.to_string()).collect());
        let out = parts.iter().map(|p| s.push(p)).collect();
        let rest = s.finish();
        (out, rest, s.stopped())
    }

    #[test]
    fn characters_come_out_whole() {
        let (out, rest, _) = all(&[], &[b"a\xc3", b"\xb1", b"\xf0\x9f", b"\x98", b"\x80!"]);
        assert_eq!((out.concat().as_str(), rest.as_str()), ("añ😀!", ""));
        assert_eq!(out, ["a", "ñ", "", "", "😀!"]);
    }

    /// Cut anywhere, the text is the one that comes from all the bytes together.
    #[test]
    fn bytes_that_are_not_text() {
        let bytes = b"\xffa\xc3(\xe2\x82\xf0\x9f\x98\x80\xf0\x9f\xc3\xb1\xe2\x82";
        let want = String::from_utf8_lossy(bytes);
        for a in 0..=bytes.len() {
            for b in a..=bytes.len() {
                let (out, rest, _) = all(&[], &[&bytes[..a], &bytes[a..b], &bytes[b..]]);
                assert_eq!(out.concat() + &rest, want, "cut at {a} and {b}");
            }
        }
    }

    #[test]
    fn without_the_first_space() {
        let mut s = TextStream::default().alone(true);
        assert_eq!([&b""[..], b" ", b" a", b" b"].map(|b| s.push(b)).concat(), " a b");
    }

    #[test]
    fn stops_before_the_words() {
        let (out, rest, stopped) = all(&["END"], &[b"one E", b"N", b"D two"]);
        assert_eq!((out, rest.as_str(), stopped), (vec!["one ".into(), "".into(), "".into()], "", true));
        // What looked like a stop and was not comes out.
        let (out, rest, stopped) = all(&["END", "\n\n"], &[b"E", b"N", b"O\n", b"E"]);
        assert_eq!((out, rest.as_str(), stopped), (vec!["".into(), "".into(), "ENO".into(), "\n".into()], "E", false));
        // The start of a stop inside another start of it.
        assert_eq!(all(&["aab"], &[b"a", b"a", b"a", b"b"]).0.concat(), "a");
        assert_eq!(all(&["ñu"], &["xñ".as_bytes(), b"u"]).0, ["x", ""]);
        assert_eq!(all(&["b", "ab"], &[b"xab"]).0, ["x"]);
        let mut s = TextStream::new(vec!["b".into(), "ab".into()]);
        s.push(b"x");
        assert_eq!(s.word(), None);
        s.push(b"ab");
        assert_eq!(s.word(), Some("ab"));
        assert_eq!(all(&["", "z"], &[b"xy"]).0, ["xy"]);
    }
}
