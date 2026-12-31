//! Regular expressions, as rules of a grammar. The whole text has to match.
//!
//! What it takes is what Python, Rust and JavaScript read alike. `\d`, `\w` and `\s` are of ASCII. The rest is an
//! error, because reading it another way would give another text.

use super::{Alt, Builder, Elem, Grammar, LAST_CHAR, err};
use forja::Result;

/// Groups one inside another. Each can keep two rules open, and those of a text are limited: [`super::MAX_DEPTH`].
const MAX_GROUPS: usize = 50;
/// Elements of all the rules, because a few characters can ask for many repetitions.
const MAX_SIZE: usize = 100_000;

enum Node {
    /// One character of these ranges.
    Char(Vec<(u32, u32)>),
    Sequence(Vec<Node>),
    Any(Vec<Node>),
    Repeat(Box<Node>, usize, Option<usize>),
    /// `^` and `$`.
    Start,
    End,
}

struct Parser {
    src: Vec<char>,
    pos: usize,
    groups: usize,
}

pub(super) fn parse(src: &str) -> Result<Grammar> {
    let mut parser = Parser { src: src.chars().collect(), pos: 0, groups: 0 };
    let node = parser.any()?;
    if parser.pos < parser.src.len() {
        return parser.fail("')' without its '('");
    }
    let mut lower = Lower { builder: Builder::new(), size: 0 };
    let root = lower.builder.reserve("root");
    let body = lower.node(&node, true, true)?;
    lower.builder.set(root, vec![body]);
    lower.builder.finish().possible()
}

/// The characters that are not in `ranges`.
pub(super) fn others(mut ranges: Vec<(u32, u32)>) -> Vec<(u32, u32)> {
    ranges.sort_unstable();
    let (mut out, mut next) = (Vec::new(), 0);
    for (lo, hi) in ranges {
        if lo > next {
            out.push((next, lo - 1));
        }
        next = next.max(hi + 1);
    }
    if next <= LAST_CHAR {
        out.push((next, LAST_CHAR));
    }
    out
}

/// `\d`, `\w` and `\s`, and with a capital letter the others.
fn class(c: char) -> Option<Vec<(u32, u32)>> {
    let of = |ranges: &[(char, char)]| ranges.iter().map(|&(lo, hi)| (lo as u32, hi as u32)).collect();
    let all = match c.to_ascii_lowercase() {
        'd' => of(&[('0', '9')]),
        'w' => of(&[('0', '9'), ('A', 'Z'), ('_', '_'), ('a', 'z')]),
        's' => of(&[('\t', '\r'), (' ', ' ')]),
        _ => return None,
    };
    Some(if c.is_ascii_uppercase() { others(all) } else { all })
}

impl Parser {
    fn fail<T>(&self, why: &str) -> Result<T> {
        Err(err(format!("regex: {why}, at character {}", self.pos + 1)))
    }

    fn peek(&self) -> Option<char> {
        self.src.get(self.pos).copied()
    }

    fn eat(&mut self, text: &str) -> bool {
        let there = text.chars().enumerate().all(|(i, c)| self.src.get(self.pos + i) == Some(&c));
        self.pos += if there { text.chars().count() } else { 0 };
        there
    }

    fn any(&mut self) -> Result<Node> {
        let mut all = vec![self.sequence()?];
        while self.eat("|") {
            all.push(self.sequence()?);
        }
        Ok(if all.len() == 1 { all.remove(0) } else { Node::Any(all) })
    }

    fn sequence(&mut self) -> Result<Node> {
        let mut all = Vec::new();
        while let Some(c) = self.peek().filter(|c| !matches!(c, '|' | ')')) {
            let node = match c {
                '(' => self.group()?,
                '[' => self.set()?,
                '\\' => {
                    let ranges = self.escape()?;
                    Node::Char(ranges)
                }
                '*' | '+' | '?' | '{' => return self.fail(&format!("nothing to repeat before {c:?} (as a character it is \\{c})")),
                _ => {
                    self.pos += 1;
                    match c {
                        '^' => Node::Start,
                        '$' => Node::End,
                        '.' => Node::Char(others(vec![('\n' as u32, '\n' as u32)])),
                        _ => Node::Char(vec![(c as u32, c as u32)]),
                    }
                }
            };
            all.push(self.repeated(node)?);
        }
        Ok(Node::Sequence(all))
    }

    fn repeated(&mut self, node: Node) -> Result<Node> {
        let (min, max) = match self.peek() {
            Some('*') => (0, None),
            Some('+') => (1, None),
            Some('?') => (0, Some(1)),
            Some('{') => {
                self.pos += 1;
                let min = self.number()?;
                let max = if self.eat(",") { self.number()? } else { min };
                if self.peek() != Some('}') || (min, max) == (None, None) {
                    return self.fail("a repetition is {2}, {2,}, {,5} or {2,5} (as a character it is \\{)");
                }
                if max.is_some_and(|max| max < min.unwrap_or(0)) {
                    return self.fail("the most of a repetition is under the least");
                }
                (min.unwrap_or(0), max)
            }
            _ => return Ok(node),
        };
        self.pos += 1;
        // To take as few as possible matches the same whole texts.
        self.eat("?");
        if let Some('*' | '+' | '?' | '{') = self.peek() {
            return self.fail("a repetition of a repetition needs a group");
        }
        Ok(Node::Repeat(node.into(), min, max))
    }

    fn number(&mut self) -> Result<Option<usize>> {
        let start = self.pos;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.pos += 1;
        }
        if start == self.pos {
            return Ok(None);
        }
        let digits: String = self.src[start..self.pos].iter().collect();
        match digits.parse() {
            Ok(n) if n <= MAX_SIZE => Ok(Some(n)),
            _ => self.fail("too many repetitions"),
        }
    }

    fn group(&mut self) -> Result<Node> {
        self.pos += 1;
        if self.eat("?") && !self.eat(":") {
            // The name of a group changes nothing.
            self.eat("P");
            let named = self.eat("<") && self.peek().is_some_and(|c| c.is_alphabetic() || c == '_');
            while named && self.peek().is_some_and(|c| c.is_alphanumeric() || c == '_') {
                self.pos += 1;
            }
            if !named || !self.eat(">") {
                return self.fail("only (...), (?:...) and (?<name>...) are supported, without lookaround or flags");
            }
        }
        self.groups += 1;
        if self.groups > MAX_GROUPS {
            return self.fail("too many groups one inside another");
        }
        let inside = self.any()?;
        self.groups -= 1;
        if !self.eat(")") {
            return self.fail("'(' without its ')'");
        }
        Ok(inside)
    }

    /// The characters of a `\` and what follows.
    fn escape(&mut self) -> Result<Vec<(u32, u32)>> {
        self.pos += 1;
        let Some(c) = self.peek() else { return self.fail("nothing after \\") };
        if let Some(ranges) = class(c) {
            self.pos += 1;
            return Ok(ranges);
        }
        let one = match c {
            'n' => '\n',
            'r' => '\r',
            't' => '\t',
            'f' => '\u{c}',
            'v' => '\u{b}',
            'x' | 'u' => {
                self.pos += 1;
                let long = self.eat("{");
                let start = self.pos;
                while self.peek().is_some_and(|c| c.is_ascii_hexdigit()) && (long || self.pos - start < if c == 'x' { 2 } else { 4 }) {
                    self.pos += 1;
                }
                let digits: String = self.src[start..self.pos].iter().collect();
                let complete = if long { self.eat("}") } else { digits.len() == if c == 'x' { 2 } else { 4 } };
                return match u32::from_str_radix(&digits, 16).ok().filter(|_| complete).and_then(char::from_u32) {
                    Some(c) => Ok(vec![(c as u32, c as u32)]),
                    None => self.fail("a character by its number is \\x41, \\u0041 or \\u{41}"),
                };
            }
            c if c.is_ascii_alphanumeric() => return self.fail(&format!("\\{c} is not supported")),
            c => c,
        };
        self.pos += 1;
        Ok(vec![(one as u32, one as u32)])
    }

    fn set(&mut self) -> Result<Node> {
        self.pos += 1;
        let not = self.eat("^");
        let mut all = Vec::new();
        loop {
            // Rust reads these as sets inside a set and operations with them, and JavaScript as characters.
            if ["[", "&&", "||", "~~", "--"].iter().any(|op| self.src[self.pos..].starts_with(&op.chars().collect::<Vec<_>>())) {
                return self.fail("write \\ before the signs of a set");
            }
            let mut ranges = match self.peek() {
                None => return self.fail("'[' without its ']'"),
                Some(']') if all.is_empty() => return self.fail("an empty set (as a character it is \\])"),
                Some(']') => break,
                Some(_) => self.member()?,
            };
            if self.peek() == Some('-') && !matches!(self.src.get(self.pos + 1), None | Some(']')) {
                self.pos += 1;
                if self.peek() == Some('[') || self.peek() == Some('-') {
                    return self.fail("write \\ before the signs of a set");
                }
                let last = self.member()?;
                let (&[(lo, from)], &[(to, hi)]) = (&ranges[..], &last[..]) else {
                    return self.fail("a range goes from a character to another");
                };
                if lo != from || to != hi || hi < lo {
                    return self.fail("a range goes from a character to a later one");
                }
                ranges = vec![(lo, hi)];
            }
            all.extend(ranges);
        }
        self.pos += 1;
        Ok(Node::Char(if not { others(all) } else { all }))
    }

    fn member(&mut self) -> Result<Vec<(u32, u32)>> {
        match self.peek() {
            Some('\\') => self.escape(),
            Some(c) => {
                self.pos += 1;
                Ok(vec![(c as u32, c as u32)])
            }
            None => self.fail("'[' without its ']'"),
        }
    }
}

struct Lower {
    builder: Builder,
    size: usize,
}

impl Lower {
    fn rule(&mut self, alts: Vec<Alt>) -> Result<usize> {
        self.grow(alts.iter().map(|alt| alt.len() + 1).sum())?;
        let id = self.builder.fresh("regex");
        self.builder.set(id, alts);
        Ok(id)
    }

    fn grow(&mut self, by: usize) -> Result<()> {
        self.size += by;
        if self.size > MAX_SIZE { Err(err("regex: too large")) } else { Ok(()) }
    }

    /// What a node reads. `first` and `last` say whether nothing can be read before or after it.
    fn node(&mut self, node: &Node, first: bool, last: bool) -> Result<Alt> {
        let anchor = |node: &Node| matches!(node, Node::Start | Node::End);
        Ok(match node {
            Node::Start if first => Vec::new(),
            Node::End if last => Vec::new(),
            Node::Start => return Err(err("regex: ^ can only be at the start (as a character it is \\^)")),
            Node::End => return Err(err("regex: $ can only be at the end (as a character it is \\$)")),
            Node::Char(ranges) => {
                let alt = self.builder.chars(ranges);
                self.grow(alt.len())?;
                alt
            }
            Node::Sequence(all) => {
                let mut out = Vec::new();
                for (i, node) in all.iter().enumerate() {
                    let (first, last) = (first && all[..i].iter().all(anchor), last && all[i + 1..].iter().all(anchor));
                    out.extend(self.node(node, first, last)?);
                }
                out
            }
            Node::Any(all) => {
                let alts = all.iter().map(|node| self.node(node, first, last)).collect::<Result<_>>()?;
                vec![Elem::Rule(self.rule(alts)?)]
            }
            Node::Repeat(node, min, max) => {
                let mut one = self.node(node, false, false)?;
                if one.len() > 1 {
                    one = vec![Elem::Rule(self.rule(vec![one])?)];
                }
                let Some(one) = one.pop() else { return Ok(one) };
                self.grow(*min)?;
                let mut out = vec![one.clone(); *min];
                match max {
                    None => {
                        let more = self.rule(vec![Vec::new()])?;
                        self.builder.set(more, vec![vec![one, Elem::Rule(more)], Vec::new()]);
                        out.push(Elem::Rule(more));
                    }
                    Some(max) => {
                        let mut more = None;
                        for _ in *min..*max {
                            let alt = [one.clone()].into_iter().chain(more).collect();
                            more = Some(Elem::Rule(self.rule(vec![alt, Vec::new()])?));
                        }
                        out.extend(more);
                    }
                }
                out
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matches(g: &Grammar, text: &str) -> bool {
        let mut st = g.state();
        st.advance(text.as_bytes());
        st.can_finish()
    }

    #[test]
    fn as_in_python() {
        let cases: serde_json::Value = serde_json::from_str(include_str!("../../../../tests/data/regex.json")).unwrap();
        let (mut yes, mut no) = (0, 0);
        for case in cases.as_array().unwrap() {
            let src = case["regex"].as_str().unwrap();
            let g = match parse(src) {
                Ok(g) => g,
                // Such as a set without characters.
                Err(e) if e.to_string().contains("no text matches") && case["yes"] == serde_json::json!([]) => continue,
                Err(e) => panic!("{src:?}: {e}"),
            };
            for (list, want) in [("yes", true), ("no", false)] {
                for text in case[list].as_array().unwrap() {
                    let text = text.as_str().unwrap();
                    assert_eq!(matches(&g, text), want, "{src:?} with {text:?}");
                    *if want { &mut yes } else { &mut no } += 1;
                }
            }
        }
        assert!(yes > 1000 && no > 1000, "{yes} {no}");
    }

    #[test]
    fn what_it_does_not_take_is_an_error() {
        for (src, why) in [
            (r"(a)\1", r"\1 is not"), (r"\bword\b", r"\b is not"), (r"\p{L}", r"\p is not"), ("a(?=b)", "lookaround"),
            ("(?<=a)b", "lookaround"), ("(?i)a", "flags"), ("a++", "needs a group"), ("a**", "needs a group"),
            ("a{1,3}?{2}", "needs a group"), ("*a", "nothing to repeat"), ("{", "nothing to repeat"), ("a{b}", "a repetition is"),
            ("a{,}", "a repetition is"), ("a{3,2}", "under the least"), ("a{999999999999999999999}", "too many"), ("[]", "empty set"),
            ("[]a]", "empty set"), ("[a", "without its"), ("[a-", "without its"), ("[[:alpha:]]", "signs of a set"), ("[a&&b]", "signs of a set"),
            ("[b-a]", "later one"), (r"[\d-z]", "a range goes"), (r"[^\s\S]", "no text matches"), ("(a", "without its"),
            ("a)", "without its"), ("a^b", "only be at the start"), ("(a$)b", "only be at the end"), ("(^a)*", "only be at the start"),
            (r"\u12", "by its number"), (r"\ud800", "by its number"), (r"\x{110000}", "by its number"), ("a\\", "nothing after"),
            ("((a{300}){300}b){9999}(c{90000}){2}", "too large"),
        ] {
            let got = parse(src).err().unwrap_or_else(|| panic!("{src:?} was taken")).to_string();
            assert!(got.contains(why), "{src:?}: {got}");
        }
        let deep = |n: usize| format!("{}a{}", "(".repeat(n), "b)*".repeat(n));
        assert!(parse(&deep(MAX_GROUPS + 1)).is_err());
        assert!(matches(&parse(&deep(MAX_GROUPS)).unwrap(), &format!("a{}", "b".repeat(MAX_GROUPS))));
        // Repetitions of repetitions share their rules.
        let g = parse("((a{100}){100}){100}").unwrap();
        assert!(!matches(&g, &"a".repeat(1000)));
        assert!(matches(&parse("(a{100}){100}").unwrap(), &"a".repeat(10_000)));
    }
}
