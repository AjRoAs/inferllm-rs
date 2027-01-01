//! Looks for a regular expression in a text while it comes: what [`Trigger`](super::Trigger) needs. Its time grows with
//! the text and with the size of the expression, never with their product squared or worse: all the ways to match go on
//! at once, as in Pike's machine, in the order in which Perl, Python and ECMAScript prefer them. What they do not agree on is
//! what a group has after a repetition took nothing: here that one does not count.

use super::regex::{self, Node};
use super::err;
use forja::Result;

/// The instructions and ranges of characters of an expression, as each character may go through all of them.
pub(super) const MAX_SIZE: usize = 4000;
/// Groups whose place is remembered: each way to match has its own.
const MAX_GROUPS: usize = 16;

#[derive(Debug)]
enum Op {
    Char(Vec<(u32, u32)>),
    /// Goes on in any of these, the first ones preferred.
    To(Vec<usize>),
    /// Here starts or ends what this group has: two numbers for each one.
    Mark(usize),
    Start,
    End,
    Found,
}

#[derive(Debug)]
pub(super) struct Search {
    ops: Vec<Op>,
    groups: usize,
    size: usize,
}

/// A way to match: the instruction it is at, and where the match and its groups start and end.
type Way = (usize, Vec<usize>);

const NOWHERE: usize = usize::MAX;

/// How far a search is in a text.
#[derive(Clone, Debug)]
pub(super) struct Searching {
    ways: Vec<Way>,
    best: Option<Vec<usize>>,
    /// Bytes read.
    at: usize,
}

impl Search {
    /// `whole`: the expression has to match all the text.
    pub fn new(src: &str, whole: bool) -> Result<Search> {
        let node = regex::tree(src)?;
        // As llama.cpp, for which these anchors are of both sides of an `|`.
        let whole = whole || src.starts_with('^') && src.ends_with('$');
        let mut search = Search { ops: Vec::new(), groups: 0, size: 0 };
        if whole {
            search.op(Op::Start)?;
        }
        search.add(&node)?;
        if whole {
            search.op(Op::End)?;
        }
        search.op(Op::Found)?;
        Ok(search)
    }

    pub fn size(&self) -> usize {
        self.size
    }

    fn op(&mut self, op: Op) -> Result<usize> {
        self.size += if let Op::Char(ranges) = &op { ranges.len().max(1) } else { 1 };
        if self.size > MAX_SIZE {
            return Err(err("regex: too large for a trigger"));
        }
        self.ops.push(op);
        Ok(self.ops.len() - 1)
    }

    fn add(&mut self, node: &Node) -> Result<()> {
        match node {
            Node::Char(ranges) => drop(self.op(Op::Char(ranges.clone()))?),
            Node::Start => drop(self.op(Op::Start)?),
            Node::End => drop(self.op(Op::End)?),
            Node::Sequence(all) => all.iter().try_for_each(|node| self.add(node))?,
            Node::Group(node) => {
                self.groups += 1;
                if self.groups > MAX_GROUPS {
                    return Err(err(format!("regex: a trigger with more than {MAX_GROUPS} groups: those that only join are (?:...)")));
                }
                // The first two are of the whole match.
                let mark = 2 * self.groups;
                self.op(Op::Mark(mark))?;
                self.add(node)?;
                self.op(Op::Mark(mark + 1))?;
            }
            Node::Any(all) => {
                let fork = self.op(Op::To(Vec::new()))?;
                let (mut starts, mut ends) = (Vec::new(), Vec::new());
                for node in all {
                    starts.push(self.ops.len());
                    self.add(node)?;
                    ends.push(self.op(Op::To(Vec::new()))?);
                }
                self.ops[fork] = Op::To(starts);
                let end = self.ops.len();
                ends.into_iter().for_each(|i| self.ops[i] = Op::To(vec![end]));
            }
            Node::Repeat(node, min, max, lazy) => {
                let groups = self.groups;
                // Each copy has the same groups: the last one counts.
                let again = |search: &mut Search| {
                    search.groups = groups;
                    search.add(node)
                };
                for _ in 0..*min {
                    again(self)?;
                }
                let either = |go: usize, leave: usize| Op::To(if *lazy { vec![leave, go] } else { vec![go, leave] });
                match max {
                    Some(max) => {
                        let mut forks = Vec::new();
                        for _ in *min..*max {
                            forks.push(self.op(Op::To(Vec::new()))?);
                            again(self)?;
                        }
                        let end = self.ops.len();
                        forks.into_iter().for_each(|i| self.ops[i] = either(i + 1, end));
                    }
                    None => {
                        let fork = self.op(Op::To(Vec::new()))?;
                        again(self)?;
                        self.op(Op::To(vec![fork]))?;
                        self.ops[fork] = either(fork + 1, self.ops.len());
                    }
                }
            }
        }
        Ok(())
    }

    pub fn start(&self) -> Searching {
        let mut new = Searching { ways: Vec::new(), best: None, at: 0 };
        self.reach(&mut new.ways, &mut vec![false; self.ops.len()], self.first(0), 0, false);
        new
    }

    fn first(&self, at: usize) -> Way {
        let mut marks = vec![NOWHERE; 2 * self.groups + 2];
        marks[0] = at;
        (0, marks)
    }

    /// Adds to `ways` all the instructions that `way` gets to without reading, in their order.
    fn reach(&self, ways: &mut Vec<Way>, seen: &mut [bool], way: Way, at: usize, end: bool) {
        let mut left = vec![way];
        while let Some((i, mut marks)) = left.pop() {
            if std::mem::replace(&mut seen[i], true) {
                continue;
            }
            match &self.ops[i] {
                Op::To(all) => left.extend(all.iter().rev().map(|&to| (to, marks.clone()))),
                Op::Mark(mark) => {
                    marks[*mark] = at;
                    left.push((i + 1, marks));
                }
                Op::Start if at > 0 => {}
                Op::End if !end => ways.push((i, marks)),
                Op::Start | Op::End => left.push((i + 1, marks)),
                Op::Char(_) | Op::Found => ways.push((i, marks)),
            }
        }
    }

    /// Goes on with a character of `len` bytes.
    pub fn read(&self, now: &mut Searching, c: char, len: usize) {
        now.at += len;
        let (mut next, mut seen) = (Vec::new(), vec![false; self.ops.len()]);
        for (i, marks) in std::mem::take(&mut now.ways) {
            match &self.ops[i] {
                Op::Found => {
                    now.best = Some(marks);
                    break;
                }
                Op::Char(ranges) if ranges.iter().any(|r| (r.0..=r.1).contains(&(c as u32))) => {
                    self.reach(&mut next, &mut seen, (i + 1, marks), now.at, false);
                }
                _ => {}
            }
        }
        if now.best.is_none() {
            self.reach(&mut next, &mut seen, self.first(now.at), now.at, false);
        }
        now.ways = next;
    }

    /// Where the match of the text so far starts, or the first of its groups that is not empty, as in llama.cpp.
    pub fn found(&self, now: &Searching) -> Option<usize> {
        let mut seen = vec![false; self.ops.len()];
        let ended = |(i, marks): &Way| -> Option<Vec<usize>> {
            match self.ops[*i] {
                Op::Found => Some(marks.clone()),
                Op::End => {
                    let mut ways = Vec::new();
                    self.reach(&mut ways, &mut seen, (*i, marks.clone()), now.at, true);
                    ways.into_iter().find(|way| matches!(self.ops[way.0], Op::Found)).map(|way| way.1)
                }
                _ => None,
            }
        };
        let marks = now.ways.iter().find_map(ended).or(now.best.clone())?;
        let group = marks[2..].chunks(2).find(|g| g[0] != NOWHERE && g[1] != NOWHERE && g[0] < g[1]);
        Some(group.map_or(marks[0], |g| g[0]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Against Python, which looks again in each start of each text: see scripts/gen_regex_fixtures.py.
    #[test]
    fn finds_what_python_finds() {
        let cases: serde_json::Value = serde_json::from_str(include_str!("../../../../tests/data/triggers.json")).unwrap();
        let (mut yes, mut no) = (0, 0);
        for case in cases.as_array().unwrap() {
            let (src, whole) = (case["regex"].as_str().unwrap(), case["whole"] == true);
            let search = Search::new(src, whole).unwrap_or_else(|e| panic!("{src:?}: {e}"));
            for one in case["texts"].as_array().unwrap() {
                let text = one[0].as_str().unwrap();
                let mut now = search.start();
                let mut got = vec![search.found(&now)];
                for c in text.chars() {
                    search.read(&mut now, c, c.len_utf8());
                    got.push(search.found(&now));
                }
                let want: Vec<Option<usize>> = one[1].as_array().unwrap().iter().map(|v| v.as_u64().map(|n| n as usize)).collect();
                assert_eq!(got, want, "{src:?} in {text:?}, whole: {whole}");
                yes += want.iter().flatten().count();
                no += want.iter().filter(|w| w.is_none()).count();
            }
        }
        assert!(yes > 1000 && no > 1000, "{yes} {no}");
    }

    /// Expressions that take others an exponential time, or too much memory.
    #[test]
    fn hostile_ones() {
        for src in ["(a*)*b", "(a|a)*b", "(a|aa)+$", "(?:a?){900}a{900}b", "((a*)*)*b"] {
            let search = Search::new(src, false).unwrap();
            let mut now = search.start();
            for _ in 0..300 {
                search.read(&mut now, 'a', 1);
                assert!(now.ways.len() <= search.ops.len());
            }
            assert_eq!(search.found(&now), (src == "(a|aa)+$").then_some(299), "{src}");
        }
        for (src, why) in [("a{5000}", "too large"), ("(?:a{100}){100}", "too large"), ("(a)(?=b)", "lookaround"), (r"\bword", r"\b is not")] {
            let got = Search::new(src, false).unwrap_err().to_string();
            assert!(got.contains(why), "{src}: {got}");
        }
        assert!(Search::new(&"(a)".repeat(17), false).unwrap_err().to_string().contains("groups"));
    }
}
