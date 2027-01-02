//! What a text has inside: thinking, answer and calls to tools, for the APIs that give them apart.

use super::formats::{self, CHANNELS, Channel, MARKS, MESSAGES, SECTIONS, Section, Stop, THINKING};
use super::*;

/// Those that the model can call, and whether it can call only one.
pub(super) type Tools<'a> = (&'a [ToolDef], bool);

/// A part of a text, or more of the same one.
#[derive(Debug, PartialEq)]
pub(super) enum Piece {
    Thinking(String),
    Text(String),
    /// A call to the tool of this name, whose arguments follow.
    Call(String),
    Arguments(String),
    /// The arguments are whole. A call without it was cut, or they are not JSON.
    End,
}

#[derive(PartialEq)]
enum Stage {
    Start,
    Thinking,
    Answer,
    /// Messages of gpt-oss, and what the one that has started is.
    Messages(Option<Channel>),
    /// The answer of Cohere, and which of [`SECTIONS`] is open.
    Sections(Option<usize>),
}

pub(super) const TOOL_CALL: &str = "<tool_call>";
pub(super) const TOOL_CALLS: &str = "[TOOL_CALLS]";
const CLOSE: &str = "</tool_call>";

/// A JSON object, or a list of them, that may be calls.
struct Block {
    /// What announced it, if anything, and where that starts.
    mark: Option<&'static str>,
    start: usize,
    /// How much of the text has been looked at, and what it is inside of.
    at: usize,
    depth: usize,
    string: bool,
    escape: bool,
    /// The last thing was a `{`.
    fresh: bool,
    /// Where the object that may be a call starts, and the depth around it.
    item: Option<(usize, usize)>,
    /// The call of this object comes out while it is written, and how much of the text has: `None` after the arguments.
    live: Option<Option<usize>>,
    /// Where its arguments start, and whether a call before it is not whole.
    args: usize,
    broken: bool,
    /// It has had some call, so it is not text.
    any: bool,
    /// The whole calls that do not come out until it is known that nothing follows.
    found: Vec<(String, Json)>,
    /// It has ended.
    whole: bool,
}

/// What starts as calls in the way of some family, which come out when they are whole.
struct Foreign {
    mark: &'static str,
    start: usize,
    /// How much of the text there was the last time that it was read: again and again would be slow.
    tried: usize,
}

/// Separates what a model thinks, as between `<think>` and `</think>`, its answer and the calls to tools, while they come.
pub(super) struct Parts<'a> {
    tools: Option<Tools<'a>>,
    /// A grammar makes the answer a call.
    forced: bool,
    /// Whether the arguments come out as they are written. Without it, a call that is cut is text.
    live: bool,
    stage: Stage,
    /// Holds what may be the start of the end of the thinking, or of a call to a tool.
    gate: TextStream,
    /// How much of the text has gone through `gate`.
    read: usize,
    /// Where the answer starts.
    answer: usize,
    /// Whether only blanks have come of this part, which do not count.
    blank: bool,
    /// Whether the answer may be a call without a mark.
    bare: bool,
    block: Option<Block>,
    foreign: Option<Foreign>,
    /// What ends the thinking.
    close: &'static str,
    /// Blanks beside a call, which count only if text follows.
    held: String,
    /// Whether the last thing that came out is text, and whether any did.
    text: bool,
    said: bool,
    calls: usize,
    /// Some call is not whole.
    broken: bool,
    out: Vec<Piece>,
}

impl<'a> Parts<'a> {
    /// `open`: the prompt ends where the thinking starts, which ends with this.
    fn new(open: Option<&'static str>, tools: Option<Tools<'a>>, forced: bool, live: bool) -> Parts<'a> {
        Parts {
            tools,
            forced,
            live,
            stage: match open {
                Some(close) if close == SECTIONS[0].1 => Stage::Sections(Some(0)),
                Some(_) => Stage::Thinking,
                None => Stage::Start,
            },
            gate: TextStream::new(vec![open.unwrap_or_default().into()]),
            read: 0,
            answer: 0,
            blank: true,
            bare: tools.is_some(),
            block: None,
            foreign: None,
            close: open.unwrap_or_default(),
            held: String::new(),
            text: false,
            said: false,
            calls: 0,
            broken: false,
            out: Vec::new(),
        }
    }

    /// Goes on with the answer at `at`, as text until a mark.
    fn go_on(&mut self, at: usize) {
        let marks = if self.tools.is_some() { MARKS.map(String::from).to_vec() } else { Vec::new() };
        (self.gate, self.read) = (TextStream::new(marks), at);
    }

    fn start_answer(&mut self, at: usize, blank: bool) {
        self.go_on(at);
        (self.stage, self.answer, self.blank) = (Stage::Answer, at, blank);
    }

    /// What is new in `text`, which has all that came. At the `end`, nothing is left.
    pub fn take(&mut self, text: &str, end: bool) -> Vec<Piece> {
        if self.stage == Stage::Start {
            let start = text.trim_start();
            if SECTIONS.iter().any(|(open, ..)| start.starts_with(open)) {
                self.stage = Stage::Sections(None);
            } else if let Some((rest, close)) = THINKING.iter().find_map(|(open, close)| Some((start.strip_prefix(open)?, close))) {
                (self.stage, self.read, self.close) = (Stage::Thinking, text.len() - rest.len(), close);
                self.gate = TextStream::new(vec![close.to_string()]);
            } else if CHANNELS.iter().any(|mark| start.starts_with(mark)) {
                self.stage = Stage::Messages(None);
            } else if !end && THINKING.iter().map(|(open, _)| open).chain(SECTIONS.iter().map(|(open, ..)| open)).chain(&CHANNELS).any(|mark| mark.starts_with(start)) {
                return Vec::new();
            } else {
                self.start_answer(0, false);
            }
        }
        if self.stage == Stage::Thinking {
            let mut thinking = self.gate.push(&text.as_bytes()[self.read..]);
            self.read = text.len();
            if end {
                thinking += &self.gate.finish();
                self.answer = text.len();
            }
            if self.blank {
                thinking = thinking.trim_start().to_string();
                self.blank = thinking.is_empty();
            }
            if !thinking.is_empty() {
                self.out.push(Piece::Thinking(thinking));
            }
            if self.gate.stopped() {
                self.start_answer(text.find(self.close).expect("it has come") + self.close.len(), true);
            }
        }
        if self.stage == Stage::Answer {
            if self.blank {
                self.answer = text.len() - text[self.answer..].trim_start().len();
                self.read = self.answer;
                self.blank = self.answer == text.len();
            }
            while self.advance(text, end) {}
            if end && self.calls == 0 {
                let held = std::mem::take(&mut self.held);
                self.out.extend((!held.is_empty()).then_some(Piece::Text(held)));
            }
        }
        while matches!(self.stage, Stage::Messages(_)) && self.message(text, end) {}
        while matches!(self.stage, Stage::Sections(_)) && self.section(text, end) {}
        std::mem::take(&mut self.out)
    }

    /// Takes the head of a message of gpt-oss, or what there is of the rest. False if there is nothing more to take for now.
    fn message(&mut self, text: &str, end: bool) -> bool {
        let rest = &text[self.read..];
        let Stage::Messages(Some(channel)) = &self.stage else {
            let Some((head, _)) = rest.split_once("<|message|>") else {
                // Without a single mark it was another model's.
                if end && self.read == 0 && !MESSAGES.iter().any(|mark| text.contains(mark)) {
                    self.out.push(Piece::Text(text.into()));
                    self.read = text.len();
                }
                return false;
            };
            self.read += head.len() + "<|message|>".len();
            self.stage = Stage::Messages(Some(formats::channel(head, self.tools.map_or(&[], |(defs, _)| defs))));
            self.blank = true;
            return true;
        };
        let channel = channel.clone();
        let stop = MESSAGES.iter().filter_map(|mark| Some((rest.find(mark)?, *mark))).min();
        let new = &rest[..stop.map_or_else(|| sure(rest, &MESSAGES, end), |(at, _)| at)];
        if let Channel::Call(name) = channel {
            if stop.is_none() && !end {
                return false;
            }
            match serde_json::from_str(new).ok().and_then(object) {
                Some(input) => self.call((name, input)),
                // One that is cut or is not JSON is text.
                None => self.out.extend((!new.is_empty()).then(|| Piece::Text(new.into()))),
            }
        } else if !new.is_empty() {
            self.tell(new, channel == Channel::Text);
        }
        self.read += new.len();
        let Some((_, mark)) = stop else { return false };
        self.read += if mark == "<|end|>" { mark.len() } else { 0 };
        self.stage = Stage::Messages(None);
        true
    }

    /// More of a message or a section.
    fn tell(&mut self, new: &str, text: bool) {
        // The texts of two are not one.
        let apart = if std::mem::take(&mut self.blank) && self.said && text { "\n\n" } else { "" };
        self.said |= text;
        self.out.push(if text { Piece::Text(format!("{apart}{new}")) } else { Piece::Thinking(new.into()) });
    }

    /// Takes what there is until a section of Cohere starts or ends. False if there is nothing more to take for now.
    fn section(&mut self, text: &str, end: bool) -> bool {
        let Stage::Sections(open) = self.stage else { return false };
        let rest = &text[self.read..];
        let kind = open.map(|i| SECTIONS[i].2);
        // A thought may not have its end, and the others can talk of these marks.
        let mut marks: Vec<(&str, Option<usize>)> = open.iter().map(|&i| (SECTIONS[i].1, None)).collect();
        if matches!(kind, None | Some(Section::Thinking)) {
            marks.extend(SECTIONS.iter().enumerate().map(|(i, (mark, ..))| (*mark, Some(i))));
        }
        let stop = marks.iter().filter_map(|&(mark, next)| Some((rest.find(mark)?, mark, next))).min();
        let sure = || sure(rest, &marks.iter().map(|(mark, _)| *mark).collect::<Vec<_>>(), end);
        let new = &rest[..stop.map_or_else(sure, |(at, ..)| at)];
        match kind {
            Some(Section::Calls) if stop.is_none() && !end => return false,
            Some(Section::Calls) => match self.tools.and_then(|(defs, _)| formats::actions(new, defs)) {
                Some(calls) => calls.into_iter().for_each(|call| self.call(call)),
                None if new.is_empty() => {}
                None => self.tell(new, true),
            },
            // Between two sections only blanks are nothing.
            None if stop.is_none() && !end && new.trim().is_empty() => return false,
            None if new.trim().is_empty() => {}
            _ if new.is_empty() => {}
            _ => self.tell(new, kind != Some(Section::Thinking)),
        }
        self.read += new.len();
        let Some((_, mark, next)) = stop else { return false };
        self.read += mark.len();
        (self.stage, self.blank) = (Stage::Sections(next), true);
        true
    }

    /// Whether the answer has started.
    pub fn answering(&self) -> bool {
        match self.stage {
            Stage::Sections(Some(i)) => SECTIONS[i].2 != Section::Thinking,
            _ => matches!(self.stage, Stage::Answer | Stage::Messages(Some(Channel::Text | Channel::Call(_)))),
        }
    }

    /// Whether the text ended with calls, all of them whole.
    pub fn called(&self) -> bool {
        self.calls > 0 && !self.broken
    }

    fn say(&mut self, new: &str) {
        self.held += new;
        if !self.text && self.held.trim().is_empty() {
            return;
        }
        let mut new = std::mem::take(&mut self.held);
        if !self.said && self.calls > 0 {
            new = new.trim_start().to_string();
        }
        if !new.is_empty() {
            (self.text, self.said) = (true, true);
            self.out.push(Piece::Text(new));
        }
    }

    /// Whether one more call can come out.
    fn room(&self) -> bool {
        self.calls == 0 || !self.tools.is_some_and(|(_, one)| one)
    }

    fn begin(&mut self, name: String) {
        self.text = false;
        self.calls += 1;
        self.out.push(Piece::Call(name));
    }

    fn call(&mut self, (name, input): (String, Json)) {
        if self.room() {
            self.begin(name);
            self.out.extend([Piece::Arguments(input.to_string()), Piece::End]);
        }
    }

    /// Takes one thing of the answer. False if there is nothing more to take for now.
    fn advance(&mut self, text: &str, end: bool) -> bool {
        if let Some(block) = self.block.take() {
            return self.calls_in(block, text, end);
        }
        if let Some(foreign) = self.foreign.take() {
            return self.foreign_calls(foreign, text, end);
        }
        if self.bare {
            let rest = text[self.answer..].trim_start();
            let at = text.len() - rest.len();
            if !end && TOOL_CALLS.starts_with(rest) {
                return false;
            }
            self.bare = false;
            if rest.starts_with(['{', '[']) && !rest.starts_with(TOOL_CALLS) {
                self.held += &text[self.answer..at];
                self.block = Some(Block::new(None, at, at));
                return true;
            }
        }
        let mut new = self.gate.push(&text.as_bytes()[self.read..]);
        if end {
            new += &self.gate.finish();
        }
        self.say(&new);
        let Some(word) = self.gate.word() else {
            self.read = text.len();
            return false;
        };
        let mark = MARKS.into_iter().find(|mark| *mark == word).expect("one of them");
        // Nothing of the text before `read` had the whole mark: the first one that ends after it is this.
        let from = (self.read + 1).saturating_sub(mark.len()).max(self.answer);
        let from = (0..=from).rfind(|&i| text.is_char_boundary(i)).unwrap_or(0);
        let start = from + text[from..].find(mark).expect("it has come");
        self.foreign = Some(Foreign { mark, start, tried: start });
        true
    }

    /// Goes on with what follows a mark, as [`Parts::advance`].
    fn foreign_calls(&mut self, mut foreign: Foreign, text: &str, end: bool) -> bool {
        let Foreign { mark, start, tried } = foreign;
        let Some((defs, _)) = self.tools else { return self.as_text(mark, start) };
        let from = start + mark.len();
        let rest = &text[from..];
        if matches!(mark, TOOL_CALL | TOOL_CALLS) {
            let json = rest.trim_start();
            if json.is_empty() && !end {
                self.foreign = Some(foreign);
                return false;
            }
            if json.is_empty() || json.starts_with(['{', '[']) {
                self.block = Some(Block::new(Some(mark), start, from));
                return true;
            }
        }
        // All the ways to end a call have one of these.
        let ended = text.as_bytes()[tried.min(text.len())..].iter().any(|b| matches!(b, b'>' | b'}'));
        let read = match end || ended || text.len() - start >= 2 * (tried - start) {
            true => formats::read(mark, rest, defs, end),
            false => Err(Stop::More),
        };
        match read {
            Ok((calls, used)) => {
                calls.into_iter().for_each(|call| self.call(call));
                self.go_on(from + used);
                true
            }
            Err(Stop::More) if !end => {
                if ended || text.len() - start >= 2 * (tried - start) {
                    foreign.tried = text.len();
                }
                self.foreign = Some(foreign);
                false
            }
            Err(_) => self.as_text(mark, start),
        }
    }

    /// Goes on with what may be calls, as [`Parts::advance`].
    fn calls_in(&mut self, mut block: Block, text: &str, end: bool) -> bool {
        if !block.whole && !self.walk(&mut block, text, end) {
            return self.as_text(block.mark.unwrap_or_default(), block.start);
        }
        if !block.whole {
            if !end {
                self.block = Some(block);
                return false;
            }
            // A list cut after some call, or a call cut after its arguments.
            self.broken |= block.any;
            return !block.any && self.as_text(block.mark.unwrap_or_default(), block.start);
        }
        if !block.any && block.found.is_empty() {
            return self.as_text(block.mark.unwrap_or_default(), block.start);
        }
        let rest = text[block.at..].trim_start();
        let close = if block.mark == Some(TOOL_CALL) { CLOSE } else { "" };
        if rest.len() < close.len() && close.starts_with(rest) || block.mark.is_none() && rest.is_empty() {
            if end {
                block.found.into_iter().for_each(|call| self.call(call));
            } else {
                self.block = Some(block);
            }
            return false;
        }
        if !block.found.is_empty() {
            // An answer in JSON, with more behind.
            return self.as_text(block.mark.unwrap_or_default(), block.start);
        }
        self.go_on(if rest.starts_with(close) && !close.is_empty() { text.len() - rest.len() + close.len() } else { block.at });
        true
    }

    /// What looked like a call is not: its mark is text, and what follows may have others.
    fn as_text(&mut self, mark: &str, start: usize) -> bool {
        self.say(mark);
        self.go_on(start + mark.len());
        true
    }

    /// Looks at what is new of a block. False if it is not one.
    fn walk(&mut self, block: &mut Block, text: &str, end: bool) -> bool {
        let Some((defs, _)) = self.tools else { return false };
        let out_now = block.mark.is_some() || self.forced;
        while let Some(&b) = text.as_bytes().get(block.at) {
            let i = block.at;
            block.at += 1;
            if block.string {
                block.string = block.escape || b != b'"';
                block.escape = !block.escape && b == b'\\';
                continue;
            }
            if b.is_ascii_whitespace() {
                // The arguments come out without blanks, as those of an answer that is whole.
                if let Some(Some(told)) = &mut block.live {
                    self.out.extend((*told < i).then(|| Piece::Arguments(text[*told..i].to_string())));
                    *told = i + 1;
                }
                continue;
            }
            let odd = std::mem::take(&mut block.fresh) && !matches!(b, b'"' | b'}');
            if !block.any && (odd || block.depth == 0 && !matches!(b, b'{' | b'[')) {
                return false;
            }
            match b {
                b'"' => block.string = true,
                b'{' | b'[' => {
                    if b == b'{' {
                        block.fresh = true;
                        match block.item {
                            None if block.depth < 2 => block.item = Some((i, block.depth)),
                            Some((from, depth)) if depth + 1 == block.depth && block.live.is_none() => {
                                let now = self.live && !end && out_now && self.room();
                                if let Some(name) = now.then(|| before_arguments(&text[from..i], defs)).flatten() {
                                    self.begin(name);
                                    (block.broken, self.broken) = (self.broken, true);
                                    (block.live, block.any) = (Some(Some(i)), true);
                                    block.args = i;
                                }
                            }
                            _ => {}
                        }
                    }
                    block.depth += 1;
                }
                b'}' | b']' => {
                    block.depth -= 1;
                    let Some((from, depth)) = block.item else {
                        block.whole = block.depth == 0;
                        if block.whole {
                            return true;
                        }
                        continue;
                    };
                    if let Some(Some(told)) = block.live
                        && block.depth == depth + 1
                    {
                        self.out.push(Piece::Arguments(text[told..=i].to_string()));
                        block.live = Some(None);
                        if serde_json::from_str::<Json>(&text[block.args..=i]).is_ok() {
                            self.out.push(Piece::End);
                            self.broken = block.broken;
                        }
                    }
                    if block.depth == depth {
                        block.item = None;
                        if block.live.take().is_none()
                            && let Some(call) = serde_json::from_str(&text[from..=i]).ok().and_then(|v| extract_call(&v, defs))
                        {
                            if out_now {
                                block.any = true;
                                self.call(call);
                            } else {
                                block.found.push(call);
                            }
                        }
                        block.whole = depth == 0;
                        if block.whole {
                            return true;
                        }
                    }
                }
                _ => {}
            }
        }
        if let Some(Some(told)) = &mut block.live
            && *told < text.len()
        {
            self.out.push(Piece::Arguments(text[*told..].to_string()));
            *told = text.len();
        }
        true
    }
}

impl Block {
    fn new(mark: Option<&'static str>, start: usize, at: usize) -> Block {
        Block {
            mark,
            start,
            at,
            depth: 0,
            string: false,
            escape: false,
            fresh: false,
            item: None,
            live: None,
            args: 0,
            broken: false,
            any: false,
            found: Vec::new(),
            whole: false,
        }
    }
}

/// How much of `rest` is not what may be the start of one of `marks`, which waits.
fn sure(rest: &str, marks: &[&str], end: bool) -> usize {
    let longest = marks.iter().map(|mark| mark.len()).max().unwrap_or(0);
    let held = rest.char_indices().rev().map(|(at, _)| at).take(longest);
    held.filter(|&at| !end && marks.iter().any(|mark| mark.starts_with(&rest[at..]))).last().unwrap_or(rest.len())
}

/// The name of the tool, if `head` is all that a call has before the value of its arguments.
fn before_arguments(head: &str, defs: &[ToolDef]) -> Option<String> {
    let key = head.trim_end().strip_suffix(':')?.trim_end();
    let call = serde_json::from_str::<Json>(&format!("{head}null}}")).ok()?;
    if !key.ends_with("\"arguments\"") && !(key.ends_with("\"parameters\"") && is_of_llama(&call)) {
        return None;
    }
    let name = call["name"].as_str().filter(|name| defs.iter().any(|t| t.name == *name))?;
    Some(name.to_string())
}

/// LLaMA 3 writes `parameters`, as the definitions of tools do: with something else it may be one of those.
fn is_of_llama(call: &Json) -> bool {
    call.get("parameters").is_some()
        && call.as_object().is_some_and(|all| all.iter().all(|(k, v)| matches!(&k[..], "name" | "parameters") || k == "type" && v == "function"))
}

/// The tool that a whole object calls, with its arguments.
fn extract_call(v: &Json, defs: &[ToolDef]) -> Option<(String, Json)> {
    let name = v.get("name")?.as_str().filter(|name| defs.iter().any(|t| t.name == *name))?;
    let input = v.get("arguments").or(v.get("parameters"));
    if v.get("arguments").is_none() && input.is_some() && !is_of_llama(v) {
        return None;
    }
    Some((name.to_string(), object(input.cloned().unwrap_or_default())?))
}

/// Arguments as an object: some write it as a text, and none at all if there are none.
pub(super) fn object(input: Json) -> Option<Json> {
    let input = match input {
        Json::Null => json!({}),
        Json::String(s) => serde_json::from_str(&s).ok()?,
        other => other,
    };
    input.is_object().then_some(input)
}

/// The same for OpenAI's conversations, whose answers can have the thinking inside as the model wrote it. Those of
/// gpt-oss and Cohere always go apart: their templates put marks of their own around an answer.
pub(super) struct Mixed<'a> {
    parts: Parts<'a>,
    apart: bool,
    /// How much of the text before the answer has come out.
    told: usize,
}

impl Mixed<'_> {
    /// As [`Parts::take`], without [`Piece::Thinking`] unless it goes apart.
    pub fn take(&mut self, text: &str, end: bool) -> Vec<Piece> {
        let mut pieces = self.parts.take(text, end);
        if self.apart || matches!(self.parts.stage, Stage::Messages(_) | Stage::Sections(_)) {
            return pieces;
        }
        pieces.retain(|piece| !matches!(piece, Piece::Thinking(_)));
        let known = match self.parts.stage {
            Stage::Start => 0,
            Stage::Thinking => text.len(),
            Stage::Answer => self.parts.answer,
            Stage::Messages(_) | Stage::Sections(_) => unreachable!("seen above"),
        };
        if self.told < known {
            pieces.insert(0, Piece::Text(text[self.told..known].to_string()));
            self.told = known;
        }
        pieces
    }

    pub fn called(&self) -> bool {
        self.parts.called()
    }
}

/// An event of a stream.
pub(super) fn line(event: Json) -> String {
    format!("event: {}\ndata: {event}\n\n", event["type"].as_str().unwrap_or_default())
}

impl Server<'_> {
    pub(super) fn mixed_parts<'a>(&self, ask: &'a Ask) -> Mixed<'a> {
        Mixed { parts: self.parts(ask, false), apart: ask.apart, told: 0 }
    }

    /// For the text that comes after the prompt of `ask`. `one`: no more than a call to a tool.
    pub(super) fn parts<'a>(&self, ask: &'a Ask, one: bool) -> Parts<'a> {
        let prompt = &ask.prompts[0];
        let tail = self.tokenizer.decode(&prompt[prompt.len().saturating_sub(8)..], true);
        // A grammar does not let the model go on thinking, unless it waits.
        let free = ask.grammar.as_ref().is_none_or(Grammar::is_lazy);
        let open = THINKING.iter().find(|(open, _)| free && tail.trim_end().ends_with(open.trim_end())).map(|(_, close)| *close);
        let tools = (ask.tool_choice != ToolChoice::None && !ask.tools.is_empty()).then_some((&ask.tools[..], one));
        Parts::new(open, tools, matches!(ask.tool_choice, ToolChoice::Required | ToolChoice::Named(_)), ask.stream)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pieces of the same kind together. A call is `name(arguments)`, with `!` if it is not whole.
    fn joined(pieces: Vec<Piece>) -> Vec<String> {
        let mut all: Vec<String> = Vec::new();
        let mut last = ' ';
        for piece in pieces {
            let (kind, new) = match piece {
                Piece::Thinking(t) => ('?', t),
                Piece::Text(t) => ('=', t),
                Piece::Call(name) => ('!', name),
                Piece::Arguments(a) => {
                    assert_eq!(last, '!', "arguments {a} without a call");
                    *all.last_mut().unwrap() += &a;
                    continue;
                }
                Piece::End => {
                    assert_eq!(last, '!');
                    let call = all.last_mut().unwrap();
                    *call = call.replacen('!', ":", 1);
                    last = ' ';
                    continue;
                }
            };
            assert!(!new.is_empty());
            match all.last_mut().filter(|_| last == kind && kind != '!') {
                Some(text) => *text += &new,
                None => all.push(format!("{kind}{new}")),
            }
            last = kind;
        }
        all
    }

    /// Cut anywhere, the parts are those of the whole text.
    #[test]
    fn parts_of_a_text() {
        let defs = [ToolDef { name: "f".into(), parameters: json!({"type": "object"}) }];
        let call = r#"<tool_call>
{"name": "f", "arguments": {"ñ": [1, {"b": "} \" <tool_call></tool_call> \\"}]}}
</tool_call>"#;
        let said = r#":f{"ñ":[1,{"b":"} \" <tool_call></tool_call> \\"}]}"#;
        let bad = r#"<tool_call>{"name": "f", "arguments": "x"}</tool_call>"#;
        // Open, with tools, what a grammar makes a call.
        let cases: Vec<(String, bool, bool, bool, Vec<&str>)> = vec![
            ("hola < ñ".into(), false, false, false, vec!["=hola < ñ"]),
            (" <think>\n a</b ñ</think>\n\nsí".into(), false, false, false, vec!["?a</b ñ", "=sí"]),
            ("a</think>b".into(), true, false, false, vec!["?a", "=b"]),
            ("<think>\n\n</think>\n\nb".into(), false, false, false, vec!["=b"]),
            ("<think>a".into(), false, true, false, vec!["?a"]),
            (" a <tool_c b".into(), false, true, false, vec!["= a <tool_c b"]),
            ("  ".into(), false, true, false, vec!["=  "]),
            (format!("<think>x</think> voy {call}\n{call} ya"), false, true, false, vec!["?x", "=voy ", said, said, "=\n ya"]),
            (format!("\n{call}\n"), false, true, false, vec![said]),
            (format!("\n{call} ya"), false, true, false, vec![said, "=ya"]),
            // A mark that somebody writes about does not hold what follows.
            (format!("usa `<tool_call>` {call}"), false, true, false, vec!["=usa `<tool_call>` ", said]),
            (format!("<tool_call>{{<tool_call>[1] {call}"), false, true, false, vec!["=<tool_call>{<tool_call>[1] ", said]),
            (r#"[TOOL_CALLS] [{"name": "f", "arguments": {}}, {"arguments": {"a": 1}, "name": "f"}]"#.into(), false, true, false, vec![":f{}", r#":f{"a":1}"#]),
            (r#"[TOOL_CALLS][{"name":"f","arguments":"{\"a\": 1}"},{"name":"g","arguments":{}},{"name":"f"}]"#.into(), false, true, false, vec![r#":f{"a":1}"#, ":f{}"]),
            (r#"{"name": "f", "arguments": {}} "#.into(), false, true, false, vec![":f{}"]),
            (r#"{"name": "f", "arguments": {"a": 1.5}, "id": {"name": "f", "arguments": {}}}"#.into(), false, true, true, vec![r#":f{"a":1.5}"#]),
            (r#"{"name": "f", "arguments": {}} no"#.into(), false, true, false, vec![r#"={"name": "f", "arguments": {}} no"#]),
            (r#"{"name": "g"} no"#.into(), false, true, false, vec![r#"={"name": "g"} no"#]),
            (r#"{"a": {"name": "f", "arguments": {}}}"#.into(), false, true, false, vec![r#"={"a": {"name": "f", "arguments": {}}}"#]),
            ("[1, 2]".into(), false, true, false, vec!["=[1, 2]"]),
            ("[TOOL_CAL".into(), false, true, false, vec!["=[TOOL_CAL"]),
            // Arguments that are not an object, and a tool that is not there.
            (bad.into(), false, true, false, vec![&*Box::leak(format!("={bad}").into_boxed_str())]),
            (r#"<tool_call>{"name": "g", "arguments": {}}</tool_call>"#.into(), false, true, false, vec![r#"=<tool_call>{"name": "g", "arguments": {}}</tool_call>"#]),
            // The end came before that of the mark.
            (r#"<tool_call>{"name": "f", "arguments": {}}</tool"#.into(), false, true, false, vec![":f{}"]),
        ];
        for (text, open, tools, forced, want) in cases {
            let tools = tools.then_some((&defs[..], false));
            let calls = want.iter().any(|part| part.starts_with(':'));
            let ends: Vec<usize> = (0..=text.len()).filter(|&i| text.is_char_boundary(i)).collect();
            for (n, &cut) in ends.iter().enumerate() {
                for live in [false, true] {
                    // In two pieces, and character by character from the cut.
                    for steps in [&[cut][..], &ends[n..]] {
                        let of = || Parts::new(open.then_some("</think>"), tools, forced, live);
                        let mut parts = of();
                        let mut all: Vec<_> = steps.iter().flat_map(|&to| parts.take(&text[..to], false)).collect();
                        all.extend(parts.take(&text, true));
                        assert_eq!(joined(all), want, "{text} at {cut}");
                        assert_eq!(parts.called(), calls, "{text} at {cut}");
                        // With the thinking inside, it is the text without the calls.
                        let mut mixed = Mixed { parts: of(), apart: false, told: 0 };
                        let mut all: Vec<_> = steps.iter().flat_map(|&to| mixed.take(&text[..to], false)).collect();
                        all.extend(mixed.take(&text, true));
                        let got = joined(all);
                        if !calls {
                            assert_eq!(got, [format!("={text}")], "at {cut}");
                        }
                        let of = |all: Vec<String>| all.into_iter().filter(|p| p.starts_with(':')).collect::<Vec<_>>();
                        assert_eq!(of(got), of(want.iter().map(|p| p.to_string()).collect()), "{text} at {cut}");
                    }
                }
            }
        }
    }

    /// Arguments come out as they are written, and what is cut or is not JSON does not count as a call.
    #[test]
    fn arguments_come_as_they_are_written() {
        let defs = [ToolDef { name: "f".into(), parameters: json!({"type": "object"}) }];
        let run = |text: &str, one: bool, live: bool| {
            let mut parts = Parts::new(None, Some((&defs[..], one)), false, live);
            let mut all: Vec<_> = (0..text.len()).flat_map(|to| parts.take(&text[..to], false)).collect();
            let before = all.len();
            all.extend(parts.take(text, true));
            (joined(all), before, parts.called())
        };
        let long = format!(r#"<tool_call>{{"name": "f", "arguments": {{"a": "{}"}}}}</tool_call>"#, "x".repeat(100));
        assert!(run(&long, false, true).1 > 100);
        for cut in [60, 144] {
            let (all, before, called) = run(&long[..cut], false, false);
            assert_eq!((all, before, called), (vec![format!("={}", &long[..cut])], 0, false));
        }
        let (all, _, called) = run(&long[..60], false, true);
        assert_eq!((all, called), (vec![format!("!f{{\"a\":\"{}", "x".repeat(15))], false));
        let wrong = r#"<tool_call>{"name": "f", "arguments": {"a": x}}</tool_call> ya"#;
        assert_eq!(run(wrong, false, true).0, [r#"!f{"a":x}"#, "=ya"]);
        assert!(!run(wrong, false, true).2);
        // The good one after it does not mend it.
        assert!(!run(&[wrong, &long].concat(), false, true).2);
        for live in [false, true] {
            let (all, _, called) = run(&[&long[..], &long].concat(), true, live);
            assert_eq!((all.len(), called), (1, true));
        }
    }

    /// What the official templates write, from scripts/gen_tool_calls.py: whole, in pieces, cut and with other tools.
    #[test]
    fn calls_of_each_family() {
        let all: Vec<Json> = serde_json::from_str(include_str!("../../../tests/data/tool_calls.json")).unwrap();
        let tool = |t: &Json| ToolDef { name: t["name"].as_str().unwrap().into(), parameters: t["parameters"].clone() };
        let defs: Vec<ToolDef> = all[0]["tools"].as_array().unwrap().iter().map(tool).collect();
        let other = [ToolDef { name: "weathe".into(), parameters: json!({"type": "object"}) }];
        for case in &all[1..] {
            let (name, text) = (&case["name"], case["text"].as_str().unwrap());
            // Its thoughts go apart also in OpenAI's conversations.
            let channels = ["openai-gpt-oss-120b", "Cohere2MoE", "CohereForAI-c4ai-command-r7b-12-2024-tool_use"].iter().any(|n| name == n);
            let tail = case["tail"].as_str().unwrap().trim_end();
            let open = THINKING.iter().find(|(open, _)| tail.ends_with(open.trim_end())).map(|(_, close)| *close);
            let run = |to: &[usize], text: &str, live: bool| {
                let mut parts = Parts::new(open, Some((&defs[..], false)), false, live);
                let mut all: Vec<_> = to.iter().flat_map(|&to| parts.take(&text[..to], false)).collect();
                all.extend(parts.take(text, true));
                (joined(all), parts.called())
            };
            let of = |all: &[String], kind: char| -> Vec<String> {
                all.iter().filter_map(|p| p.strip_prefix(kind)).map(str::to_string).collect()
            };
            let calls = |all: &[String]| -> Vec<Json> {
                let one = |call: String| {
                    let (name, input) = call.split_at(call.find('{').unwrap());
                    json!([name, serde_json::from_str::<Json>(input).unwrap()])
                };
                of(all, ':').into_iter().map(one).collect()
            };
            let (whole, called) = run(&[], text, false);
            assert!(called, "{name}: {whole:?}");
            assert_eq!(json!(calls(&whole)), case["calls"], "{name}");
            assert_eq!(of(&whole, '=').concat().trim(), case["says"], "{name}");
            let thinking = if case["thinks"] == true { "Pienso." } else { "" };
            assert_eq!(of(&whole, '?').concat().trim(), thinking, "{name}");
            let ends: Vec<usize> = (0..=text.len()).filter(|&i| text.is_char_boundary(i)).collect();
            for live in [false, true] {
                let said = run(&ends, text, live);
                assert_eq!((calls(&said.0), of(&said.0, '='), of(&said.0, '?'), said.1), (calls(&whole), of(&whole, '='), of(&whole, '?'), true), "{name}");
            }
            for &cut in &ends {
                assert_eq!(run(&[cut], text, false).0, whole, "{name} at {cut}");
                // One that ends before its time has the calls that are whole, and is text if there is none.
                let short = &text[..cut];
                let some = calls(&run(&[], short, false).0);
                assert_eq!(some[..], case["calls"].as_array().unwrap()[..some.len()], "{name} at {cut}");
                let mut mixed = Mixed { parts: Parts::new(open, Some((&defs[..], false)), false, false), apart: false, told: 0 };
                if some.is_empty() && cut > 0 && !channels {
                    assert_eq!(joined(mixed.take(short, true)), [format!("={short}")], "{name}");
                }
            }
            let mut mixed = Mixed { parts: Parts::new(open, Some((&other[..], false)), false, false), apart: false, told: 0 };
            if !channels {
                assert_eq!(joined(mixed.take(text, true)), [format!("={text}")], "{name}");
            }
        }
    }

    /// The sections of Cohere, cut anywhere.
    #[test]
    fn sections() {
        let defs = [ToolDef { name: "f".into(), parameters: json!({"type": "object"}) }];
        let call = r#"<|START_ACTION|>[
    {"tool_call_id": "0", "tool_name": "f", "parameters": {"a": "<|END"}},
    {"tool_call_id": "1", "tool_name": "f", "parameters": {}}
]<|END_ACTION|>"#;
        let calls = [r#":f{"a":"<|END"}"#, ":f{}"];
        // Whether the prompt opens the thought.
        for (open, text, want) in [
            (true, "a < ñ<|END_THINKING|><|START_TEXT|> sí <|no\n<|END_TEXT|>".to_string(), vec!["?a < ñ", "= sí <|no\n"]),
            (false, "<|START_TEXT|>usa <|START_ACTION|><|END_TEXT|>".into(), vec!["=usa <|START_ACTION|>"]),
            (false, "<|START_THINKING|>a<|END_THINKING|>\n<|START_RESPONSE|>b".into(), vec!["?a", "=b"]),
            (true, format!("a<|END_THINKING|>{call}\n"), vec!["?a", calls[0], calls[1]]),
            (true, format!("<|END_THINKING|><|START_TEXT|>Voy.<|END_TEXT|>{call}"), vec!["=Voy.", calls[0], calls[1]]),
            // A thought without its end, and a text without its mark.
            (true, format!("a{call}"), vec!["?a", calls[0], calls[1]]),
            (true, "a<|END_THINKING|>b".into(), vec!["?a", "=b"]),
            (true, "a".into(), vec!["?a"]),
            // Cut, and a tool that is not there.
            (false, "<|START_ACTION|>[{\"tool_name\": \"f\"".into(), vec!["=[{\"tool_name\": \"f\""]),
            (false, "<|START_ACTION|>[{\"tool_name\": \"g\"}]<|END_ACTION|>".into(), vec!["=[{\"tool_name\": \"g\"}]"]),
            (false, "<|START_TE".into(), vec!["=<|START_TE"]),
        ] {
            let ends: Vec<usize> = (0..=text.len()).filter(|&i| text.is_char_boundary(i)).collect();
            for (n, &cut) in ends.iter().enumerate() {
                for steps in [&[cut][..], &ends[n..]] {
                    let parts = Parts::new(open.then_some("<|END_THINKING|>"), Some((&defs[..], false)), false, true);
                    let mut mixed = Mixed { parts, apart: false, told: 0 };
                    let mut all: Vec<_> = steps.iter().flat_map(|&to| mixed.take(&text[..to], false)).collect();
                    all.extend(mixed.take(&text, true));
                    assert_eq!(joined(all), want, "{text} at {cut}");
                    assert_eq!(mixed.called(), want.iter().any(|part| part.starts_with(':')), "{text}");
                }
            }
        }
    }

    /// The messages of gpt-oss, cut anywhere.
    #[test]
    fn messages_in_channels() {
        let defs = [ToolDef { name: "f".into(), parameters: json!({"type": "object"}) }];
        let call = r#"<|start|>assistant<|channel|>commentary to=functions.f <|constrain|>json<|message|>{"a": "<|x"}"#;
        let think = "<|channel|>analysis<|message|>a < ñ<|end|>";
        for (text, want) in [
            (format!("{think}<|start|>assistant<|channel|>final<|message|>sí <|no"), vec!["?a < ñ", "=sí <|no"]),
            (format!("{think}{call}"), vec!["?a < ñ", r#":f{"a":"<|x"}"#]),
            (format!("<|channel|>commentary<|message|>Voy.<|end|>{call}"), vec!["=Voy.", r#":f{"a":"<|x"}"#]),
            (" to=functions.f<|channel|>commentary json<|message|>{}".into(), vec![":f{}"]),
            ("<|channel|>commentary<|message|>a<|end|><|start|>assistant<|channel|>final<|message|>b".into(), vec!["=a\n\nb"]),
            // Cut before the message, one that is not whole, and a tool that is not there.
            (format!("{think}<|start|>assistant<|channel|>fin"), vec!["?a < ñ"]),
            (" to=functions.f<|channel|>commentary json<|message|>{\"a\": ".into(), vec!["={\"a\": "]),
            ("to=functions.f is a name".into(), vec!["=to=functions.f is a name"]),
            ("<|channel|>analysis to=python code<|message|>1+1".into(), vec!["?1+1"]),
        ] {
            let ends: Vec<usize> = (0..=text.len()).filter(|&i| text.is_char_boundary(i)).collect();
            for (n, &cut) in ends.iter().enumerate() {
                for steps in [&[cut][..], &ends[n..]] {
                    let mut mixed = Mixed { parts: Parts::new(None, Some((&defs[..], false)), false, true), apart: false, told: 0 };
                    let mut all: Vec<_> = steps.iter().flat_map(|&to| mixed.take(&text[..to], false)).collect();
                    all.extend(mixed.take(&text, true));
                    assert_eq!(joined(all), want, "{text} at {cut}");
                    assert_eq!(mixed.called(), want.iter().any(|part| part.starts_with(':')), "{text}");
                }
            }
        }
    }

    /// What is written without quotes takes the type of its schema, and what follows no format is text.
    #[test]
    fn arguments_without_quotes() {
        let defs = [ToolDef { name: "f".into(), parameters: json!({"type": "object", "properties": {
            "text": {"type": "string"}, "maybe": {"type": ["string", "null"]}, "any": {}, "n": {"type": "number"},
            "one": {"enum": ["1", "2"]}, "either": {"anyOf": [{"type": "integer"}, {"type": "string"}]}}}) }];
        let run = |text: &str| {
            let mut parts = Parts::new(None, Some((&defs[..], false)), false, false);
            joined(parts.take(text, true))
        };
        let call = |key: &str, value: &str| {
            format!("<tool_call>\n<function=f>\n<parameter={key}>\n{value}\n</parameter>\n</function>\n</tool_call>")
        };
        for (key, value, want) in [
            ("text", "12", r#""12""#), ("text", "{\"a\": 1}", r#""{\"a\": 1}""#), ("text", "\n a \n", r#""\n a \n""#), ("maybe", "null", "null"),
            ("maybe", "true", r#""true""#), ("any", "[1]", "[1]"), ("any", "hola", r#""hola""#), ("n", "3", "3"), ("n", "True", r#""True""#),
            ("one", "1", r#""1""#), ("either", "1", "1"), ("either", "1.5", r#""1.5""#), ("other", "1", "1"),
        ] {
            assert_eq!(run(&call(key, value)), [format!(":f{{\"{key}\":{want}}}")], "{key} {value}");
        }
        for (value, want) in [
            ("'a\\'b \"c\" \\\\ \\n \\d\n'", r#""a'b \"c\" \\ \n \\d\n""#), (r#""it's \u00f1""#, "\"it's ñ\""), ("True", "true"), ("None", "null"),
            ("false", "false"), ("-1.5", "-1.5"), ("['x', 2, {'k': []}]", r#"["x",2,{"k":[]}]"#), ("{}", "{}"), ("'),]'", r#""),]""#),
        ] {
            let text = format!("<|tool_call_start|>[f(a={value}), f()]<|tool_call_end|>");
            assert_eq!(run(&text), [format!(":f{{\"a\":{want}}}"), ":f{}".into()], "{value}");
        }
        let deeper = format!("<|tool_call_start|>[f(a={}1{})]<|tool_call_end|>", "[".repeat(100), "]".repeat(100));
        let deep = format!("<|tool_call>call:f{{a:{}1{}}}<tool_call|>", "[".repeat(100), "]".repeat(100));
        for text in [
            "<tool_call>f x</tool_call>", "<tool_call>\n<function=g>\n</function>\n</tool_call>", "[TOOL_CALLS]f[ARGS][1]", "[TOOL_CALLS]f{}",
            "<|tool_call>call:f{a:x}<tool_call|>", "<|tool_call>call:f{a:1", "<|tool_call>call:f{a:1,}<tool_call|> b:1}", "<minimax:tool_call></minimax:tool_call>", "<minimax:tool_call>f",
            "<|tool_calls_section_begin|><|tool_call_begin|>functions.f:0<|tool_call_argument_begin|>{\"a\": }<|tool_call_end|>", &deep,
            r#"{"name": "f", "description": "d", "parameters": {"type": "object"}}"#, &deeper,
            "<|tool_call_start|>[]<|tool_call_end|>", "<|tool_call_start|>[f(1)]<|tool_call_end|>", "<|tool_call_start|>[f(a=b)]<|tool_call_end|>",
            "<|tool_call_start|>[g()]<|tool_call_end|>", "<|tool_call_start|>[f(a='x", "<|tool_call_start|>[f({1: 2}=3)]<|tool_call_end|>",
        ] {
            assert_eq!(run(text), [format!("={text}")]);
        }
    }
}
