//! What a text has inside: thinking, answer and calls to tools, for the APIs that give them apart.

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
}

const TOOL_CALL: &str = "<tool_call>";
const TOOL_CALLS: &str = "[TOOL_CALLS]";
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

/// Separates what a model thinks, between `<think>` and `</think>`, its answer and the calls to tools, while they come.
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
    /// `open`: the prompt ends in `<think>`.
    fn new(open: bool, tools: Option<Tools<'a>>, forced: bool, live: bool) -> Parts<'a> {
        Parts {
            tools,
            forced,
            live,
            stage: if open { Stage::Thinking } else { Stage::Start },
            gate: TextStream::new(vec!["</think>".into()]),
            read: 0,
            answer: 0,
            blank: true,
            bare: tools.is_some(),
            block: None,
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
        let marks = if self.tools.is_some() { vec![TOOL_CALL.into(), TOOL_CALLS.into()] } else { Vec::new() };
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
            if let Some(rest) = start.strip_prefix("<think>") {
                (self.stage, self.read) = (Stage::Thinking, text.len() - rest.len());
            } else if !end && "<think>".starts_with(start) {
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
                let mark = "</think>";
                self.start_answer(text.find(mark).expect("it has come") + mark.len(), true);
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
        std::mem::take(&mut self.out)
    }

    /// Whether the answer has started.
    pub fn answering(&self) -> bool {
        self.stage == Stage::Answer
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
        let mark = if word == TOOL_CALL { TOOL_CALL } else { TOOL_CALLS };
        // Nothing of the text before `read` had the whole mark: the first one that ends after it is this.
        let from = (self.read + 1).saturating_sub(mark.len()).max(self.answer);
        let from = (0..=from).rfind(|&i| text.is_char_boundary(i)).unwrap_or(0);
        let start = from + text[from..].find(mark).expect("it has come");
        self.block = Some(Block::new(Some(mark), start, start + mark.len()));
        true
    }

    /// Goes on with what may be calls, as [`Parts::advance`].
    fn calls_in(&mut self, mut block: Block, text: &str, end: bool) -> bool {
        if !block.whole && !self.walk(&mut block, text, end) {
            return self.as_text(block);
        }
        if !block.whole {
            if !end {
                self.block = Some(block);
                return false;
            }
            // A list cut after some call, or a call cut after its arguments.
            self.broken |= block.any;
            return !block.any && self.as_text(block);
        }
        if !block.any && block.found.is_empty() {
            return self.as_text(block);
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
            return self.as_text(block);
        }
        self.go_on(if rest.starts_with(close) && !close.is_empty() { text.len() - rest.len() + close.len() } else { block.at });
        true
    }

    /// What looked like a call is not: its mark is text, and what follows may have others.
    fn as_text(&mut self, block: Block) -> bool {
        let mark = block.mark.unwrap_or_default();
        self.say(mark);
        self.go_on(block.start + mark.len());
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

/// The name of the tool, if `head` is all that a call has before the value of its arguments.
fn before_arguments(head: &str, defs: &[ToolDef]) -> Option<String> {
    head.trim_end().strip_suffix(':')?.trim_end().strip_suffix("\"arguments\"")?;
    let call = serde_json::from_str::<Json>(&format!("{head}null}}")).ok()?;
    let name = call["name"].as_str().filter(|name| defs.iter().any(|t| t.name == *name))?;
    Some(name.to_string())
}

/// The tool that a whole object calls, with its arguments.
fn extract_call(v: &Json, defs: &[ToolDef]) -> Option<(String, Json)> {
    let name = v.get("name")?.as_str().filter(|name| defs.iter().any(|t| t.name == *name))?;
    let input = match v.get("arguments") {
        None | Some(Json::Null) => json!({}),
        Some(Json::String(s)) => serde_json::from_str(s).ok()?,
        Some(other) => other.clone(),
    };
    input.is_object().then(|| (name.to_string(), input))
}

/// The same for OpenAI's conversations, whose answers have the thinking inside as the model wrote it.
pub(super) struct Mixed<'a> {
    parts: Parts<'a>,
    /// How much of the text before the answer has come out.
    told: usize,
}

impl Mixed<'_> {
    /// As [`Parts::take`], without [`Piece::Thinking`].
    pub fn take(&mut self, text: &str, end: bool) -> Vec<Piece> {
        let mut pieces = self.parts.take(text, end);
        pieces.retain(|piece| !matches!(piece, Piece::Thinking(_)));
        let known = match self.parts.stage {
            Stage::Start => 0,
            Stage::Thinking => text.len(),
            Stage::Answer => self.parts.answer,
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
        Mixed { parts: self.parts(ask, false), told: 0 }
    }

    /// For the text that comes after the prompt of `ask`. `one`: no more than a call to a tool.
    pub(super) fn parts<'a>(&self, ask: &'a Ask, one: bool) -> Parts<'a> {
        let prompt = &ask.prompts[0];
        let tail = self.tokenizer.decode(&prompt[prompt.len().saturating_sub(8)..], true);
        // A grammar does not let the model go on thinking, unless it waits.
        let open = ask.grammar.as_ref().is_none_or(Grammar::is_lazy) && tail.trim_end().ends_with("<think>");
        let tools = (ask.tool_choice != ToolChoice::None).then_some((&ask.tools[..], one));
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
                        let of = || Parts::new(open, tools, forced, live);
                        let mut parts = of();
                        let mut all: Vec<_> = steps.iter().flat_map(|&to| parts.take(&text[..to], false)).collect();
                        all.extend(parts.take(&text, true));
                        assert_eq!(joined(all), want, "{text} at {cut}");
                        assert_eq!(parts.called(), calls, "{text} at {cut}");
                        // With the thinking inside, it is the text without the calls.
                        let mut mixed = Mixed { parts: of(), told: 0 };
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
            let mut parts = Parts::new(false, Some((&defs[..], one)), false, live);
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
}
