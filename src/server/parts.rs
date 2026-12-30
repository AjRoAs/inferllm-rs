//! What a text has inside: thinking, answer and calls to tools, for the APIs that give them apart.

use super::*;

/// Those that the model can call, and whether it can call only one.
pub(super) type Tools<'a> = (&'a [ToolDef], bool);

#[derive(PartialEq)]
enum Stage {
    Start,
    Thinking,
    Answer,
}

/// Separates what a model thinks, between `<think>` and `</think>`, from its answer, while they come.
pub(super) struct Parts {
    tools: bool,
    stage: Stage,
    /// Holds what may be the start of the end of the thinking, or of a call to a tool.
    gate: TextStream,
    /// How much of the text has gone through `gate`.
    read: usize,
    /// Where the answer starts.
    pub answer: usize,
    /// How much of it has come out.
    sent: usize,
    /// Whether only blanks have come of this part, which do not count.
    blank: bool,
}

impl Parts {
    /// `open`: the prompt ends in `<think>`.
    fn new(open: bool, tools: bool) -> Parts {
        let stage = if open { Stage::Thinking } else { Stage::Start };
        Parts { tools, stage, gate: TextStream::new(vec!["</think>".into()]), read: 0, answer: 0, sent: 0, blank: true }
    }

    fn start_answer(&mut self, at: usize, blank: bool) {
        let marks = if self.tools { vec!["<tool_call>".into(), "[TOOL_CALLS]".into()] } else { Vec::new() };
        (self.stage, self.gate) = (Stage::Answer, TextStream::new(marks));
        (self.read, self.answer, self.blank) = (at, at, blank);
    }

    /// What is new in `text`, which has all that came: thinking and answer. Keeps the calls to tools, and at the
    /// `end` what is left of the answer is after `sent`.
    pub fn take(&mut self, text: &str, end: bool) -> (String, String) {
        let (mut thinking, mut answer) = (String::new(), String::new());
        if self.stage == Stage::Start {
            let start = text.trim_start();
            if let Some(rest) = start.strip_prefix("<think>") {
                (self.stage, self.read) = (Stage::Thinking, text.len() - rest.len());
            } else if !end && "<think>".starts_with(start) {
                return (thinking, answer);
            } else {
                self.start_answer(0, false);
            }
        }
        if self.stage == Stage::Thinking {
            thinking = self.gate.push(&text.as_bytes()[self.read..]);
            self.read = text.len();
            if end {
                thinking += &self.gate.finish();
                self.answer = text.len();
            }
            if self.blank {
                thinking = thinking.trim_start().to_string();
                self.blank = thinking.is_empty();
            }
            if self.gate.stopped() {
                let mark = "</think>";
                self.start_answer(text.find(mark).expect("it has come") + mark.len(), true);
            }
        }
        if self.stage == Stage::Answer {
            let rest = text[self.answer..].trim_start();
            if self.blank {
                self.answer = text.len() - rest.len();
                self.read = self.answer;
                self.blank = rest.is_empty();
            }
            // It may be a call without marks.
            if !(self.tools && (rest.is_empty() || rest.starts_with(['{', '[']))) {
                answer = self.gate.push(&text.as_bytes()[self.read..]);
                self.read = text.len();
                self.sent += answer.len();
            }
        }
        (thinking, answer)
    }

    /// Whether the answer has started.
    pub fn answering(&self) -> bool {
        self.stage == Stage::Answer
    }

    /// What is left to say of a whole text after the last [`Parts::take`], and the calls to tools.
    pub fn rest(&self, text: &str, tools: Option<Tools>) -> (String, Vec<(String, Json)>) {
        let answer = &text[self.answer..];
        let (all, calls) = called(answer, tools);
        // The text around some calls has no blanks at its ends.
        let sent = if calls.is_empty() { &answer[..self.sent] } else { answer[..self.sent].trim() };
        (all.strip_prefix(sent).unwrap_or(&all).to_string(), calls)
    }
}

/// The same for OpenAI's conversations, whose answers have the thinking inside as the model wrote it.
pub(super) struct Mixed {
    parts: Parts,
    /// How much of the text has come out.
    told: usize,
}

impl Mixed {
    /// What is new in `text`, which has all that came, and at the `end` the calls to tools, which do not come out before.
    pub fn take(&mut self, text: &str, end: bool, tools: Tools) -> (String, Vec<(String, Json)>) {
        self.parts.take(text, end);
        let known = match self.parts.stage {
            Stage::Start => 0,
            Stage::Thinking => text.len(),
            Stage::Answer => self.parts.answer + self.parts.sent,
        };
        let new = &text[self.told..known];
        self.told = known;
        if !end {
            return (new.to_string(), Vec::new());
        }
        let (rest, calls) = self.parts.rest(text, Some(tools));
        (format!("{new}{rest}"), calls)
    }
}

/// The text that is left and the calls to tools, with their arguments, of a whole answer.
pub(super) fn called(answer: &str, tools: Option<Tools>) -> (String, Vec<(String, Json)>) {
    let all = || (answer.to_string(), Vec::new());
    let Some((defs, one)) = tools else { return all() };
    let (text, calls) = parse_tool_calls(answer, defs);
    let read = |(name, args): (String, String)| {
        Some((name, serde_json::from_str::<Json>(&args).ok().filter(Json::is_object)?))
    };
    // Calls that cannot be read are text.
    match calls.into_iter().map(read).collect::<Option<Vec<_>>>() {
        Some(mut calls) if !calls.is_empty() => {
            calls.truncate(if one { 1 } else { usize::MAX });
            (text.unwrap_or_default(), calls)
        }
        _ => all(),
    }
}

/// An event of a stream.
pub(super) fn line(event: Json) -> String {
    format!("event: {}\ndata: {event}\n\n", event["type"].as_str().unwrap_or_default())
}

impl Server<'_> {
    pub(super) fn mixed_parts(&self, ask: &Ask) -> Mixed {
        Mixed { parts: self.parts(ask), told: 0 }
    }

    /// For the text that comes after the prompt of `ask`.
    pub(super) fn parts(&self, ask: &Ask) -> Parts {
        let prompt = &ask.prompts[0];
        let tail = self.tokenizer.decode(&prompt[prompt.len().saturating_sub(8)..], true);
        // A grammar does not let the model go on thinking.
        let open = ask.grammar.is_none() && tail.trim_end().ends_with("<think>");
        Parts::new(open, ask.tool_choice != ToolChoice::None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Cut anywhere, the parts are those of the whole text, and no mark comes out.
    #[test]
    fn parts_of_a_text() {
        let defs = [ToolDef { name: "f".into(), parameters: json!({"type": "object"}) }];
        let call = r#"<tool_call>{"name": "f", "arguments": {"ñ": 1}}</tool_call>"#;
        let cases = [
            ("hola < ñ", false, false, "", "hola < ñ", 0),
            (" <think>\n a</b ñ</think>\n\nsí", false, false, "a</b ñ", "sí", 0),
            ("a</think>b", true, false, "a", "b", 0),
            ("<think>\n\n</think>\n\nb", false, false, "", "b", 0),
            ("<think>a", false, true, "a", "", 0),
            ("a <tool_c b", false, true, "", "a <tool_c b", 0),
            (&format!("<think>x</think> voy {call}\n{call} ya"), false, true, "x", "voy \n ya", 2),
            (r#"{"name": "f", "arguments": {}}"#, false, true, "", "", 1),
            (r#"{"name": "g"} no"#, false, true, "", r#"{"name": "g"} no"#, 0),
            // Arguments that are not an object.
            (r#"<tool_call>{"name": "f", "arguments": "x"}</tool_call>"#, false, true, "", r#"<tool_call>{"name": "f", "arguments": "x"}</tool_call>"#, 0),
        ];
        for (text, open, tools, thought, said, calls) in cases {
            let tools = tools.then_some((&defs[..], false));
            for cut in (0..=text.len()).filter(|&i| text.is_char_boundary(i)) {
                let mut parts = Parts::new(open, tools.is_some());
                let (mut thinking, mut answer) = parts.take(&text[..cut], false);
                let (more, new) = parts.take(text, true);
                thinking += &more;
                answer += &new;
                let (all, found) = called(&text[parts.answer..], tools);
                assert_eq!((thinking.as_str(), all.as_str(), found.len()), (thought, said, calls), "{text} at {cut}");
                assert!(all.starts_with(answer.trim()) && !answer.contains("<tool_call>"), "{text} at {cut}: {answer}");
                assert_eq!(answer, text[parts.answer..][..parts.sent]);
                // With the thinking inside, it is the text without the calls, also in three pieces.
                let Some(tools) = tools else { continue };
                let mut mixed = Mixed { parts: Parts::new(open, true), told: 0 };
                let half = (0..=cut / 2).rfind(|&i| text.is_char_boundary(i)).unwrap();
                let first = [half, cut].map(|to| mixed.take(&text[..to], false, tools).0).concat();
                let (last, found) = mixed.take(text, true, tools);
                let got = first + &last;
                assert_eq!(found.len(), calls, "{text} at {cut}");
                if calls == 0 {
                    assert_eq!(got, text, "at {cut}");
                } else {
                    let want = format!("{}{said}", &text[..parts.answer]);
                    let packed = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ");
                    assert_eq!(packed(&got), packed(&want), "{text} at {cut}");
                }
            }
        }
    }
}
