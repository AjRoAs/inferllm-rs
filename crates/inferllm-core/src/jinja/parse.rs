//! From the text of a template to its tree. Whitespace follows `trim_blocks` and `lstrip_blocks`,
//! which transformers turns on.

use super::value::Value;
use super::{Fail, fail};
use std::sync::Arc;

/// Deepest nesting of expressions and of blocks. The tree is walked by recursion.
const MAX_DEPTH: usize = 200;

pub enum Literal {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(Arc<str>),
}

impl Literal {
    pub fn value(&self) -> Value {
        match self {
            Literal::None => Value::None,
            Literal::Bool(b) => Value::Bool(*b),
            Literal::Int(i) => Value::Int(*i),
            Literal::Float(f) => Value::Float(*f),
            Literal::Str(s) => Value::Str(s.clone()),
        }
    }
}

pub struct Expr {
    pub node: Node,
    depth: usize,
}

pub enum Node {
    Literal(Literal),
    Name(String),
    List(Vec<Expr>),
    Tuple(Vec<Expr>),
    Dict(Vec<(Expr, Expr)>),
    Attribute(Box<Expr>, String),
    Item(Box<Expr>, Box<Expr>),
    Slice(Box<Expr>, [Option<Box<Expr>>; 3]),
    Call(Box<Expr>, Args),
    Filter(Box<Expr>, String, Args),
    Test {
        value: Box<Expr>,
        name: String,
        args: Args,
        negated: bool,
    },
    Not(Box<Expr>),
    Negative(Box<Expr>),
    /// One of `+ - * / // % ** ~`.
    Math(&'static str, Box<Expr>, Box<Expr>),
    /// `a < b <= c`: every operator is one of `== != < <= > >= in`, or `not in`.
    Compare(Box<Expr>, Vec<(&'static str, Expr)>),
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
    /// `value if test else other`.
    If {
        test: Box<Expr>,
        value: Box<Expr>,
        other: Option<Box<Expr>>,
    },
}

#[derive(Default)]
pub struct Args {
    pub plain: Vec<Expr>,
    pub named: Vec<(String, Expr)>,
}

impl Args {
    fn depth(&self) -> usize {
        let all = self.plain.iter().chain(self.named.iter().map(|(_, e)| e));
        all.map(|e| e.depth).max().unwrap_or(0)
    }
}

pub enum Target {
    Name(String),
    Attribute(String, String),
    Tuple(Vec<Target>),
}

pub struct Stmt {
    pub line: usize,
    pub node: Block,
}

pub enum Block {
    Text(String),
    Print(Expr),
    If(Vec<(Expr, Vec<Stmt>)>, Vec<Stmt>),
    For(For),
    Set(Target, Expr),
    Capture(Target, Vec<Stmt>),
    Macro(Macro),
    /// A call, and its body, which the macro calls as `caller`.
    Call(Expr, Args, Macro),
    /// The filters apply to the variable [`FILTERED`], which holds the text of the block.
    Filter(Expr, Vec<Stmt>),
    Group(Vec<Stmt>),
    Break,
    Continue,
}

pub struct For {
    pub target: Target,
    pub list: Expr,
    pub only: Option<Expr>,
    pub body: Vec<Stmt>,
    pub empty: Vec<Stmt>,
    /// `loop(list)` runs the body again.
    pub recursive: bool,
}

pub struct Macro {
    pub name: String,
    pub params: Vec<(String, Option<Expr>)>,
    pub body: Vec<Stmt>,
    /// The body names `caller`: only then does Jinja2 give it one.
    pub calls: bool,
}

/// No template can write this name.
pub const FILTERED: &str = " filtered";

#[derive(Clone, Debug, PartialEq)]
enum Token {
    Text(String),
    /// `{{`, `}}`, `{%` or `%}`.
    Mark(&'static str),
    Name(String),
    Str(String),
    Int(i64),
    Float(f64),
    Symbol(&'static str),
}

const SYMBOLS: [&str; 26] = [
    "**", "//", "==", "!=", "<=", ">=", "+", "-", "*", "/", "%", "~", "<", ">", "=", "(", ")", "[",
    "]", "{", "}", ",", ":", ".", "|", ";",
];

struct Lexer<'a> {
    source: &'a str,
    at: usize,
    tokens: Vec<(Token, usize)>,
}

impl<'a> Lexer<'a> {
    fn rest(&self) -> &'a str {
        &self.source[self.at..]
    }

    fn run(mut self) -> Result<Vec<(Token, usize)>, Fail> {
        // Lines are counted as the text goes by: counting from the start each time is quadratic.
        let (mut line, mut counted) = (1, 0);
        let mut line_start = true;
        while !self.rest().is_empty() {
            line += self.source[counted..self.at].matches('\n').count();
            counted = self.at;
            let rest = self.rest();
            let marks = ["{{", "{%", "{#"].map(|m| (m, m.as_bytes()[1]));
            // One pass: looking for each mark apart is quadratic when one of them is missing.
            let next = rest.match_indices('{').find_map(|(i, _)| {
                let second = rest.as_bytes().get(i + 1)?;
                let mark = marks.iter().find(|(_, b)| b == second)?;
                Some((i, mark.0))
            });
            let Some((len, mark)) = next else {
                self.tokens.push((Token::Text(rest.into()), line));
                break;
            };
            let control = rest[len + 2..].chars().next();
            let mut text = &rest[..len];
            if control == Some('-') {
                text = text.trim_end();
            } else if mark != "{{" && control != Some('+') {
                // Spaces between the start of the line and a block.
                let from = text.rfind('\n').map_or(0, |i| i + 1);
                let blank = text[from..].chars().all(|c| c != '\n' && c.is_whitespace());
                if blank && (from > 0 || line_start) {
                    text = &text[..from];
                }
            }
            if !text.is_empty() {
                self.tokens.push((Token::Text(text.into()), line));
            }
            line += self.source[counted..self.at + len].matches('\n').count();
            counted = self.at + len;
            self.at += len + 2;
            if matches!(control, Some('-' | '+')) {
                self.at += 1;
            }
            if mark == "{#" {
                let Some(end) = self.rest().find("#}") else {
                    return fail(format!("line {line}: comment without an end"));
                };
                let strip = self.rest()[..end].chars().next_back();
                self.at += end + 2;
                line_start = self.after(strip, true);
                continue;
            }
            self.tokens.push((Token::Mark(mark), line));
            let close = if mark == "{{" { "}}" } else { "%}" };
            line_start = self.expression(close, line)?;
        }
        Ok(self.tokens)
    }

    /// Skips the whitespace that a closing mark takes with it; whether a line starts after it.
    fn after(&mut self, control: Option<char>, block: bool) -> bool {
        let start = self.at;
        let rest = self.rest();
        if control == Some('-') {
            self.at += rest.len() - rest.trim_start().len();
        } else if block && control != Some('+') && rest.starts_with('\n') {
            self.at += 1;
        }
        self.source[start..self.at].ends_with('\n')
    }

    /// The tokens up to `close`.
    fn expression(&mut self, close: &'static str, line: usize) -> Result<bool, Fail> {
        let mut open = 0usize;
        loop {
            let rest = self.rest();
            let blank = rest.len() - rest.trim_start().len();
            if blank > 0 {
                self.at += blank;
                continue;
            }
            let Some(c) = rest.chars().next() else {
                return fail(format!("line {line}: tag without an end"));
            };
            // Inside brackets `}}` closes two dictionaries.
            if open == 0 {
                let control = (matches!(c, '-' | '+') && rest[1..].starts_with(close)).then_some(c);
                if control.is_some() || rest.starts_with(close) {
                    self.at += close.len() + control.is_some() as usize;
                    self.tokens.push((Token::Mark(close), line));
                    return Ok(self.after(control, close == "%}"));
                }
            }
            let token = if c == '"' || c == '\'' {
                self.string(c, line)?
            } else if c.is_ascii_digit() {
                self.number()?
            } else if c == '_' || c.is_alphabetic() {
                let end = rest.find(|c: char| c != '_' && !c.is_alphanumeric());
                let name = &rest[..end.unwrap_or(rest.len())];
                self.at += name.len();
                Token::Name(name.into())
            } else {
                let Some(s) = SYMBOLS.iter().find(|s| rest.starts_with(**s)) else {
                    return fail(format!("line {line}: unexpected {c:?}"));
                };
                match *s {
                    "(" | "[" | "{" => open += 1,
                    ")" | "]" | "}" => open = open.saturating_sub(1),
                    _ => {}
                }
                self.at += s.len();
                Token::Symbol(s)
            };
            self.tokens.push((token, line));
        }
    }

    fn string(&mut self, quote: char, line: usize) -> Result<Token, Fail> {
        let mut chars = self.rest()[1..].char_indices();
        let mut out = String::new();
        while let Some((i, c)) = chars.next() {
            if c == quote {
                self.at += i + 2;
                return Ok(Token::Str(out));
            }
            if c != '\\' {
                out.push(c);
                continue;
            }
            let Some((_, e)) = chars.next() else { break };
            let mut hex = |n: usize| {
                let digits: String = chars.by_ref().take(n).map(|(_, c)| c).collect();
                let code = u32::from_str_radix(&digits, 16).ok();
                let c = code.filter(|_| digits.len() == n).and_then(char::from_u32);
                c.map_or_else(|| fail(format!("line {line}: bad escape in a string")), Ok)
            };
            match e {
                'n' => out.push('\n'),
                't' => out.push('\t'),
                'r' => out.push('\r'),
                'b' => out.push('\u{8}'),
                'f' => out.push('\u{c}'),
                'v' => out.push('\u{b}'),
                'a' => out.push('\u{7}'),
                '0' => out.push('\0'),
                '\n' => {}
                '\\' | '\'' | '"' => out.push(e),
                'x' => out.push(hex(2)?),
                'u' => out.push(hex(4)?),
                'U' => out.push(hex(8)?),
                // Python keeps the others as they are.
                e => out.extend(['\\', e]),
            }
        }
        fail(format!("line {line}: string without an end"))
    }

    fn number(&mut self) -> Result<Token, Fail> {
        let rest = self.rest();
        let digits = |s: &str| {
            let end = s.find(|c: char| !c.is_ascii_digit() && c != '_');
            end.unwrap_or(s.len())
        };
        let mut len = digits(rest);
        let mut float = false;
        if rest[len..].starts_with('.') && rest[len + 1..].starts_with(|c: char| c.is_ascii_digit())
        {
            len += 1 + digits(&rest[len + 1..]);
            float = true;
        }
        if rest[len..].starts_with(['e', 'E']) {
            let sign = rest[len + 1..].starts_with(['+', '-']) as usize;
            let n = digits(&rest[len + 1 + sign..]);
            if n > 0 {
                len += 1 + sign + n;
                float = true;
            }
        }
        let text = rest[..len].replace('_', "");
        let token = if float {
            text.parse().ok().map(Token::Float)
        } else {
            text.parse().ok().map(Token::Int)
        };
        self.at += len;
        token.map_or_else(|| fail(format!("number {text} out of range")), Ok)
    }
}

pub struct Parser {
    tokens: Vec<(Token, usize)>,
    at: usize,
    depth: usize,
    /// `caller` was named since this was last cleared.
    caller: bool,
}

/// Reads a template.
pub fn parse(source: &str) -> Result<Vec<Stmt>, Fail> {
    let source = source.replace("\r\n", "\n");
    // One line break at the very end does not count.
    let source = source.strip_suffix('\n').unwrap_or(&source);
    let lexer = Lexer {
        source,
        at: 0,
        tokens: Vec::new(),
    };
    let mut p = Parser {
        tokens: lexer.run()?,
        at: 0,
        depth: 0,
        caller: false,
    };
    let body = p.body(&[]);
    body.map_err(|e| e.at_line(p.line()))
}

fn expr(node: Node) -> Result<Expr, Fail> {
    let most = |all: &[Expr]| all.iter().map(|e| e.depth).max().unwrap_or(0);
    let below = match &node {
        Node::Literal(_) | Node::Name(_) => 0,
        Node::List(all) | Node::Tuple(all) => most(all),
        Node::Dict(all) => {
            let each = all.iter().map(|(k, v)| k.depth.max(v.depth));
            each.max().unwrap_or(0)
        }
        Node::Attribute(a, _) | Node::Not(a) | Node::Negative(a) => a.depth,
        Node::Item(a, b) | Node::Math(_, a, b) | Node::And(a, b) | Node::Or(a, b) => {
            a.depth.max(b.depth)
        }
        Node::Slice(a, parts) => {
            let parts = parts.iter().flatten().map(|e| e.depth);
            parts.max().unwrap_or(0).max(a.depth)
        }
        Node::Call(a, args) | Node::Filter(a, _, args) => a.depth.max(args.depth()),
        Node::Test { value, args, .. } => value.depth.max(args.depth()),
        Node::Compare(a, all) => {
            let each = all.iter().map(|(_, e)| e.depth);
            each.max().unwrap_or(0).max(a.depth)
        }
        Node::If { test, value, other } => {
            let other = other.as_ref().map_or(0, |e| e.depth);
            test.depth.max(value.depth).max(other)
        }
    };
    if below >= MAX_DEPTH {
        return fail("expression too long or nested too deep");
    }
    Ok(Expr {
        node,
        depth: below + 1,
    })
}

type Parsed = Result<Expr, Fail>;

impl Parser {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.at).map(|t| &t.0)
    }

    fn line(&self) -> usize {
        let at = self.at.min(self.tokens.len().saturating_sub(1));
        self.tokens.get(at).map_or(1, |t| t.1)
    }

    fn next(&mut self) -> Option<Token> {
        let t = self.tokens.get(self.at)?.0.clone();
        self.at += 1;
        Some(t)
    }

    /// Takes the next token if it is this symbol or mark.
    fn take(&mut self, s: &str) -> bool {
        let yes = matches!(self.peek(), Some(Token::Symbol(t) | Token::Mark(t)) if *t == s);
        self.at += yes as usize;
        yes
    }

    fn is_word(&self, w: &str) -> bool {
        matches!(self.peek(), Some(Token::Name(n)) if n == w)
    }

    fn take_word(&mut self, w: &str) -> bool {
        let yes = self.is_word(w);
        self.at += yes as usize;
        yes
    }

    fn unexpected<T>(&self, wanted: &str) -> Result<T, Fail> {
        let found = match self.peek() {
            None => "the end".into(),
            Some(Token::Text(_)) => "text".into(),
            Some(Token::Mark(s) | Token::Symbol(s)) => format!("{s:?}"),
            Some(Token::Name(n)) => format!("{n:?}"),
            Some(_) => "a constant".into(),
        };
        fail(format!("expected {wanted}, found {found}"))
    }

    fn want(&mut self, s: &str) -> Result<(), Fail> {
        if self.take(s) {
            Ok(())
        } else {
            self.unexpected(&format!("{s:?}"))
        }
    }

    fn name(&mut self) -> Result<String, Fail> {
        match self.peek() {
            Some(Token::Name(n)) => {
                let n = n.clone();
                self.at += 1;
                Ok(n)
            }
            _ => self.unexpected("a name"),
        }
    }

    /// Blocks up to a tag named in `ends`, which is left with its name as the next token.
    fn body(&mut self, ends: &[&str]) -> Result<Vec<Stmt>, Fail> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return fail("blocks nested too deep");
        }
        let mut out = Vec::new();
        loop {
            let line = self.line();
            let node = match self.next() {
                None if ends.is_empty() => break,
                None => return fail(format!("missing {}", ends.join(" or "))),
                Some(Token::Text(t)) => Block::Text(t),
                Some(Token::Mark("{{")) => {
                    let e = self.tuple()?;
                    self.want("}}")?;
                    Block::Print(e)
                }
                Some(_) => {
                    if matches!(self.peek(), Some(Token::Name(n)) if ends.contains(&n.as_str())) {
                        break;
                    }
                    self.tag()?
                }
            };
            out.push(Stmt { line, node });
        }
        self.depth -= 1;
        Ok(out)
    }

    /// The end of a block: its tag has no more words, except for the name of a macro.
    fn end(&mut self) -> Result<(), Fail> {
        self.name()?;
        if matches!(self.peek(), Some(Token::Name(_))) {
            self.at += 1;
        }
        self.want("%}")
    }

    fn tag(&mut self) -> Result<Block, Fail> {
        let tag = self.name()?;
        Ok(match tag.as_str() {
            "if" => {
                let mut arms = Vec::new();
                loop {
                    let test = self.tuple()?;
                    self.want("%}")?;
                    arms.push((test, self.body(&["elif", "else", "endif"])?));
                    if !self.take_word("elif") {
                        break;
                    }
                }
                let mut other = Vec::new();
                if self.take_word("else") {
                    self.want("%}")?;
                    other = self.body(&["endif"])?;
                }
                self.end()?;
                Block::If(arms, other)
            }
            "for" => {
                let target = self.target()?;
                if !self.take_word("in") {
                    return self.unexpected("\"in\"");
                }
                // The `if` after the list belongs to the loop.
                let first = self.or()?;
                let list = self.rest_of_tuple(first, Parser::or)?;
                let only = self.take_word("if").then(|| self.expression());
                let only = only.transpose()?;
                let recursive = self.take_word("recursive");
                self.want("%}")?;
                let body = self.body(&["else", "endfor"])?;
                let mut empty = Vec::new();
                if self.take_word("else") {
                    self.want("%}")?;
                    empty = self.body(&["endfor"])?;
                }
                self.end()?;
                Block::For(For {
                    target,
                    list,
                    only,
                    body,
                    empty,
                    recursive,
                })
            }
            "set" => {
                let target = self.target()?;
                if self.take("=") {
                    let value = self.tuple()?;
                    self.want("%}")?;
                    Block::Set(target, value)
                } else {
                    self.want("%}")?;
                    let body = self.body(&["endset"])?;
                    self.end()?;
                    Block::Capture(target, body)
                }
            }
            "macro" => {
                let name = self.name()?;
                self.want("(")?;
                let params = self.params()?;
                self.want("%}")?;
                Block::Macro(self.macro_body(name, params, "endmacro")?)
            }
            "call" => {
                let params = self.take("(").then(|| self.params()).transpose()?;
                let call = self.expression()?;
                self.want("%}")?;
                let Node::Call(f, args) = call.node else {
                    return fail("a \"call\" block needs a call");
                };
                let body = self.macro_body("caller".into(), params.unwrap_or_default(), "endcall")?;
                Block::Call(*f, args, body)
            }
            "filter" => {
                let start = expr(Node::Name(FILTERED.into()))?;
                let first = self.filter(start)?;
                let chain = self.filters(first)?;
                self.want("%}")?;
                let body = self.body(&["endfilter"])?;
                self.end()?;
                Block::Filter(chain, body)
            }
            // Marks what the assistant wrote, for training: it prints its contents.
            "generation" => {
                self.want("%}")?;
                let body = self.body(&["endgeneration"])?;
                self.end()?;
                Block::Group(body)
            }
            "break" | "continue" => {
                self.want("%}")?;
                if tag == "break" {
                    Block::Break
                } else {
                    Block::Continue
                }
            }
            "include" | "import" | "from" | "extends" => {
                return fail(format!("tag {tag:?} names another template, and a model has only this one"));
            }
            other => return fail(format!("tag {other:?} is not supported")),
        })
    }

    /// The parameters of a macro, after the opening bracket.
    fn params(&mut self) -> Result<Vec<(String, Option<Expr>)>, Fail> {
        let mut params = Vec::new();
        while !self.take(")") {
            let param = self.name()?;
            let default = self.take("=").then(|| self.expression()).transpose()?;
            params.push((param, default));
            if !self.take(",") {
                self.want(")")?;
                break;
            }
        }
        Ok(params)
    }

    fn macro_body(&mut self, name: String, params: Vec<(String, Option<Expr>)>, end: &str) -> Result<Macro, Fail> {
        let outside = std::mem::take(&mut self.caller);
        let body = self.body(&[end])?;
        self.end()?;
        let calls = self.caller;
        self.caller |= outside;
        Ok(Macro { name, params, body, calls })
    }

    /// The left side of `set` and `for`.
    fn target(&mut self) -> Result<Target, Fail> {
        let mut all = vec![self.one_target()?];
        let mut tuple = false;
        while self.take(",") {
            tuple = true;
            if !matches!(self.peek(), Some(Token::Name(_) | Token::Symbol("(")))
                || self.is_word("in")
            {
                break;
            }
            all.push(self.one_target()?);
        }
        Ok(if tuple {
            Target::Tuple(all)
        } else {
            all.remove(0)
        })
    }

    fn one_target(&mut self) -> Result<Target, Fail> {
        if self.take("(") {
            self.depth += 1;
            if self.depth > MAX_DEPTH {
                return fail("names nested too deep");
            }
            let inner = self.target()?;
            self.depth -= 1;
            self.want(")")?;
            return Ok(match inner {
                Target::Tuple(all) => Target::Tuple(all),
                one => Target::Tuple(vec![one]),
            });
        }
        let name = self.name()?;
        Ok(if self.take(".") {
            Target::Attribute(name, self.name()?)
        } else {
            Target::Name(name)
        })
    }

    /// An expression, or several with commas between them.
    fn tuple(&mut self) -> Parsed {
        let first = self.expression()?;
        self.rest_of_tuple(first, Parser::expression)
    }

    fn rest_of_tuple(&mut self, first: Expr, each: fn(&mut Parser) -> Parsed) -> Parsed {
        if !self.take(",") {
            return Ok(first);
        }
        let mut all = vec![first];
        while !matches!(
            self.peek(),
            None | Some(Token::Mark(_) | Token::Symbol(")" | "]"))
        ) {
            all.push(each(self)?);
            if !self.take(",") {
                break;
            }
        }
        expr(Node::Tuple(all))
    }

    fn expression(&mut self) -> Parsed {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return fail("expression nested too deep");
        }
        let mut value = self.or()?;
        while self.take_word("if") {
            let test = Box::new(self.or()?);
            let other = self.take_word("else").then(|| self.expression());
            value = expr(Node::If {
                test,
                value: Box::new(value),
                other: other.transpose()?.map(Box::new),
            })?;
        }
        self.depth -= 1;
        Ok(value)
    }

    fn or(&mut self) -> Parsed {
        let mut a = self.and()?;
        while self.take_word("or") {
            a = expr(Node::Or(Box::new(a), Box::new(self.and()?)))?;
        }
        Ok(a)
    }

    fn and(&mut self) -> Parsed {
        let mut a = self.not()?;
        while self.take_word("and") {
            a = expr(Node::And(Box::new(a), Box::new(self.not()?)))?;
        }
        Ok(a)
    }

    fn not(&mut self) -> Parsed {
        let mut times = 0;
        while self.take_word("not") {
            times += 1;
        }
        let mut a = self.comparison()?;
        for _ in 0..times {
            a = expr(Node::Not(Box::new(a)))?;
        }
        Ok(a)
    }

    fn comparison(&mut self) -> Parsed {
        let first = self.math(0)?;
        let mut all = Vec::new();
        loop {
            let symbols = ["==", "!=", "<=", ">=", "<", ">"];
            let op = if let Some(s) = symbols.into_iter().find(|s| self.take(s)) {
                s
            } else if self.take_word("in") {
                "in"
            } else if self.is_word("not")
                && matches!(self.tokens.get(self.at + 1), Some((Token::Name(n), _)) if n == "in")
            {
                self.at += 2;
                "not in"
            } else {
                break;
            };
            all.push((op, self.math(0)?));
        }
        if all.is_empty() {
            return Ok(first);
        }
        expr(Node::Compare(Box::new(first), all))
    }

    /// The operators of two sides, from the loosest to the tightest.
    fn math(&mut self, level: usize) -> Parsed {
        const LEVELS: [&[&str]; 4] = [&["+", "-"], &["~"], &["*", "//", "/", "%"], &["**"]];
        let Some(ops) = LEVELS.get(level) else {
            return self.unary(true);
        };
        let mut a = self.math(level + 1)?;
        while let Some(op) = ops.iter().find(|s| self.take(s)) {
            a = expr(Node::Math(op, Box::new(a), Box::new(self.math(level + 1)?)))?;
        }
        Ok(a)
    }

    fn unary(&mut self, filters: bool) -> Parsed {
        let mut negative = 0;
        loop {
            if self.take("-") {
                negative += 1;
            } else if !self.take("+") {
                break;
            }
        }
        let first = self.primary()?;
        let mut a = self.postfix(first)?;
        for _ in 0..negative {
            a = expr(Node::Negative(Box::new(a)))?;
        }
        if filters { self.filters(a) } else { Ok(a) }
    }

    fn primary(&mut self) -> Parsed {
        let node = match self.next() {
            Some(Token::Name(n)) => match n.as_str() {
                "true" | "True" => Node::Literal(Literal::Bool(true)),
                "false" | "False" => Node::Literal(Literal::Bool(false)),
                "none" | "None" => Node::Literal(Literal::None),
                _ => {
                    self.caller |= n == "caller";
                    Node::Name(n)
                }
            },
            Some(Token::Int(i)) => Node::Literal(Literal::Int(i)),
            Some(Token::Float(f)) => Node::Literal(Literal::Float(f)),
            Some(Token::Str(mut s)) => {
                // Strings side by side are one.
                while let Some(Token::Str(more)) = self.peek() {
                    s.push_str(more);
                    self.at += 1;
                }
                Node::Literal(Literal::Str(s.into()))
            }
            Some(Token::Symbol("(")) => {
                if self.take(")") {
                    return expr(Node::Tuple(Vec::new()));
                }
                let inner = self.tuple()?;
                self.want(")")?;
                return Ok(inner);
            }
            Some(Token::Symbol("[")) => {
                let mut all = Vec::new();
                while !self.take("]") {
                    all.push(self.expression()?);
                    if !self.take(",") {
                        self.want("]")?;
                        break;
                    }
                }
                Node::List(all)
            }
            Some(Token::Symbol("{")) => {
                let mut all = Vec::new();
                while !self.take("}") {
                    let key = self.expression()?;
                    self.want(":")?;
                    all.push((key, self.expression()?));
                    if !self.take(",") {
                        self.want("}")?;
                        break;
                    }
                }
                Node::Dict(all)
            }
            _ => {
                self.at = self.at.saturating_sub(1);
                return self.unexpected("a value");
            }
        };
        expr(node)
    }

    fn postfix(&mut self, mut a: Expr) -> Parsed {
        loop {
            let node = if self.take(".") {
                match self.next() {
                    Some(Token::Name(n)) => Node::Attribute(Box::new(a), n),
                    Some(Token::Int(i)) => {
                        let index = expr(Node::Literal(Literal::Int(i)))?;
                        Node::Item(Box::new(a), Box::new(index))
                    }
                    _ => return self.unexpected("a name"),
                }
            } else if self.take("[") {
                let mut parts: [Option<Box<Expr>>; 3] = [None, None, None];
                let mut colons = 0;
                while !self.take("]") {
                    if self.take(":") {
                        colons += 1;
                        if colons > 2 {
                            return self.unexpected("\"]\"");
                        }
                    } else if parts[colons].is_none() {
                        parts[colons] = Some(Box::new(self.expression()?));
                    } else {
                        return self.unexpected("\"]\"");
                    }
                }
                match parts {
                    [Some(index), ..] if colons == 0 => Node::Item(Box::new(a), index),
                    _ if colons == 0 => return self.unexpected("an index"),
                    parts => Node::Slice(Box::new(a), parts),
                }
            } else if self.take("(") {
                Node::Call(Box::new(a), self.args()?)
            } else {
                return Ok(a);
            };
            a = expr(node)?;
        }
    }

    /// Arguments after the opening bracket.
    fn args(&mut self) -> Result<Args, Fail> {
        let mut args = Args::default();
        while !self.take(")") {
            let named = matches!(
                (self.peek(), self.tokens.get(self.at + 1)),
                (Some(Token::Name(_)), Some((Token::Symbol("="), _)))
            );
            if named {
                let name = self.name()?;
                self.want("=")?;
                args.named.push((name, self.expression()?));
            } else {
                args.plain.push(self.expression()?);
            }
            if !self.take(",") {
                self.want(")")?;
                break;
            }
        }
        Ok(args)
    }

    /// The filter whose name comes next, applied to `a`.
    fn filter(&mut self, a: Expr) -> Parsed {
        let name = self.name()?;
        let args = if self.take("(") {
            self.args()?
        } else {
            Args::default()
        };
        expr(Node::Filter(Box::new(a), name, args))
    }

    /// `| filter` and `is test`, as many as there are.
    fn filters(&mut self, mut a: Expr) -> Parsed {
        loop {
            if self.take("|") {
                a = self.filter(a)?;
            } else if self.take_word("is") {
                let negated = self.take_word("not");
                let name = self.name()?;
                let mut args = Args::default();
                if self.take("(") {
                    args = self.args()?;
                } else {
                    let one = match self.peek() {
                        Some(Token::Name(n)) => {
                            let not = ["else", "or", "and", "is", "if", "not", "in"];
                            !not.contains(&n.as_str())
                        }
                        Some(Token::Str(_) | Token::Int(_) | Token::Float(_)) => true,
                        Some(Token::Symbol(s)) => matches!(*s, "[" | "{"),
                        _ => false,
                    };
                    if one {
                        args.plain.push(self.unary(false)?);
                    }
                }
                a = expr(Node::Test {
                    value: Box::new(a),
                    name,
                    args,
                    negated,
                })?;
            } else {
                return Ok(a);
            }
        }
    }
}
