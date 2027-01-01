//! A small Jinja for chat templates, with Python's behaviour where templates depend on it.
//!
//! Templates come inside model files, so they are not trusted. They see only the variables they are
//! given: there is no way to name a file, another template or anything of the program. A render has
//! a budget that every step, every value made and every value walked is charged to before the work
//! is done, which bounds both its time and its memory; expressions, calls and values have a
//! maximum depth.
//!
//! It has what real templates use: `if`, `for`, `set`, `macro`, `call`, `filter`, `break`,
//! `continue`, namespaces and the filters, tests and methods of [`builtins`]. What names another
//! template (`include`, `import`, `extends`) is an error: a model has only one.

mod builtins;
mod parse;
mod value;

use parse::{Args, Block, Expr, For, Macro, Node, Stmt, Target};
use serde_json::{Map, Value as Json};
use std::cell::{Cell, RefCell};
use std::cmp::Ordering;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;
use value::{Loop, Value};

/// Longer templates are refused. The largest ones in use take around 120 KB.
const MAX_SOURCE: usize = 1 << 20;
/// What a render may spend besides 16 times what it is given. A unit is a step, a value or 32
/// bytes of text.
const BUDGET: u64 = 5_000_000;
/// Expressions, blocks and calls inside each other while rendering.
const MAX_NESTING: usize = 3000;
/// The recursion of [`MAX_NESTING`] levels fits, whatever thread asks for the render.
const STACK: usize = 64 << 20;

/// Why a template failed.
#[derive(Debug)]
pub struct Fail {
    message: String,
    line: Option<usize>,
}

impl Fail {
    /// Notes the line, unless a deeper one is known.
    fn at_line(mut self, line: usize) -> Fail {
        self.line.get_or_insert(line);
        self
    }
}

impl std::fmt::Display for Fail {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self.line {
            Some(line) => write!(f, "line {line}: {}", self.message),
            None => f.write_str(&self.message),
        }
    }
}

fn fail<T>(message: impl Into<String>) -> Result<T, Fail> {
    Err(Fail {
        message: message.into(),
        line: None,
    })
}

pub struct Jinja {
    body: Vec<Stmt>,
}

/// Runs `f` with room for deep recursion.
fn deep<T: Send>(f: impl FnOnce() -> Result<T, Fail> + Send) -> Result<T, Fail> {
    std::thread::scope(|s| {
        let thread = std::thread::Builder::new().stack_size(STACK);
        match thread.spawn_scoped(s, f) {
            Ok(t) => t.join().unwrap_or_else(|_| fail("internal error")),
            Err(e) => fail(format!("no thread: {e}")),
        }
    })
}

impl Jinja {
    pub fn new(source: &str) -> Result<Jinja, Fail> {
        if source.len() > MAX_SOURCE {
            return fail(format!("{} bytes long", source.len()));
        }
        let body = deep(|| parse::parse(source))?;
        Ok(Jinja { body })
    }

    pub fn render(&self, vars: &Map<String, Json>) -> Result<String, Fail> {
        deep(|| {
            let mut run = Run {
                scope: Rc::default(),
                macros: Vec::new(),
                loops: Vec::new(),
                out: String::new(),
                left: Cell::new(BUDGET),
                nesting: Cell::new(0),
            };
            for (name, v) in vars {
                let v = Value::from_json(v)?;
                let given = 16u64.saturating_mul(v.size());
                run.left.set(run.left.get().saturating_add(given));
                run.scope.vars.borrow_mut().insert(name, v);
            }
            run.block(&self.body)?;
            Ok(run.out)
        })
    }
}

/// What a block asks of the loop around it.
#[derive(PartialEq)]
enum Flow {
    Next,
    Break,
    Continue,
}

/// Arguments with their values.
struct Given<'t> {
    plain: Vec<Value>,
    named: Vec<(&'t str, Value)>,
}

/// Variables, and the scope around them in the text of the template.
#[derive(Default)]
struct Scope<'t> {
    vars: RefCell<HashMap<&'t str, Value>>,
    above: Option<Rc<Scope<'t>>>,
}

struct Run<'t> {
    scope: Rc<Scope<'t>>,
    /// Each with the scope where it was defined, which is the one it sees. Values have only its
    /// index, so that no scope holds itself.
    macros: Vec<(&'t Macro, Rc<Scope<'t>>)>,
    /// The same for the recursive loops.
    loops: Vec<(&'t For, Rc<Scope<'t>>)>,
    out: String,
    left: Cell<u64>,
    nesting: Cell<usize>,
}

impl<'t> Run<'t> {
    /// Pays for work about to be done.
    fn spend(&self, units: u64) -> Result<(), Fail> {
        let left = self.left.get();
        if units > left {
            self.left.set(0);
            return fail("the template takes too much time or memory");
        }
        self.left.set(left - units);
        Ok(())
    }

    fn text(&self, s: String) -> Result<Value, Fail> {
        self.spend(s.len() as u64 / 32)?;
        Ok(Value::Str(s.into()))
    }

    fn list(&self, items: Vec<Value>) -> Result<Value, Fail> {
        self.spend(items.len() as u64)?;
        Value::list(items)
    }

    /// `str(value)`, paid by its whole size.
    fn string(&self, v: &Value) -> Result<Arc<str>, Fail> {
        self.spend(v.size())?;
        Ok(v.text())
    }

    fn nested<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T, Fail>) -> Result<T, Fail> {
        let depth = self.nesting.get() + 1;
        if depth > MAX_NESTING {
            return fail("calls nested too deep");
        }
        self.nesting.set(depth);
        let result = f(self);
        self.nesting.set(depth - 1);
        result
    }

    fn find(&self, name: &str) -> Option<Value> {
        let all = std::iter::successors(Some(&self.scope), |s| s.above.as_ref());
        all.map(|s| s.vars.borrow().get(name).cloned()).find_map(|v| v)
    }

    /// Sets a variable in the innermost scope.
    fn define(&mut self, name: &'t str, value: Value) {
        self.scope.vars.borrow_mut().insert(name, value);
    }

    fn block(&mut self, body: &'t [Stmt]) -> Result<Flow, Fail> {
        self.nested(|run| {
            for s in body {
                run.spend(1)?;
                let flow = run.statement(&s.node).map_err(|e| e.at_line(s.line))?;
                if flow != Flow::Next {
                    return Ok(flow);
                }
            }
            Ok(Flow::Next)
        })
    }

    /// The text that a block prints, apart from the rest.
    fn capture(&mut self, body: &'t [Stmt]) -> Result<Value, Fail> {
        let before = std::mem::take(&mut self.out);
        let result = self.block(body);
        let text = std::mem::replace(&mut self.out, before);
        result?;
        self.text(text)
    }

    fn assign(&mut self, target: &'t Target, value: Value) -> Result<(), Fail> {
        match target {
            Target::Name(name) => self.define(name, value),
            Target::Attribute(name, field) => {
                let Some(Value::Namespace(ns)) = self.find(name) else {
                    return fail(format!("{name} is not a namespace"));
                };
                // Refuses what a value may not hold.
                Value::list(vec![value.clone()])?;
                ns.borrow_mut().insert(field.clone(), value);
            }
            Target::Tuple(all) => {
                self.spend(value.len()? as u64)?;
                let values = value.elements()?;
                if values.len() != all.len() {
                    let (n, m) = (values.len(), all.len());
                    return fail(format!("{n} values for {m} names"));
                }
                for (t, v) in all.iter().zip(values) {
                    self.assign(t, v)?;
                }
            }
        }
        Ok(())
    }

    fn statement(&mut self, s: &'t Block) -> Result<Flow, Fail> {
        match s {
            Block::Text(t) => {
                self.spend(t.len() as u64 / 32)?;
                self.out.push_str(t);
            }
            Block::Print(e) => {
                let v = self.eval(e)?;
                self.spend(v.size())?;
                v.write(&mut self.out);
            }
            Block::If(arms, other) => {
                for (test, body) in arms {
                    if self.eval(test)?.truth() {
                        return self.block(body);
                    }
                }
                return self.block(other);
            }
            Block::For(f) => {
                let list = self.eval(&f.list)?;
                let again = f.recursive.then(|| {
                    self.loops.push((f, self.scope.clone()));
                    self.loops.len() - 1
                });
                return self.repeat(f, &list, again, 0);
            }
            Block::Set(target, e) => {
                let v = self.eval(e)?;
                self.assign(target, v)?;
            }
            Block::Capture(target, body) => {
                let v = self.scoped(|run| run.capture(body))?;
                self.assign(target, v)?;
            }
            Block::Macro(m) => {
                let v = self.make_macro(m);
                self.define(&m.name, v);
            }
            Block::Call(f, args, body) => {
                let f = self.eval(f)?;
                let mut args = self.args(args)?;
                args.named.push(("caller", self.make_macro(body)));
                let v = self.call(&f, args)?;
                self.spend(v.size())?;
                v.write(&mut self.out);
            }
            Block::Filter(chain, body) => {
                let v = self.scoped(|run| {
                    let text = run.capture(body)?;
                    run.define(parse::FILTERED, text);
                    run.eval(chain)
                })?;
                self.spend(v.size())?;
                v.write(&mut self.out);
            }
            Block::Group(body) => return self.block(body),
            Block::Break => return Ok(Flow::Break),
            Block::Continue => return Ok(Flow::Continue),
        }
        Ok(Flow::Next)
    }

    /// Runs `f` with a scope of its own, inside the present one.
    fn scoped<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T, Fail>) -> Result<T, Fail> {
        self.within(self.scope.clone(), f)
    }

    /// Runs `f` with a scope of its own, inside `above`.
    fn within<T>(
        &mut self,
        above: Rc<Scope<'t>>,
        f: impl FnOnce(&mut Self) -> Result<T, Fail>,
    ) -> Result<T, Fail> {
        let new = Rc::new(Scope { vars: RefCell::default(), above: Some(above) });
        let before = std::mem::replace(&mut self.scope, new);
        let result = f(self);
        self.scope = before;
        result
    }

    fn make_macro(&mut self, m: &'t Macro) -> Value {
        self.macros.push((m, self.scope.clone()));
        Value::Macro(self.macros.len() - 1)
    }

    fn repeat(
        &mut self,
        f: &'t For,
        list: &Value,
        recursive: Option<usize>,
        depth0: usize,
    ) -> Result<Flow, Fail> {
        let For { target, only, body, empty, .. } = f;
        self.spend(list.len()? as u64)?;
        let mut items = list.elements()?;
        if let Some(only) = only {
            let mut kept = Vec::new();
            for item in items {
                self.spend(1)?;
                let keep = self.scoped(|run| {
                    run.assign(target, item.clone())?;
                    Ok(run.eval(only)?.truth())
                })?;
                if keep {
                    kept.push(item);
                }
            }
            items = kept;
        }
        if items.is_empty() {
            return self.block(empty);
        }
        for i in 0..items.len() {
            self.spend(1)?;
            let beside = |i: Option<usize>| {
                let item = i.and_then(|i| items.get(i));
                item.cloned().unwrap_or(Value::Undefined)
            };
            let info = Loop {
                index0: i,
                length: items.len(),
                previous: beside(i.checked_sub(1)),
                next: beside(Some(i + 1)),
                depth0,
                recursive,
            };
            let flow = self.scoped(|run| {
                run.assign(target, items[i].clone())?;
                run.define("loop", Value::Loop(Rc::new(info)));
                run.block(body)
            })?;
            if flow == Flow::Break {
                break;
            }
        }
        Ok(Flow::Next)
    }

    fn eval(&mut self, e: &'t Expr) -> Result<Value, Fail> {
        self.nested(|run| {
            run.spend(1)?;
            run.node(&e.node)
        })
    }

    fn eval_all(&mut self, all: &'t [Expr]) -> Result<Vec<Value>, Fail> {
        all.iter().map(|e| self.eval(e)).collect()
    }

    fn args(&mut self, args: &'t Args) -> Result<Given<'t>, Fail> {
        let plain = self.eval_all(&args.plain)?;
        let named = args.named.iter();
        let named = named.map(|(n, e)| Ok((n.as_str(), self.eval(e)?)));
        Ok(Given {
            plain,
            named: named.collect::<Result<_, Fail>>()?,
        })
    }

    fn node(&mut self, node: &'t Node) -> Result<Value, Fail> {
        Ok(match node {
            Node::Literal(l) => l.value(),
            Node::Name(name) => match self.find(name) {
                Some(v) => v,
                None => builtins::global(name).map_or(Value::Undefined, Value::Global),
            },
            Node::List(all) => {
                let items = self.eval_all(all)?;
                self.list(items)?
            }
            Node::Tuple(all) => {
                let items = self.eval_all(all)?;
                Value::tuple(items)?
            }
            Node::Dict(all) => {
                let entry = |(k, v): &'t (Expr, Expr)| Ok((self.eval(k)?, self.eval(v)?));
                let entries = all.iter().map(entry).collect::<Result<Vec<_>, Fail>>()?;
                Value::dict(entries)?
            }
            Node::Attribute(a, name) => {
                let a = self.eval(a)?;
                attribute(&a, name)?
            }
            Node::Item(a, i) => {
                let (a, i) = (self.eval(a)?, self.eval(i)?);
                self.item(&a, &i)?
            }
            Node::Slice(a, parts) => {
                let a = self.eval(a)?;
                let mut ends = [None; 3];
                for (end, part) in ends.iter_mut().zip(parts) {
                    let Some(part) = part else { continue };
                    *end = match self.eval(part)? {
                        Value::None => None,
                        v => match v.as_int() {
                            Some(i) => Some(i),
                            None => return fail(format!("{} as an index", v.kind())),
                        },
                    };
                }
                self.slice(&a, ends)?
            }
            Node::Call(f, args) => {
                let f = self.eval(f)?;
                let args = self.args(args)?;
                self.call(&f, args)?
            }
            Node::Filter(a, name, args) => {
                let a = self.eval(a)?;
                let args = self.args(args)?;
                self.filter(name, a, args)?
            }
            Node::Test {
                value,
                name,
                args,
                negated,
            } => {
                let v = self.eval(value)?;
                let args = self.args(args)?;
                Value::Bool(self.test(name, &v, &args.plain)? != *negated)
            }
            Node::Not(a) => Value::Bool(!self.eval(a)?.truth()),
            Node::Negative(a) => match self.eval(a)? {
                Value::Float(f) => Value::Float(-f),
                v => match v.as_int().and_then(i64::checked_neg) {
                    Some(i) => Value::Int(i),
                    None => return fail(format!("minus {}", v.kind())),
                },
            },
            Node::Math(op, a, b) => {
                let (a, b) = (self.eval(a)?, self.eval(b)?);
                self.math(op, &a, &b)?
            }
            Node::Compare(first, all) => {
                let mut a = self.eval(first)?;
                for (op, b) in all {
                    let b = self.eval(b)?;
                    if !self.relation(op, &a, &b)? {
                        return Ok(Value::Bool(false));
                    }
                    a = b;
                }
                Value::Bool(true)
            }
            Node::And(a, b) => {
                let a = self.eval(a)?;
                if a.truth() { self.eval(b)? } else { a }
            }
            Node::Or(a, b) => {
                let a = self.eval(a)?;
                if a.truth() { a } else { self.eval(b)? }
            }
            Node::If { test, value, other } => {
                if self.eval(test)?.truth() {
                    self.eval(value)?
                } else {
                    let other = other.as_ref().map(|e| self.eval(e));
                    other.transpose()?.unwrap_or(Value::Undefined)
                }
            }
        })
    }

    /// `a[i]`.
    fn item(&self, a: &Value, i: &Value) -> Result<Value, Fail> {
        let at = |len: usize| {
            let i = i.as_int()?;
            let i = if i < 0 { i + len as i64 } else { i };
            usize::try_from(i).ok().filter(|&i| i < len)
        };
        Ok(match (a, i) {
            (Value::Undefined, _) => return fail("an undefined value has no items"),
            (Value::Dict(d), _) => match d.get(i) {
                Some(v) => v.clone(),
                None => i.as_str().map_or(Value::Undefined, |n| method(a, n)),
            },
            (Value::List(l) | Value::Tuple(l), Value::Int(_) | Value::Bool(_)) => {
                at(l.items.len()).map_or(Value::Undefined, |i| l.items[i].clone())
            }
            (Value::Str(s), Value::Int(_) | Value::Bool(_)) => {
                self.spend(a.size())?;
                let c = at(s.chars().count()).and_then(|i| s.chars().nth(i));
                c.map_or(Value::Undefined, |c| Value::str(c.encode_utf8(&mut [0; 4])))
            }
            (_, Value::Str(name)) => attribute(a, name)?,
            _ => Value::Undefined,
        })
    }

    /// `a[start:end:step]`.
    fn slice(&self, a: &Value, [start, end, step]: [Option<i64>; 3]) -> Result<Value, Fail> {
        let step = step.unwrap_or(1);
        if step == 0 {
            return fail("slice with a step of 0");
        }
        let chars: Vec<char>;
        let len = match a {
            Value::Str(s) => {
                self.spend(1 + s.len() as u64 / 4)?;
                chars = s.chars().collect();
                chars.len()
            }
            Value::List(l) | Value::Tuple(l) => {
                chars = Vec::new();
                l.items.len()
            }
            _ => return fail(format!("slice of {}", a.kind())),
        } as i64;
        let (low, high) = if step > 0 { (0, len) } else { (-1, len - 1) };
        let place = |i: Option<i64>, default: i64| match i {
            None => default,
            Some(i) if i < 0 => i.saturating_add(len).clamp(low, high),
            Some(i) => i.clamp(low, high),
        };
        let (first, last) = if step > 0 { (low, high) } else { (high, low) };
        let (mut i, end) = (place(start, first), place(end, last));
        let mut picked = Vec::new();
        while (step > 0 && i < end) || (step < 0 && i > end) {
            picked.push(i as usize);
            i = i.saturating_add(step);
        }
        self.spend(picked.len() as u64)?;
        match a {
            Value::List(l) => Value::list(picked.iter().map(|&i| l.items[i].clone()).collect()),
            Value::Tuple(l) => Value::tuple(picked.iter().map(|&i| l.items[i].clone()).collect()),
            _ => self.text(picked.iter().map(|&i| chars[i]).collect()),
        }
    }

    fn relation(&self, op: &str, a: &Value, b: &Value) -> Result<bool, Fail> {
        Ok(match op {
            "in" => self.contains(b, a)?,
            "not in" => !self.contains(b, a)?,
            _ => {
                self.spend(a.size().min(b.size()))?;
                match op {
                    "==" => a.equals(b),
                    "!=" => !a.equals(b),
                    "<" => a.compare(b)? == Ordering::Less,
                    "<=" => a.compare(b)? != Ordering::Greater,
                    ">" => a.compare(b)? == Ordering::Greater,
                    _ => a.compare(b)? != Ordering::Less,
                }
            }
        })
    }

    /// `v in all`.
    fn contains(&self, all: &Value, v: &Value) -> Result<bool, Fail> {
        Ok(match all {
            Value::Undefined => false,
            Value::Dict(d) => {
                self.spend(v.size())?;
                d.get(v).is_some()
            }
            Value::List(l) | Value::Tuple(l) => {
                for item in &l.items {
                    self.spend(1 + item.size().min(v.size()))?;
                    if item.equals(v) {
                        return Ok(true);
                    }
                }
                false
            }
            Value::Str(s) => match v {
                Value::Str(part) => {
                    self.spend(all.size() + v.size())?;
                    s.contains(&**part)
                }
                _ => return fail(format!("{} in a string", v.kind())),
            },
            _ => return fail(format!("in {}", all.kind())),
        })
    }

    fn math(&self, op: &str, a: &Value, b: &Value) -> Result<Value, Fail> {
        if op == "~" {
            self.spend(a.size().saturating_add(b.size()))?;
            let mut out = String::new();
            a.write(&mut out);
            b.write(&mut out);
            return Ok(Value::Str(out.into()));
        }
        match (op, a, b) {
            ("+", Value::Str(x), Value::Str(y)) => {
                self.spend(a.size() + b.size())?;
                return Ok(Value::Str(format!("{x}{y}").into()));
            }
            ("+", Value::List(x), Value::List(y)) => {
                self.spend((x.items.len() + y.items.len()) as u64)?;
                return Value::list([&x.items[..], &y.items[..]].concat());
            }
            ("+", Value::Tuple(x), Value::Tuple(y)) => {
                self.spend((x.items.len() + y.items.len()) as u64)?;
                return Value::tuple([&x.items[..], &y.items[..]].concat());
            }
            ("%", Value::Str(format), _) => return self.percent(format, b),
            ("*", Value::Str(_) | Value::List(_), _) | ("*", _, Value::Str(_) | Value::List(_)) => {
                let (all, n) = if a.as_int().is_some() { (b, a) } else { (a, b) };
                let Some(n) = n.as_int() else {
                    return fail(format!("{} times {}", a.kind(), b.kind()));
                };
                let n = n.max(0) as u64;
                let one = match all {
                    Value::List(l) => l.items.len() as u64,
                    other => other.size(),
                };
                self.spend(n.saturating_mul(one))?;
                return match all {
                    Value::Str(s) => Ok(Value::Str(s.repeat(n as usize).into())),
                    Value::List(l) => {
                        let copies = (0..n).flat_map(|_| l.items.iter().cloned());
                        Value::list(copies.collect())
                    }
                    _ => unreachable!("one of the two is a string or a list"),
                };
            }
            _ => {}
        }
        let wrong = || format!("{} {op} {}", a.kind(), b.kind());
        if let (Some(x), Some(y)) = (a.as_int(), b.as_int())
            && op != "/"
        {
            if y == 0 && matches!(op, "//" | "%") {
                return fail("division by zero");
            }
            // Python rounds down, and the remainder has the sign of the divisor.
            let floor = |x: i64, y: i64| {
                let q = x.checked_div(y)?;
                Some(q - (x % y != 0 && (x < 0) != (y < 0)) as i64)
            };
            let result = match op {
                "+" => x.checked_add(y),
                "-" => x.checked_sub(y),
                "*" => x.checked_mul(y),
                "//" => floor(x, y),
                "%" => floor(x, y).map(|q| x - q * y),
                _ if y >= 0 => u32::try_from(y).ok().and_then(|y| x.checked_pow(y)),
                _ => return Ok(Value::Float((x as f64).powf(y as f64))),
            };
            return result.map_or_else(|| fail("number too large"), |i| Ok(Value::Int(i)));
        }
        let (Some(x), Some(y)) = (a.as_float(), b.as_float()) else {
            return fail(wrong());
        };
        if y == 0.0 && matches!(op, "/" | "//" | "%") {
            return fail("division by zero");
        }
        Ok(Value::Float(match op {
            "+" => x + y,
            "-" => x - y,
            "*" => x * y,
            "/" => x / y,
            "//" => (x / y).floor(),
            "%" => x - (x / y).floor() * y,
            _ => x.powf(y),
        }))
    }

    fn call(&mut self, f: &Value, args: Given<'t>) -> Result<Value, Fail> {
        match f {
            Value::Macro(i) => {
                let (m, scope) = &self.macros[*i];
                self.call_macro(m, scope.clone(), args)
            }
            Value::Loop(l) => {
                let Some(i) = l.recursive else {
                    return fail("a call to a loop that is not recursive");
                };
                let ([list], []) = (&args.plain[..], &args.named[..]) else {
                    return fail("a recursive loop takes one list");
                };
                let (f, scope) = &self.loops[i];
                let (f, scope) = (*f, scope.clone());
                let before = std::mem::take(&mut self.out);
                let result = self.within(scope, |run| run.repeat(f, list, l.recursive, l.depth0 + 1));
                let text = std::mem::replace(&mut self.out, before);
                result?;
                self.text(text)
            }
            Value::Global(name) => self.call_global(name, args),
            Value::Method(m) => self.call_method(&m.0, m.1, args),
            other => fail(format!("{} is not a function", other.kind())),
        }
    }

    fn call_macro(&mut self, m: &'t Macro, above: Rc<Scope<'t>>, args: Given<'t>) -> Result<Value, Fail> {
        if args.plain.len() > m.params.len() {
            return fail(format!("too many arguments for {}", m.name));
        }
        self.within(above, |run| {
            if m.calls && m.params.iter().all(|(p, _)| p != "caller") {
                run.define("caller", Value::Undefined);
            }
            for ((name, _), v) in m.params.iter().zip(args.plain) {
                run.define(name, v);
            }
            for (name, v) in args.named {
                if !(m.calls && name == "caller") && !m.params.iter().any(|(p, _)| p == name) {
                    return fail(format!("{} has no argument {name}", m.name));
                }
                run.define(name, v);
            }
            for (name, default) in &m.params {
                if !run.scope.vars.borrow().contains_key(name.as_str()) {
                    let v = match default {
                        Some(e) => run.eval(e)?,
                        None => Value::Undefined,
                    };
                    run.define(name, v);
                }
            }
            run.capture(&m.body)
        })
    }
}

/// `a.name`.
fn attribute(a: &Value, name: &str) -> Result<Value, Fail> {
    Ok(match a {
        Value::Undefined => return fail(format!("an undefined value has no {name:?}")),
        // Python looks for a method before an entry.
        Value::Dict(d) => match method(a, name) {
            Value::Undefined => d
                .get(&Value::str(name))
                .cloned()
                .unwrap_or(Value::Undefined),
            m => m,
        },
        Value::Namespace(ns) => ns.borrow().get(name).cloned().unwrap_or(Value::Undefined),
        Value::Loop(l) => match name {
            "index0" => Value::Int(l.index0 as i64),
            "index" => Value::Int(l.index0 as i64 + 1),
            "revindex" => Value::Int((l.length - l.index0) as i64),
            "revindex0" => Value::Int((l.length - l.index0) as i64 - 1),
            "first" => Value::Bool(l.index0 == 0),
            "last" => Value::Bool(l.index0 + 1 == l.length),
            "length" => Value::Int(l.length as i64),
            "previtem" => l.previous.clone(),
            "nextitem" => l.next.clone(),
            "depth0" => Value::Int(l.depth0 as i64),
            "depth" => Value::Int(l.depth0 as i64 + 1),
            _ => Value::Undefined,
        },
        _ => method(a, name),
    })
}

fn method(a: &Value, name: &str) -> Value {
    let known = builtins::method(a, name);
    known.map_or(Value::Undefined, |n| Value::Method(Rc::new((a.clone(), n))))
}

fn namespace(all: Vec<(&str, Value)>) -> Result<Value, Fail> {
    Value::list(all.iter().map(|(_, v)| v.clone()).collect())?;
    let all = all.into_iter().map(|(k, v)| (k.to_string(), v));
    Ok(Value::Namespace(Rc::new(RefCell::new(all.collect()))))
}
