//! Values of a template, with Python's rules for printing, truth and comparison.
//!
//! Containers know how large they are when written out, which can be far more than the memory they
//! take: a list of twice the same list, forty times over, has 2^40 elements. What walks a value
//! pays for that size first. They also know how deep they are, and deep ones are refused, so that
//! no walk overflows the stack.

use super::{Fail, fail};
use serde_json::Value as Json;
use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

const MAX_DEPTH: usize = 100;

#[derive(Clone)]
pub enum Value {
    Undefined,
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(Arc<str>),
    List(Rc<List>),
    Tuple(Rc<List>),
    Dict(Rc<Dict>),
    /// The only values that change. They cannot be inside others, so there are no cycles.
    Namespace(Rc<RefCell<HashMap<String, Value>>>),
    Loop(Rc<Loop>),
    Macro(usize),
    Global(&'static str),
    Method(Rc<(Value, &'static str)>),
}

pub struct List {
    pub items: Vec<Value>,
    size: u64,
    depth: usize,
}

pub struct Dict {
    pub entries: Vec<(Value, Value)>,
    index: HashMap<Key, usize>,
    size: u64,
    depth: usize,
}

/// What `loop` stands for in a `for` block.
pub struct Loop {
    pub index0: usize,
    pub length: usize,
    pub previous: Value,
    pub next: Value,
    /// How many loops of a recursive one are around this one.
    pub depth0: usize,
    /// Which loop a call repeats, if it is recursive.
    pub recursive: Option<usize>,
}

#[derive(PartialEq, Eq, Hash)]
enum Key {
    None,
    /// `True` and `1` are the same key.
    Int(i64),
    Str(Arc<str>),
}

impl Key {
    fn new(v: &Value) -> Result<Key, Fail> {
        match v {
            Value::None => Ok(Key::None),
            Value::Bool(b) => Ok(Key::Int(*b as i64)),
            Value::Int(i) => Ok(Key::Int(*i)),
            Value::Str(s) => Ok(Key::Str(s.clone())),
            other => fail(format!("{} as a key", other.kind())),
        }
    }
}

impl Dict {
    pub fn get(&self, key: &Value) -> Option<&Value> {
        let key = Key::new(key).ok()?;
        self.index.get(&key).map(|&i| &self.entries[i].1)
    }
}

/// The size and depth of a container of `items`.
fn measure<'a>(items: impl Iterator<Item = &'a Value>) -> Result<(u64, usize), Fail> {
    let (mut size, mut depth) = (1u64, 0);
    for v in items {
        let d = match v {
            Value::List(l) | Value::Tuple(l) => l.depth,
            Value::Dict(d) => d.depth,
            Value::Namespace(_) | Value::Loop(_) | Value::Method(_) => {
                return fail(format!("{} inside another value", v.kind()));
            }
            _ => 0,
        };
        size = size.saturating_add(v.size());
        depth = depth.max(d + 1);
    }
    if depth > MAX_DEPTH {
        return fail("values nested too deep");
    }
    Ok((size, depth))
}

impl Value {
    pub fn str(s: &str) -> Value {
        Value::Str(s.into())
    }

    pub fn list(items: Vec<Value>) -> Result<Value, Fail> {
        let (size, depth) = measure(items.iter())?;
        Ok(Value::List(Rc::new(List { items, size, depth })))
    }

    pub fn tuple(items: Vec<Value>) -> Result<Value, Fail> {
        let (size, depth) = measure(items.iter())?;
        Ok(Value::Tuple(Rc::new(List { items, size, depth })))
    }

    /// A later entry replaces an earlier one with the same key, in its place.
    pub fn dict(all: impl IntoIterator<Item = (Value, Value)>) -> Result<Value, Fail> {
        let (mut entries, mut index) = (Vec::new(), HashMap::new());
        for (k, v) in all {
            match index.entry(Key::new(&k)?) {
                std::collections::hash_map::Entry::Occupied(at) => {
                    let entry: &mut (Value, Value) = &mut entries[*at.get()];
                    entry.1 = v;
                }
                std::collections::hash_map::Entry::Vacant(at) => {
                    at.insert(entries.len());
                    entries.push((k, v));
                }
            }
        }
        let (size, depth) = measure(entries.iter().flat_map(|(k, v)| [k, v]))?;
        Ok(Value::Dict(Rc::new(Dict {
            entries,
            index,
            size,
            depth,
        })))
    }

    pub fn from_json(json: &Json) -> Result<Value, Fail> {
        Ok(match json {
            Json::Null => Value::None,
            Json::Bool(b) => Value::Bool(*b),
            Json::Number(n) => match n.as_i64() {
                Some(i) => Value::Int(i),
                None => Value::Float(n.as_f64().unwrap_or(f64::NAN)),
            },
            Json::String(s) => Value::str(s),
            Json::Array(all) => {
                Value::list(all.iter().map(Value::from_json).collect::<Result<_, _>>()?)?
            }
            Json::Object(all) => {
                let entry = |(k, v): (&String, &Json)| Ok((Value::str(k), Value::from_json(v)?));
                Value::dict(all.iter().map(entry).collect::<Result<Vec<_>, Fail>>()?)?
            }
        })
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Value::Undefined => "an undefined value",
            Value::None => "None",
            Value::Bool(_) => "a boolean",
            Value::Int(_) | Value::Float(_) => "a number",
            Value::Str(_) => "a string",
            Value::List(_) => "a list",
            Value::Tuple(_) => "a tuple",
            Value::Dict(_) => "a dictionary",
            Value::Namespace(_) => "a namespace",
            Value::Loop(_) => "the loop",
            Value::Macro(_) | Value::Global(_) | Value::Method(_) => "a function",
        }
    }

    /// What it costs to walk all of it: about one unit per value and per 32 bytes of text.
    pub fn size(&self) -> u64 {
        match self {
            Value::Str(s) => 1 + s.len() as u64 / 32,
            Value::List(l) | Value::Tuple(l) => l.size,
            Value::Dict(d) => d.size,
            _ => 1,
        }
    }

    pub fn truth(&self) -> bool {
        match self {
            Value::Undefined | Value::None => false,
            Value::Bool(b) => *b,
            Value::Int(i) => *i != 0,
            Value::Float(f) => *f != 0.0,
            Value::Str(s) => !s.is_empty(),
            Value::List(l) | Value::Tuple(l) => !l.items.is_empty(),
            Value::Dict(d) => !d.entries.is_empty(),
            _ => true,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_int(&self) -> Option<i64> {
        match self {
            Value::Int(i) => Some(*i),
            Value::Bool(b) => Some(*b as i64),
            _ => None,
        }
    }

    pub fn as_float(&self) -> Option<f64> {
        match self {
            Value::Float(f) => Some(*f),
            _ => self.as_int().map(|i| i as f64),
        }
    }

    /// `str(value)`.
    pub fn text(&self) -> Arc<str> {
        match self {
            Value::Str(s) => s.clone(),
            _ => {
                let mut out = String::new();
                self.write(&mut out);
                out.into()
            }
        }
    }

    /// Writes `str(value)`.
    pub fn write(&self, out: &mut String) {
        match self {
            Value::Undefined => {}
            Value::Str(s) => out.push_str(s),
            _ => self.repr(out),
        }
    }

    /// Writes `repr(value)`.
    pub fn repr(&self, out: &mut String) {
        let all = |items: &[Value], out: &mut String| {
            for (i, v) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                v.repr(out);
            }
        };
        match self {
            Value::Undefined => out.push_str("Undefined"),
            Value::None => out.push_str("None"),
            Value::Bool(b) => out.push_str(if *b { "True" } else { "False" }),
            Value::Int(i) => out.push_str(&i.to_string()),
            Value::Float(f) => out.push_str(&float_text(*f)),
            Value::Str(s) => quote(s, out),
            Value::List(l) => {
                out.push('[');
                all(&l.items, out);
                out.push(']');
            }
            Value::Tuple(l) => {
                out.push('(');
                all(&l.items, out);
                out.push_str(if l.items.len() == 1 { ",)" } else { ")" });
            }
            Value::Dict(d) => {
                out.push('{');
                for (i, (k, v)) in d.entries.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    k.repr(out);
                    out.push_str(": ");
                    v.repr(out);
                }
                out.push('}');
            }
            other => {
                out.push('<');
                out.push_str(other.kind());
                out.push('>');
            }
        }
    }

    /// `==`.
    pub fn equals(&self, o: &Value) -> bool {
        match (self, o) {
            (Value::Undefined, Value::Undefined) | (Value::None, Value::None) => true,
            (Value::Str(a), Value::Str(b)) => a == b,
            (Value::List(a), Value::List(b)) | (Value::Tuple(a), Value::Tuple(b)) => {
                let mut pairs = a.items.iter().zip(&b.items);
                a.items.len() == b.items.len() && pairs.all(|(a, b)| a.equals(b))
            }
            (Value::Dict(a), Value::Dict(b)) => {
                let same = |(k, v): &(Value, Value)| b.get(k).is_some_and(|w| v.equals(w));
                a.entries.len() == b.entries.len() && a.entries.iter().all(same)
            }
            (Value::Namespace(a), Value::Namespace(b)) => Rc::ptr_eq(a, b),
            _ => match (self.as_int(), o.as_int()) {
                (Some(a), Some(b)) => a == b,
                _ => self
                    .as_float()
                    .is_some_and(|a| o.as_float().is_some_and(|b| a == b)),
            },
        }
    }

    /// `<` and the others.
    pub fn compare(&self, o: &Value) -> Result<Ordering, Fail> {
        match (self, o) {
            (Value::Str(a), Value::Str(b)) => return Ok(a.cmp(b)),
            (Value::List(a), Value::List(b)) | (Value::Tuple(a), Value::Tuple(b)) => {
                for (a, b) in a.items.iter().zip(&b.items) {
                    if !a.equals(b) {
                        return a.compare(b);
                    }
                }
                return Ok(a.items.len().cmp(&b.items.len()));
            }
            _ => {}
        }
        let order = match (self.as_int(), o.as_int()) {
            (Some(a), Some(b)) => Some(a.cmp(&b)),
            _ => match (self.as_float(), o.as_float()) {
                (Some(a), Some(b)) => a.partial_cmp(&b),
                _ => None,
            },
        };
        order.map_or_else(
            || fail(format!("no order between {} and {}", self.kind(), o.kind())),
            Ok,
        )
    }

    /// The elements that a `for` goes through.
    pub fn elements(&self) -> Result<Vec<Value>, Fail> {
        Ok(match self {
            Value::Undefined => Vec::new(),
            Value::List(l) | Value::Tuple(l) => l.items.clone(),
            Value::Dict(d) => d.entries.iter().map(|(k, _)| k.clone()).collect(),
            Value::Str(s) => {
                let one = |c: char| Value::str(c.encode_utf8(&mut [0; 4]));
                s.chars().map(one).collect()
            }
            other => return fail(format!("{} has no elements", other.kind())),
        })
    }

    pub fn len(&self) -> Result<usize, Fail> {
        Ok(match self {
            Value::Undefined => 0,
            Value::List(l) | Value::Tuple(l) => l.items.len(),
            Value::Dict(d) => d.entries.len(),
            Value::Str(s) => s.chars().count(),
            other => return fail(format!("{} has no length", other.kind())),
        })
    }
}

/// Python's `repr` of a float: the shortest digits, with an exponent outside `1e-4..1e16`.
pub fn float_text(f: f64) -> String {
    if f.is_nan() {
        return "nan".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "inf" } else { "-inf" }.into();
    }
    let science = format!("{f:e}");
    let (digits, exponent) = science.split_once('e').unwrap_or((&science, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    if f == 0.0 || (-4..16).contains(&exponent) {
        let plain = f.to_string();
        return if plain.contains('.') {
            plain
        } else {
            plain + ".0"
        };
    }
    let sign = if exponent < 0 { '-' } else { '+' };
    format!("{digits}e{sign}{:02}", exponent.abs())
}

/// Python's `repr` of a string.
fn quote(s: &str, out: &mut String) {
    let q = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    out.push(q);
    for c in s.chars() {
        match c {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\\' => out.push_str("\\\\"),
            c if c == q => out.extend(['\\', c]),
            c if (c as u32) < 0x20 || (0x7f..0xa0).contains(&(c as u32)) => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push(q);
}

/// The options of `json.dumps`.
pub struct JsonStyle {
    pub indent: Option<usize>,
    pub ascii: bool,
    pub sort: bool,
    pub item: Arc<str>,
    pub key: Arc<str>,
}

impl JsonStyle {
    fn text(&self, s: &str, out: &mut String) {
        out.push('"');
        for c in s.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                '\u{8}' => out.push_str("\\b"),
                '\u{c}' => out.push_str("\\f"),
                c if (c as u32) < 0x20 || (self.ascii && !c.is_ascii()) => {
                    for unit in c.encode_utf16(&mut [0; 2]) {
                        out.push_str(&format!("\\u{unit:04x}"));
                    }
                }
                c => out.push(c),
            }
        }
        out.push('"');
    }

    fn line(&self, depth: usize, out: &mut String) {
        if let Some(n) = self.indent {
            out.push('\n');
            out.extend(std::iter::repeat_n(' ', n * depth));
        }
    }

    /// Python's `json.dumps(value)`.
    pub fn write(&self, value: &Value, depth: usize, out: &mut String) -> Result<(), Fail> {
        match value {
            Value::None => out.push_str("null"),
            Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Value::Int(_) | Value::Float(_) => value.repr(out),
            Value::Str(s) => self.text(s, out),
            Value::List(l) | Value::Tuple(l) => {
                out.push('[');
                for (i, v) in l.items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(&self.item);
                    }
                    self.line(depth + 1, out);
                    self.write(v, depth + 1, out)?;
                }
                if !l.items.is_empty() {
                    self.line(depth, out);
                }
                out.push(']');
            }
            Value::Dict(d) => {
                let mut entries: Vec<&(Value, Value)> = d.entries.iter().collect();
                if self.sort {
                    entries.sort_by_key(|(k, _)| k.text());
                }
                out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push_str(&self.item);
                    }
                    self.line(depth + 1, out);
                    match k {
                        Value::Str(s) => self.text(s, out),
                        other => {
                            out.push('"');
                            self.write(other, 0, out)?;
                            out.push('"');
                        }
                    }
                    out.push_str(&self.key);
                    self.write(v, depth + 1, out)?;
                }
                if !entries.is_empty() {
                    self.line(depth, out);
                }
                out.push('}');
            }
            other => return fail(format!("{} is not JSON", other.kind())),
        }
        Ok(())
    }
}
