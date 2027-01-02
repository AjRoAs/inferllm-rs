//! The functions, filters, tests and methods that templates can use.

use super::value::{JsonStyle, Value, float_text};
use super::{Fail, Given, Run, fail, namespace};
use std::cmp::Ordering;

const GLOBALS: [&str; 5] = [
    "range",
    "namespace",
    "dict",
    "raise_exception",
    "strftime_now",
];

const STRING_METHODS: [&str; 27] = [
    "split",
    "rsplit",
    "splitlines",
    "strip",
    "lstrip",
    "rstrip",
    "startswith",
    "endswith",
    "replace",
    "lower",
    "upper",
    "title",
    "capitalize",
    "format",
    "find",
    "rfind",
    "index",
    "count",
    "join",
    "isdigit",
    "isnumeric",
    "isalpha",
    "isalnum",
    "isspace",
    "isupper",
    "islower",
    "removeprefix",
];
/// Methods of dictionaries and lists. The ones that change them exist and refuse to run, as in
/// the sandbox of transformers.
const DICT_METHODS: [&str; 8] = [
    "get", "items", "keys", "values", "copy", "update", "pop", "clear",
];
const LIST_METHODS: [&str; 6] = ["index", "count", "append", "extend", "insert", "pop"];

pub fn global(name: &str) -> Option<&'static str> {
    GLOBALS.into_iter().find(|g| *g == name)
}

pub fn method(v: &Value, name: &str) -> Option<&'static str> {
    let known: &[&'static str] = match v {
        Value::Str(_) if name == "removesuffix" => return Some("removesuffix"),
        Value::Str(_) => &STRING_METHODS,
        Value::Dict(_) => &DICT_METHODS,
        Value::List(_) | Value::Tuple(_) => &LIST_METHODS,
        _ => &[],
    };
    known.iter().copied().find(|m| *m == name)
}

impl Given<'_> {
    /// Takes the argument at this place or with this name.
    fn take(&mut self, place: usize, name: &str) -> Option<Value> {
        if let Some(v) = self.plain.get_mut(place) {
            return Some(std::mem::replace(v, Value::Undefined));
        }
        let i = self.named.iter().position(|(n, _)| *n == name)?;
        Some(self.named.remove(i).1)
    }

    fn text(&mut self, place: usize, name: &str) -> Result<Option<Value>, Fail> {
        match self.take(place, name) {
            None | Some(Value::None) => Ok(None),
            Some(v @ Value::Str(_)) => Ok(Some(v)),
            Some(v) => fail(format!("{name} is {}", v.kind())),
        }
    }

    fn int(&mut self, place: usize, name: &str) -> Result<Option<i64>, Fail> {
        match self.take(place, name) {
            None | Some(Value::None) => Ok(None),
            Some(v) => match v.as_int() {
                Some(i) => Ok(Some(i)),
                None => fail(format!("{name} is {}", v.kind())),
            },
        }
    }

    fn flag(&mut self, place: usize, name: &str) -> bool {
        self.take(place, name).is_some_and(|v| v.truth())
    }
}

/// Python's `str.capitalize`.
fn capitalize(s: &str) -> String {
    let mut chars = s.chars();
    let first = chars.next().map(|c| c.to_uppercase().to_string());
    first.unwrap_or_default() + &chars.as_str().to_lowercase()
}

/// Every run of letters with its first one in upper case.
fn title(s: &str, starts: impl Fn(char) -> bool) -> String {
    let mut out = String::with_capacity(s.len());
    let mut start = true;
    for c in s.chars() {
        if start {
            out.extend(c.to_uppercase());
        } else {
            out.extend(c.to_lowercase());
        }
        start = starts(c);
    }
    out
}

/// How a value is written in `str.format` and `%`: `[[fill]align][sign][0][width][,][.digits][type]`.
fn spec(v: &Value, spec: &str) -> Result<String, Fail> {
    let chars: Vec<char> = spec.chars().collect();
    let mut i = 0;
    let align = |c: Option<&char>| c.copied().filter(|c| "<>^=".contains(*c));
    let (mut fill, mut side) = (' ', None);
    if let Some(a) = align(chars.get(1)) {
        (fill, side, i) = (chars[0], Some(a), 2);
    } else if let Some(a) = align(chars.first()) {
        (side, i) = (Some(a), 1);
    }
    let plus = chars.get(i) == Some(&'+');
    i += matches!(chars.get(i), Some('+' | '-' | ' ')) as usize;
    if chars.get(i) == Some(&'0') {
        fill = '0';
        side = side.or(Some('='));
        i += 1;
    }
    let number = |i: &mut usize| {
        let mut n = None;
        while let Some(d) = chars.get(*i).and_then(|c| c.to_digit(10)) {
            n = Some((n.unwrap_or(0usize) * 10 + d as usize).min(1000));
            *i += 1;
        }
        n
    };
    let width = number(&mut i).unwrap_or(0);
    let commas = chars.get(i) == Some(&',');
    i += commas as usize;
    let mut digits = None;
    if chars.get(i) == Some(&'.') {
        i += 1;
        digits = number(&mut i);
    }
    let kind = chars.get(i).copied();
    if i + 1 < chars.len() {
        return fail(format!("format {spec:?}"));
    }
    let wrong = || format!("format {spec:?} of {}", v.kind());
    let text = match (kind, v) {
        (Some('d' | 'i'), _) | (None, Value::Int(_)) => match v.as_int() {
            Some(n) => n.to_string(),
            None => return fail(wrong()),
        },
        (Some(c @ ('x' | 'X' | 'o' | 'b')), _) => match (v.as_int(), c) {
            (Some(n), 'x') => format!("{n:x}"),
            (Some(n), 'X') => format!("{n:X}"),
            (Some(n), 'o') => format!("{n:o}"),
            (Some(n), _) => format!("{n:b}"),
            _ => return fail(wrong()),
        },
        (Some('f' | 'F'), _) => match v.as_float() {
            Some(f) => format!("{f:.*}", digits.unwrap_or(6)),
            None => return fail(wrong()),
        },
        (Some('%'), _) => match v.as_float() {
            Some(f) => format!("{:.*}%", digits.unwrap_or(6), f * 100.0),
            None => return fail(wrong()),
        },
        (None, Value::Float(f)) => float_text(*f),
        (None | Some('s'), _) => {
            let text = v.text();
            text.chars().take(digits.unwrap_or(usize::MAX)).collect()
        }
        _ => return fail(wrong()),
    };
    let numeric = v.as_float().is_some() && kind != Some('s');
    let (sign, mut text) = match text.strip_prefix('-') {
        Some(rest) if numeric => ("-", rest.to_string()),
        _ => (if plus && numeric { "+" } else { "" }, text),
    };
    if commas {
        let end = text.find('.').unwrap_or(text.len());
        for i in (1..end).rev().filter(|i| (end - i) % 3 == 0) {
            text.insert(i, ',');
        }
    }
    let have = sign.len() + text.chars().count();
    let pad = width.saturating_sub(have);
    let some = |n: usize| fill.to_string().repeat(n);
    Ok(match side.unwrap_or(if numeric { '>' } else { '<' }) {
        '<' => format!("{sign}{text}{}", some(pad)),
        '^' => format!("{}{sign}{text}{}", some(pad / 2), some(pad - pad / 2)),
        '=' => format!("{sign}{}{text}", some(pad)),
        _ => format!("{}{sign}{text}", some(pad)),
    })
}

impl<'t> Run<'t> {
    pub(super) fn call_global(&mut self, name: &str, mut args: Given<'t>) -> Result<Value, Fail> {
        match name {
            "range" => {
                let int = |v: &Value| v.as_int().map_or_else(|| fail("range of no number"), Ok);
                let all: Vec<i64> = args.plain.iter().map(int).collect::<Result<_, _>>()?;
                let (start, end, step) = match all[..] {
                    [end] => (0, end, 1),
                    [start, end] => (start, end, 1),
                    [start, end, step] if step != 0 => (start, end, step),
                    _ => return fail("range takes one to three numbers"),
                };
                let span = if step > 0 {
                    i128::from(end) - i128::from(start)
                } else {
                    i128::from(start) - i128::from(end)
                };
                let step_size = i128::from(step).abs();
                let count = u64::try_from((span + step_size - 1).max(0) / step_size);
                let count = count.unwrap_or(u64::MAX);
                self.spend(count)?;
                let at = |i: u64| Value::Int(start + i as i64 * step);
                Value::list((0..count).map(at).collect())
            }
            "namespace" => {
                let mut all = Vec::new();
                if let Some(Value::Dict(d)) = args.plain.first() {
                    self.spend(d.entries.len() as u64)?;
                    let named = d.entries.iter();
                    let named = named.filter_map(|(k, v)| Some((k.as_str()?, v.clone())));
                    all.extend(named.map(|(k, v)| (k.to_string(), v)));
                }
                let named = args.named.into_iter().map(|(k, v)| (k.to_string(), v));
                all.extend(named);
                namespace(all.iter().map(|(k, v)| (k.as_str(), v.clone())).collect())
            }
            "dict" => {
                let mut all = Vec::new();
                if let Some(Value::Dict(d)) = args.plain.first() {
                    all = d.entries.clone();
                }
                all.extend(args.named.into_iter().map(|(k, v)| (Value::str(k), v)));
                self.spend(all.len() as u64)?;
                Value::dict(all)
            }
            "raise_exception" => {
                let message = args.take(0, "message").unwrap_or(Value::Undefined);
                fail(self.string(&message)?.to_string())
            }
            _ => {
                let format = args.text(0, "format")?.unwrap_or(Value::Undefined);
                let now = jiff::Zoned::now();
                let text = jiff::fmt::strtime::format(&*format.text(), &now);
                text.map_or_else(|e| fail(e.to_string()), |t| self.text(t))
            }
        }
    }

    pub(super) fn call_method(
        &mut self,
        of: &Value,
        name: &str,
        mut args: Given<'t>,
    ) -> Result<Value, Fail> {
        match of {
            Value::Str(s) => self.string_method(s, name, args),
            Value::Dict(d) => match name {
                "get" => {
                    let key = args.take(0, "key").unwrap_or(Value::Undefined);
                    let default = args.take(1, "default").unwrap_or(Value::None);
                    Ok(d.get(&key).cloned().unwrap_or(default))
                }
                "items" => {
                    self.spend(2 * d.entries.len() as u64)?;
                    let pair = |(k, v): &(Value, Value)| Value::tuple(vec![k.clone(), v.clone()]);
                    Value::list(d.entries.iter().map(pair).collect::<Result<_, _>>()?)
                }
                "keys" => self.list(d.entries.iter().map(|(k, _)| k.clone()).collect()),
                "values" => self.list(d.entries.iter().map(|(_, v)| v.clone()).collect()),
                "copy" => Ok(of.clone()),
                _ => fail(format!("{name:?} would change a dictionary")),
            },
            Value::List(l) | Value::Tuple(l) => {
                let wanted = args.take(0, "value").unwrap_or(Value::Undefined);
                if !matches!(name, "index" | "count") {
                    return fail(format!("{name:?} would change a list"));
                }
                self.spend(of.size())?;
                let mut same = l
                    .items
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| v.equals(&wanted));
                if name == "count" {
                    return Ok(Value::Int(same.count() as i64));
                }
                match same.next() {
                    Some((i, _)) => Ok(Value::Int(i as i64)),
                    None => fail("value not in the list"),
                }
            }
            _ => fail(format!("{} has no {name}", of.kind())),
        }
    }

    fn string_method(&mut self, s: &str, name: &str, mut args: Given<'t>) -> Result<Value, Fail> {
        self.spend(1 + s.len() as u64 / 32)?;
        let any = |test: fn(char) -> bool| !s.is_empty() && s.chars().all(test);
        Ok(match name {
            "strip" | "lstrip" | "rstrip" => {
                let set = args.text(0, "chars")?;
                strip(s, name, set.as_ref().and_then(Value::as_str))
            }
            "split" | "rsplit" => {
                let by = args.text(0, "sep")?;
                let most = args.int(1, "maxsplit")?;
                let most = most.and_then(|n| usize::try_from(n).ok());
                return self.split(
                    s,
                    by.as_ref().and_then(Value::as_str),
                    most,
                    name == "rsplit",
                );
            }
            "splitlines" => return self.list(s.lines().map(Value::str).collect()),
            "startswith" | "endswith" => {
                let test = |v: &Value| match v.as_str() {
                    Some(v) if name == "startswith" => Ok(s.starts_with(v)),
                    Some(v) => Ok(s.ends_with(v)),
                    None => fail(format!("{name} of {}", v.kind())),
                };
                match args.take(0, "prefix").unwrap_or(Value::Undefined) {
                    Value::Tuple(all) => {
                        self.spend(all.items.len() as u64)?;
                        for v in &all.items {
                            if test(v)? {
                                return Ok(Value::Bool(true));
                            }
                        }
                        Value::Bool(false)
                    }
                    one => Value::Bool(test(&one)?),
                }
            }
            "replace" => {
                let old = args.text(0, "old")?.unwrap_or(Value::Undefined);
                let new = args.text(1, "new")?.unwrap_or(Value::Undefined);
                let count = args.int(2, "count")?;
                return self.replace(s, &old, &new, count);
            }
            "lower" => Value::str(&s.to_lowercase()),
            "upper" => Value::str(&s.to_uppercase()),
            "title" => Value::str(&title(s, |c| !c.is_alphabetic())),
            "capitalize" => Value::str(&capitalize(s)),
            "format" => return self.format(s, args),
            "find" | "rfind" | "index" | "count" => {
                let part = args.text(0, "sub")?;
                let Some(part) = part.as_ref().and_then(Value::as_str) else {
                    return fail(format!("{name} without a text"));
                };
                if name == "count" {
                    let n = if part.is_empty() {
                        s.chars().count() + 1
                    } else {
                        s.matches(part).count()
                    };
                    return Ok(Value::Int(n as i64));
                }
                let at = if name == "rfind" {
                    s.rfind(part)
                } else {
                    s.find(part)
                };
                match at {
                    Some(i) => Value::Int(s[..i].chars().count() as i64),
                    None if name == "index" => return fail("text not found"),
                    None => Value::Int(-1),
                }
            }
            "join" => {
                let all = args.take(0, "iterable").unwrap_or(Value::Undefined);
                return self.join(&all, s);
            }
            "isdigit" | "isnumeric" => Value::Bool(any(char::is_numeric)),
            "isalpha" => Value::Bool(any(char::is_alphabetic)),
            "isalnum" => Value::Bool(any(char::is_alphanumeric)),
            "isspace" => Value::Bool(any(char::is_whitespace)),
            "isupper" => Value::Bool(is_case(s, char::is_uppercase, char::is_lowercase)),
            "islower" => Value::Bool(is_case(s, char::is_lowercase, char::is_uppercase)),
            _ => {
                let part = args.text(0, "part")?;
                let part = part.as_ref().and_then(Value::as_str).unwrap_or_default();
                let rest = if name == "removeprefix" {
                    s.strip_prefix(part)
                } else {
                    s.strip_suffix(part)
                };
                Value::str(rest.unwrap_or(s))
            }
        })
    }

    fn split(
        &self,
        s: &str,
        by: Option<&str>,
        most: Option<usize>,
        from_end: bool,
    ) -> Result<Value, Fail> {
        let most = most.unwrap_or(usize::MAX - 1);
        let parts: Vec<&str> = match by {
            Some("") => return fail("split by an empty text"),
            Some(by) if from_end => {
                let mut parts: Vec<&str> = s.rsplitn(most + 1, by).collect();
                parts.reverse();
                parts
            }
            Some(by) => s.splitn(most + 1, by).collect(),
            None if from_end && most < usize::MAX - 1 => {
                return fail("rsplit by whitespace with a maximum");
            }
            None => {
                let (mut parts, mut rest) = (Vec::new(), s.trim_start());
                while !rest.is_empty() {
                    let end = rest
                        .find(char::is_whitespace)
                        .filter(|_| parts.len() < most);
                    let end = end.unwrap_or(rest.len());
                    parts.push(&rest[..end]);
                    rest = rest[end..].trim_start();
                }
                parts
            }
        };
        // Short parts cost more than their text.
        self.spend(parts.len() as u64)?;
        Value::list(parts.into_iter().map(Value::str).collect())
    }

    fn replace(
        &self,
        s: &str,
        old: &Value,
        new: &Value,
        count: Option<i64>,
    ) -> Result<Value, Fail> {
        let (old, new) = (old.text(), new.text());
        let most = count.and_then(|n| usize::try_from(n).ok());
        let most = most.unwrap_or(usize::MAX);
        let found = if old.is_empty() {
            s.chars().count() + 1
        } else {
            s.matches(&*old).count()
        };
        let grown = (found.min(most) as u64).saturating_mul(new.len() as u64);
        self.spend((s.len() as u64).saturating_add(grown) / 32)?;
        Ok(Value::Str(s.replacen(&*old, &new, most).into()))
    }

    fn join(&self, all: &Value, by: &str) -> Result<Value, Fail> {
        let items = all.elements()?;
        let between = (items.len() as u64).saturating_mul(1 + by.len() as u64 / 32);
        self.spend(all.size().saturating_add(between))?;
        let mut out = String::new();
        for (i, v) in items.iter().enumerate() {
            if i > 0 {
                out.push_str(by);
            }
            v.write(&mut out);
        }
        Ok(Value::Str(out.into()))
    }

    /// `str.format`.
    fn format(&self, s: &str, mut args: Given) -> Result<Value, Fail> {
        let mut out = String::new();
        let (mut rest, mut place) = (s, 0);
        while let Some(i) = rest.find(['{', '}']) {
            out.push_str(&rest[..i]);
            let mark = &rest[i..i + 1];
            rest = &rest[i + 1..];
            if let Some(after) = rest.strip_prefix(mark) {
                out.push_str(mark);
                rest = after;
                continue;
            }
            let Some(end) = rest.find('}').filter(|_| mark == "{") else {
                return fail("single brace in a format");
            };
            let (name, how) = rest[..end].split_once(':').unwrap_or((&rest[..end], ""));
            rest = &rest[end + 1..];
            let v = if let Ok(i) = name.parse::<usize>() {
                args.plain.get(i).cloned()
            } else if name.is_empty() {
                place += 1;
                args.plain.get(place - 1).cloned()
            } else {
                let v = args.named.iter_mut().find(|(n, _)| *n == name);
                v.map(|(_, v)| v.clone())
            };
            let Some(v) = v else {
                return fail(format!("format without {name:?}"));
            };
            self.spend(1 + v.size())?;
            out.push_str(&spec(&v, how)?);
        }
        out.push_str(rest);
        self.text(out)
    }

    /// `format % values`.
    pub(super) fn percent(&self, s: &str, values: &Value) -> Result<Value, Fail> {
        let one = [values.clone()];
        let mut all = match values {
            Value::Tuple(l) => l.items.iter(),
            _ => one.iter(),
        };
        let mut out = String::new();
        let mut rest = s;
        while let Some(i) = rest.find('%') {
            out.push_str(&rest[..i]);
            rest = &rest[i + 1..];
            if let Some(after) = rest.strip_prefix('%') {
                out.push('%');
                rest = after;
                continue;
            }
            let Some(end) = rest.find(|c: char| c.is_alphabetic()) else {
                return fail("incomplete format");
            };
            let (how, after) = rest.split_at(end + 1);
            rest = after;
            let Some(v) = all.next() else {
                return fail("not enough values for the format");
            };
            self.spend(1 + v.size())?;
            // `%5s` aligns to the right, unlike `{:5}`.
            let how = match how.strip_prefix('-') {
                Some(left) => format!("<{left}"),
                None if how.starts_with(|c: char| c.is_ascii_digit() && c != '0') => {
                    format!(">{how}")
                }
                None => how.to_string(),
            };
            out.push_str(&spec(v, &how)?);
        }
        out.push_str(rest);
        if matches!(values, Value::Tuple(_)) && all.next().is_some() {
            return fail("too many values for the format");
        }
        self.text(out)
    }

    /// The value of an attribute such as `function.name` or `0`.
    fn path(&self, v: &Value, path: &Value) -> Result<Value, Fail> {
        if path.as_int().is_some() {
            return self.item(v, path);
        }
        let mut v = v.clone();
        for name in path.text().split('.') {
            self.spend(1)?;
            let key = name.parse().map_or_else(|_| Value::str(name), Value::Int);
            v = self.item(&v, &key)?;
        }
        Ok(v)
    }

    /// Sorts by `key`, as Jinja does: without regard to case unless `case`.
    fn sort(
        &self,
        items: Vec<Value>,
        case: bool,
        reverse: bool,
        key: impl Fn(&Value) -> Result<Value, Fail>,
    ) -> Result<Vec<Value>, Fail> {
        let mut size = 0u64;
        let mut keyed = Vec::with_capacity(items.len());
        for v in items {
            let mut k = key(&v)?;
            size = size.saturating_add(k.size());
            if let (false, Value::Str(s)) = (case, &k) {
                k = Value::str(&s.to_lowercase());
            }
            keyed.push((k, v));
        }
        let rounds = 1 + keyed.len().max(1).ilog2() as u64;
        self.spend(size.saturating_mul(2 * rounds))?;
        // An order between any two, or the sort may panic.
        for pair in keyed.windows(2) {
            pair[0].0.compare(&pair[1].0)?;
        }
        let number = |v: &Value| v.as_float().is_some_and(|f| !f.is_nan());
        if !keyed.iter().all(|(k, _)| number(k)) && !keyed.iter().all(|(k, _)| k.as_str().is_some())
        {
            return fail("sort of values that are neither all numbers nor all strings");
        }
        keyed.sort_by(|(a, _), (b, _)| {
            let order = a.compare(b).unwrap_or(Ordering::Equal);
            if reverse { order.reverse() } else { order }
        });
        Ok(keyed.into_iter().map(|(_, v)| v).collect())
    }

    pub(super) fn filter(
        &mut self,
        name: &str,
        v: Value,
        mut args: Given<'t>,
    ) -> Result<Value, Fail> {
        Ok(match name {
            "length" | "count" => {
                self.spend(if v.as_str().is_some() { v.size() } else { 1 })?;
                Value::Int(v.len()? as i64)
            }
            "string" => Value::Str(self.string(&v)?),
            "safe" => v,
            "tojson" => {
                let indent = args.int(0, "indent")?;
                let separators = match args.take(9, "separators") {
                    Some(Value::Tuple(l) | Value::List(l)) => match &l.items[..] {
                        [Value::Str(a), Value::Str(b)] => Some((a.clone(), b.clone())),
                        _ => return fail("separators must be two strings"),
                    },
                    _ => None,
                };
                let (item, key) = separators.unwrap_or_else(|| {
                    let item = if indent.is_some() { "," } else { ", " };
                    (item.into(), ": ".into())
                });
                let style = JsonStyle {
                    indent: indent.map(|n| n.clamp(0, 16) as usize),
                    ascii: args.flag(9, "ensure_ascii"),
                    sort: args.flag(9, "sort_keys"),
                    item,
                    key,
                };
                // Escapes and indents make it several times longer than the value.
                let each = 8 + (style.item.len() + style.key.len()) as u64 / 32;
                self.spend(v.size().saturating_mul(each))?;
                let mut out = String::new();
                style.write(&v, 0, &mut out)?;
                self.text(out)?
            }
            "default" | "d" => {
                let other = args.take(0, "default_value").unwrap_or(Value::str(""));
                let falsy = args.flag(1, "boolean");
                if matches!(v, Value::Undefined) || (falsy && !v.truth()) {
                    other
                } else {
                    v
                }
            }
            "trim" => {
                let set = args.text(0, "chars")?;
                let text = self.string(&v)?;
                strip(&text, "strip", set.as_ref().and_then(Value::as_str))
            }
            "lower" => Value::str(&self.string(&v)?.to_lowercase()),
            "upper" => Value::str(&self.string(&v)?.to_uppercase()),
            "capitalize" => Value::str(&capitalize(&self.string(&v)?)),
            "title" => {
                let starts = |c: char| c.is_whitespace() || "-({[<".contains(c);
                Value::str(&title(&self.string(&v)?, starts))
            }
            "replace" => {
                let old = args.take(0, "old").unwrap_or(Value::Undefined);
                let new = args.take(1, "new").unwrap_or(Value::Undefined);
                self.spend(old.size().saturating_add(new.size()))?;
                let text = self.string(&v)?;
                let count = args.int(2, "count")?;
                self.replace(&text, &old, &new, count)?
            }
            "escape" | "e" => {
                let text = self.string(&v)?;
                self.spend(v.size() * 5)?;
                let text = text.replace('&', "&amp;").replace('<', "&lt;");
                let text = text.replace('>', "&gt;").replace('\'', "&#39;");
                Value::Str(text.replace('"', "&#34;").into())
            }
            "indent" => {
                let width = args.take(0, "width").unwrap_or(Value::Int(4));
                let by = match &width {
                    Value::Str(s) => s.to_string(),
                    other => " ".repeat(other.as_int().unwrap_or(4).clamp(0, 1000) as usize),
                };
                let (first, blank) = (args.flag(1, "first"), args.flag(2, "blank"));
                let text = self.string(&v)?;
                let lines = text.matches('\n').count() as u64 + 1;
                self.spend(lines.saturating_mul(1 + by.len() as u64 / 32))?;
                let lines = text.split('\n').enumerate().map(|(i, line)| {
                    let skip = if i == 0 {
                        !first
                    } else {
                        line.is_empty() && !blank
                    };
                    if skip {
                        line.to_string()
                    } else {
                        format!("{by}{line}")
                    }
                });
                Value::Str(lines.collect::<Vec<_>>().join("\n").into())
            }
            "format" => {
                let values = Value::tuple(args.plain)?;
                self.percent(&v.text(), &values)?
            }
            "int" => {
                let default = args.take(0, "default").unwrap_or(Value::Int(0));
                let number = match &v {
                    Value::Str(s) => {
                        let s = s.trim().replace('_', "");
                        let float = || s.parse::<f64>().ok().filter(|f| f.is_finite());
                        s.parse().ok().or_else(|| float().map(|f| f as i64))
                    }
                    Value::Float(f) if f.is_finite() => Some(*f as i64),
                    other => other.as_int(),
                };
                number.map_or(default, Value::Int)
            }
            "float" => {
                let default = args.take(0, "default").unwrap_or(Value::Float(0.0));
                let number = match &v {
                    Value::Str(s) => s.trim().parse().ok(),
                    other => other.as_float(),
                };
                number.map_or(default, Value::Float)
            }
            "abs" => match &v {
                Value::Float(f) => Value::Float(f.abs()),
                other => match other.as_int().and_then(i64::checked_abs) {
                    Some(i) => Value::Int(i),
                    None => return fail(format!("abs of {}", v.kind())),
                },
            },
            "round" => {
                let digits = args.int(0, "precision")?.unwrap_or(0).clamp(-300, 300) as i32;
                let method = args.text(1, "method")?;
                let Some(f) = v.as_float() else {
                    return fail(format!("round of {}", v.kind()));
                };
                let scale = 10f64.powi(digits);
                Value::Float(match method.as_ref().and_then(Value::as_str) {
                    Some("ceil") => (f * scale).ceil() / scale,
                    Some("floor") => (f * scale).floor() / scale,
                    _ => (f * scale).round_ties_even() / scale,
                })
            }
            "items" => match &v {
                Value::Undefined => Value::list(Vec::new())?,
                Value::Dict(_) => self.call_method(&v, "items", args)?,
                _ => return fail(format!("items of {}", v.kind())),
            },
            _ => return self.list_filter(name, v, args),
        })
    }

    /// The filters that go through the elements.
    fn list_filter(&mut self, name: &str, v: Value, mut args: Given<'t>) -> Result<Value, Fail> {
        // Jinja does not look inside `None` for these.
        let choosy = name == "map" || name.starts_with("select") || name.starts_with("reject");
        let items = |run: &Self| {
            if choosy && !v.truth() {
                return Ok(Vec::new());
            }
            run.spend(1 + v.len()? as u64)?;
            v.elements()
        };
        Ok(match name {
            "list" => {
                let items = items(self)?;
                self.list(items)?
            }
            "first" => items(self)?.first().cloned().unwrap_or(Value::Undefined),
            "last" => items(self)?.last().cloned().unwrap_or(Value::Undefined),
            "join" => {
                let by = args.take(0, "d").unwrap_or(Value::str(""));
                let by = self.string(&by)?;
                match args.take(1, "attribute") {
                    None => self.join(&v, &by)?,
                    Some(path) => {
                        let each = items(self)?;
                        let each = each.iter().map(|v| self.path(v, &path));
                        let list = Value::list(each.collect::<Result<_, _>>()?)?;
                        self.join(&list, &by)?
                    }
                }
            }
            "reverse" => {
                let mut items = items(self)?;
                items.reverse();
                if v.as_str().is_some() {
                    return self.join(&Value::list(items)?, "");
                }
                self.list(items)?
            }
            "sort" => {
                let reverse = args.flag(0, "reverse");
                let case = args.flag(1, "case_sensitive");
                let path = args.take(2, "attribute");
                let items = items(self)?;
                let sorted = self.sort(items, case, reverse, |v| match &path {
                    Some(path) => self.path(v, path),
                    None => Ok(v.clone()),
                })?;
                self.list(sorted)?
            }
            "dictsort" => {
                let Value::Dict(_) = &v else {
                    return fail(format!("dictsort of {}", v.kind()));
                };
                let case = args.flag(0, "case_sensitive");
                let by = args.text(1, "by")?;
                let reverse = args.flag(2, "reverse");
                let place = (by.as_ref().and_then(Value::as_str) == Some("value")) as i64;
                let none = Given {
                    plain: Vec::new(),
                    named: Vec::new(),
                };
                let pairs = self.call_method(&v, "items", none)?.elements()?;
                let sorted =
                    self.sort(pairs, case, reverse, |v| self.item(v, &Value::Int(place)))?;
                self.list(sorted)?
            }
            "min" | "max" => {
                let sorted = self.sort(items(self)?, false, name == "max", |v| Ok(v.clone()))?;
                sorted.into_iter().next().unwrap_or(Value::Undefined)
            }
            "sum" => {
                let path = args.take(0, "attribute");
                let mut total = args.take(1, "start").unwrap_or(Value::Int(0));
                for v in items(self)? {
                    let v = match &path {
                        Some(path) => self.path(&v, path)?,
                        None => v,
                    };
                    total = self.math("+", &total, &v)?;
                }
                total
            }
            "unique" => {
                let mut kept: Vec<(Value, Value)> = Vec::new();
                for v in items(self)? {
                    let key = match &v {
                        Value::Str(s) => Value::str(&s.to_lowercase()),
                        _ => v.clone(),
                    };
                    self.spend((kept.len() as u64).saturating_mul(key.size()))?;
                    if !kept.iter().any(|(k, _)| k.equals(&key)) {
                        kept.push((key, v));
                    }
                }
                self.list(kept.into_iter().map(|(_, v)| v).collect())?
            }
            "map" => {
                let default = args.take(9, "default");
                let path = args.take(9, "attribute");
                let mut out = Vec::new();
                for v in items(self)? {
                    out.push(match &path {
                        Some(path) => match (self.path(&v, path)?, &default) {
                            (Value::Undefined, Some(d)) => d.clone(),
                            (v, _) => v,
                        },
                        None => {
                            let Some(filter) = args.plain.first() else {
                                return fail("map without a filter");
                            };
                            let given = Given {
                                plain: args.plain[1..].to_vec(),
                                named: args.named.clone(),
                            };
                            let filter = filter.text();
                            self.nested(|run| run.filter(&filter, v, given))?
                        }
                    });
                }
                self.list(out)?
            }
            "select" | "reject" | "selectattr" | "rejectattr" => {
                let by_attribute = name.ends_with("attr");
                let path = args.plain.first().cloned().filter(|_| by_attribute);
                let mut rest = args.plain.into_iter().skip(by_attribute as usize);
                let test = rest.next().map(|t| t.text());
                let given: Vec<Value> = rest.collect();
                let mut out = Vec::new();
                for v in items(self)? {
                    let subject = match &path {
                        Some(path) => self.path(&v, path)?,
                        None => v.clone(),
                    };
                    let yes = match &test {
                        Some(test) => self.test(test, &subject, &given)?,
                        None => subject.truth(),
                    };
                    if yes == name.starts_with("select") {
                        out.push(v);
                    }
                }
                self.list(out)?
            }
            other => return fail(format!("filter {other:?} is not supported")),
        })
    }

    pub(super) fn test(&self, name: &str, v: &Value, args: &[Value]) -> Result<bool, Fail> {
        let other = || match args.first() {
            Some(a) => Ok(a),
            None => fail(format!("test {name:?} needs a value")),
        };
        let rest = |by: i64| match v.as_int() {
            Some(i) if by != 0 => Ok(i.checked_rem_euclid(by).unwrap_or(0)),
            _ => fail(format!("test {name:?} of {}", v.kind())),
        };
        Ok(match name {
            "defined" => !matches!(v, Value::Undefined),
            "undefined" => matches!(v, Value::Undefined),
            "none" => matches!(v, Value::None),
            "true" => matches!(v, Value::Bool(true)),
            "false" => matches!(v, Value::Bool(false)),
            "boolean" => matches!(v, Value::Bool(_)),
            "string" => v.as_str().is_some(),
            "integer" => matches!(v, Value::Int(_)),
            "float" => matches!(v, Value::Float(_)),
            "number" => v.as_float().is_some(),
            "mapping" => matches!(v, Value::Dict(_)),
            "iterable" | "sequence" => matches!(
                v,
                Value::Undefined
                    | Value::Str(_)
                    | Value::List(_)
                    | Value::Tuple(_)
                    | Value::Dict(_)
            ),
            "callable" => matches!(v, Value::Macro(_) | Value::Loop(_) | Value::Global(_) | Value::Method(_)),
            "odd" => rest(2)? == 1,
            "even" => rest(2)? == 0,
            "divisibleby" => rest(other()?.as_int().unwrap_or(0))? == 0,
            "lower" => is_case(&self.string(v)?, char::is_lowercase, char::is_uppercase),
            "upper" => is_case(&self.string(v)?, char::is_uppercase, char::is_lowercase),
            "in" => self.contains(other()?, v)?,
            "eq" | "equalto" | "==" => self.relation("==", v, other()?)?,
            "ne" | "!=" => self.relation("!=", v, other()?)?,
            "lt" | "lessthan" | "<" => self.relation("<", v, other()?)?,
            "le" | "<=" => self.relation("<=", v, other()?)?,
            "gt" | "greaterthan" | ">" => self.relation(">", v, other()?)?,
            "ge" | ">=" => self.relation(">=", v, other()?)?,
            "sameas" => match (v, other()?) {
                // Only constants are the same object for sure.
                (Value::Bool(a), Value::Bool(b)) => a == b,
                (Value::Bool(_), _) | (_, Value::Bool(_)) => false,
                (a, b) => self.relation("==", a, b)?,
            },
            _ => return fail(format!("test {name:?} is not supported")),
        })
    }
}

fn strip(s: &str, name: &str, set: Option<&str>) -> Value {
    let drop = |c: char| set.map_or(c.is_whitespace(), |set| set.contains(c));
    Value::str(match name {
        "lstrip" => s.trim_start_matches(drop),
        "rstrip" => s.trim_end_matches(drop),
        _ => s.trim_matches(drop),
    })
}

fn is_case(s: &str, wanted: fn(char) -> bool, other: fn(char) -> bool) -> bool {
    s.chars().any(wanted) && !s.chars().any(other)
}
