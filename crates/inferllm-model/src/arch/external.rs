//! An architecture in a JSON file, for `--arch`. It starts from one of those of this directory and says what changes: see
//! «Arquitectura externa» in `docs/ARQUITECTURAS.md`. The file is not trusted: what is not known in it is an error that
//! says where, and it cannot take the name of another architecture.

use super::{ALL, Arch, Keys, Names, qwen35};
use crate::model::{Activation, Config, Flow, NormKind};
use crate::source::Metadata;
use crate::source::config::{Windows, int, refuse};
use forja::io::Weights;
use forja::io::gguf::Value;
use forja::{Error, Result};
use serde_json::Value as Json;
use std::io::Read;
use std::path::Path;
use std::sync::Mutex;

/// Those that were loaded.
/// shortcut: they stay in memory until the program ends, free them if something loads many.
static LOADED: Mutex<Vec<&'static Arch>> = Mutex::new(Vec::new());

const MOST_BYTES: u64 = 64 << 10;
const MOST_RULES: usize = 64;
const MOST_LAYERS: usize = 4096;

pub(super) fn loaded() -> Vec<&'static Arch> {
    LOADED.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Reads an architecture from a JSON file, for the models that are opened from now on, and returns its name. The format
/// is in `docs/ARQUITECTURAS.md`.
///
/// Nobody has compared what it gives: a file can load well and write bad text, if for example it normalizes in another
/// order. Say it to whoever asked for it.
pub fn load_architecture(path: impl AsRef<Path>) -> Result<String> {
    let path = path.as_ref();
    let of = |why: String| Error::Format(format!("{}: {why}", path.display()));
    let mut text = Vec::new();
    let file = std::fs::File::open(path).map_err(|e| of(e.to_string()))?;
    file.take(MOST_BYTES + 1).read_to_end(&mut text).map_err(|e| of(e.to_string()))?;
    if text.len() as u64 > MOST_BYTES {
        return Err(of(format!("more than {MOST_BYTES} bytes")));
    }
    let json: Json = serde_json::from_slice(&text).map_err(|e| of(e.to_string()))?;
    let arch = read(&json).map_err(|e| of(if let Error::Format(why) = e { why } else { e.to_string() }))?;
    let mut all = LOADED.lock().unwrap_or_else(|e| e.into_inner());
    let same = |a: &&Arch| a.name == arch.name || a.hugging_face.iter().any(|h| arch.hugging_face.contains(h));
    if all.iter().any(same) {
        return Err(of(format!("{:?} is loaded already", arch.name)));
    }
    let arch: &'static Arch = Box::leak(Box::new(arch));
    all.push(arch);
    Ok(arch.name.into())
}

/// A value of the file, and where it is.
struct At<'a> {
    value: &'a Json,
    path: String,
}

impl<'a> At<'a> {
    fn bad<T>(&self, why: impl std::fmt::Display) -> Result<T> {
        let path = if self.path.is_empty() { "the file" } else { &self.path };
        Err(Error::Format(format!("{path}: {why}")))
    }
    /// Fails if it is not an object, or if it has something that is not in `known`.
    fn object(self, known: &[&str]) -> Result<At<'a>> {
        let Some(all) = self.value.as_object() else { return self.bad("not an object") };
        match all.keys().find(|k| *k != "note" && !known.contains(&k.as_str())) {
            Some(other) => self.bad(format!("unknown field {other:?}; it can have {}", known.join(", "))),
            None => Ok(self),
        }
    }
    fn get(&self, key: &str) -> Option<At<'a>> {
        let dot = if self.path.is_empty() { "" } else { "." };
        self.value.get(key).map(|value| At { value, path: format!("{}{dot}{key}", self.path) })
    }
    /// The object in `key`, or one with nothing.
    fn inner(&self, key: &str, known: &[&str]) -> Result<At<'a>> {
        static NONE: Json = Json::Null;
        match self.get(key) {
            Some(at) => at.object(known),
            None => Ok(At { value: &NONE, path: String::new() }),
        }
    }
    /// What `read` makes of `key`, if it is there.
    fn maybe<T>(&self, key: &str, read: impl Fn(At<'a>) -> Result<T>) -> Result<Option<T>> {
        self.get(key).map(read).transpose()
    }
    fn bool(self) -> Result<bool> {
        self.value.as_bool().map_or_else(|| self.bad("not true or false"), Ok)
    }
    fn count(self) -> Result<usize> {
        let n = self.value.as_u64().filter(|&n| n <= u32::MAX.into());
        n.map_or_else(|| self.bad("not a whole number"), |n| Ok(n as usize))
    }
    fn number(self) -> Result<f64> {
        self.value.as_f64().filter(|n| (*n as f32).is_finite()).map_or_else(|| self.bad("not a number"), Ok)
    }
    /// A name, which lives as long as the program.
    fn name(self) -> Result<&'static str> {
        let plain = |c: char| c.is_ascii_alphanumeric() || "_-.".contains(c);
        match self.value.as_str() {
            Some(s) if (1..=128).contains(&s.len()) && s.chars().all(plain) => Ok(Box::leak(s.to_string().into_boxed_str())),
            _ => self.bad("not a name of up to 128 letters, digits, dots, hyphens and underscores"),
        }
    }
    fn one_of<T: Copy>(self, known: &[(&str, T)]) -> Result<T> {
        match known.iter().find(|(name, _)| self.value == *name) {
            Some((_, value)) => Ok(*value),
            None => {
                let names: Vec<String> = known.iter().map(|(name, _)| format!("{name:?}")).collect();
                self.bad(format!("{} is not one of {}", self.value, names.join(", ")))
            }
        }
    }
    /// The names of an object of names, each with what it says of it.
    fn names(self) -> Result<Vec<(&'static str, &'static str)>> {
        let Some(all) = self.value.as_object() else { return self.bad("not an object") };
        let one = |key: &String| {
            let theirs = At { value: &key.as_str().into(), path: self.path.clone() }.name()?;
            Ok((theirs, self.get(key).expect("it is there").name()?))
        };
        all.keys().filter(|k| *k != "note").map(one).collect()
    }
}

/// What is done with a number of the metadata.
#[derive(Clone, Copy)]
enum Then {
    Nothing,
    Sqrt,
    Inverse,
    InverseSqrt,
}

/// `null`, a number, or the key of the metadata that has it.
enum Number {
    None,
    Fixed(f64),
    Key { key: &'static str, default: Option<Option<f64>>, then: Then },
}

impl Number {
    fn read(at: At) -> Result<Number> {
        if at.value.is_null() {
            return Ok(Number::None);
        }
        if !at.value.is_object() {
            return at.number().map(Number::Fixed);
        }
        let at = at.object(&["key", "default", "as"])?;
        let Some(key) = at.maybe("key", At::name)? else { return at.bad("no key") };
        let default = at.maybe("default", |d| if d.value.is_null() { Ok(None) } else { d.number().map(Some) })?;
        let known = [("sqrt", Then::Sqrt), ("inverse", Then::Inverse), ("inverse_sqrt", Then::InverseSqrt)];
        let then = at.maybe("as", |a| a.one_of(&known))?.unwrap_or(Then::Nothing);
        Ok(Number::Key { key, default, then })
    }

    fn of(&self, k: &Keys) -> Result<Option<f64>> {
        let (found, then) = match self {
            Number::None => return Ok(None),
            Number::Fixed(n) => return Ok(Some(*n)),
            Number::Key { key, default, then } => match (k.get(key), default) {
                (Some(v), _) => (v.as_f64().ok_or_else(|| wrong(k, key, "is not a number"))?, then),
                (None, Some(Some(n))) => (*n, then),
                (None, Some(None)) => return Ok(None),
                (None, None) => return Err(wrong(k, key, "is not in the model, and has no default")),
            },
        };
        Ok(Some(match then {
            Then::Nothing => found,
            Then::Sqrt => found.sqrt(),
            Then::Inverse => 1.0 / found,
            Then::InverseSqrt => 1.0 / found.sqrt(),
        }))
    }

    /// A factor or a limit, which has to be more than 0.
    fn factor(&self, k: &Keys, what: &str) -> Result<Option<f32>> {
        match self.of(k)?.map(|n| n as f32) {
            Some(n) if !(n > 0.0 && n.is_finite()) => Err(Error::Format(format!("{what} of {} is {n}", k.arch.name))),
            n => Ok(n),
        }
    }
}

fn wrong(k: &Keys, key: &str, why: &str) -> Error {
    Error::Format(format!("{}.{key} {why}", k.arch.name))
}

/// Which layers a rule is for.
enum Which {
    /// Those with the number `at` in each group of `every`.
    Every(usize, usize),
    /// From the first to the last, both included.
    Range(usize, usize),
    /// Those that a list of the metadata marks.
    Marked(&'static str),
}

/// What may change from a layer to another.
struct Each {
    linear: Option<bool>,
    rotates: Option<bool>,
    window: Option<Number>,
}

impl Each {
    fn read(at: &At) -> Result<Each> {
        Ok(Each {
            linear: at.maybe("kind", |a| a.one_of(&[("attention", false), ("linear", true)]))?,
            rotates: at.maybe("rotate", At::bool)?,
            window: at.maybe("window", Number::read)?,
        })
    }
}

const EACH: [&str; 3] = ["kind", "rotate", "window"];

/// What the file changes of the configuration that its base makes. `None` is as in the base.
pub(crate) struct Plan {
    flow: Option<Flow>,
    norm: Option<NormKind>,
    norm_before: Option<bool>,
    named_by_place: Option<bool>,
    activation: Option<Activation>,
    gated: Option<bool>,
    embd_scale: Option<Number>,
    residual_scale: Option<Number>,
    score_scale: Option<Number>,
    score_cap: Option<Number>,
    clamp: Option<Number>,
    logit_scale: Option<Number>,
    logit_cap: Option<Number>,
    layer: Each,
    rules: Vec<(Which, Each)>,
    /// Keys of GGUF, and those of `config.json` with the same.
    pub keys: Vec<(&'static str, &'static str)>,
}

/// The tensors that the layers of the usual graph have, and those of the linear attention.
const TENSORS: [&str; 24] = [
    "attn_norm", "attn_q", "attn_k", "attn_v", "attn_qkv", "attn_output", "attn_q_norm", "attn_k_norm", "post_attention_norm",
    "ffn_norm", "ffn_gate", "ffn_up", "ffn_gate_up", "ffn_down", "ffn_gate_inp", "post_ffw_norm", "attn_gate", "ssm_alpha",
    "ssm_beta", "ssm_out", "ssm_conv1d", "ssm_norm", "ffn_gate_inp_shexp", "ffn_down_shexp",
];
const OUTSIDE: [&str; 3] = ["token_embd", "output_norm", "output"];

fn read(file: &Json) -> Result<Arch> {
    let at = At { value: file, path: String::new() };
    let at = at.object(&[
        "version", "name", "base", "hugging_face", "interleaved", "same_rows", "input", "layer", "layers", "output", "root", "tensors", "keys",
    ])?;
    match at.maybe("version", At::count)? {
        Some(1) => {}
        Some(n) => return at.bad(format!("version {n}, and this program reads version 1")),
        None => return at.bad("no version"),
    }
    let Some(name) = at.maybe("name", At::name)? else { return at.bad("no name") };
    if ALL.iter().any(|a| a.name == name) {
        return at.bad(format!("{name:?} is the name of a built-in architecture"));
    }
    let base = at.maybe("base", |b| {
        let found = ALL.into_iter().find(|a| b.value == a.name);
        // Their graphs are others.
        let apart = ["mamba", "mamba2", "rwkv7", "granitehybrid", "falcon-h1", "jamba", "dory2"];
        match found.filter(|a| !a.both_ways && !apart.contains(&a.name)) {
            Some(arch) => Ok(arch),
            None => b.bad(format!("{} is not an architecture to start from", b.value)),
        }
    })?;
    let Some(base) = base else { return at.bad("no base: say \"llama\" to start from the usual one") };

    let hugging_face = at.maybe("hugging_face", |h| {
        let Some(all) = h.value.as_array().filter(|a| a.len() <= 16) else { return h.bad("not a list of up to 16 names") };
        let one = |(i, value)| {
            let here = At { value, path: format!("{}[{i}]", h.path) };
            let taken = |a: &&Arch| a.hugging_face.iter().any(|n| value == n) || a.outer.is_some_and(|(n, _)| value == n);
            match ALL.iter().any(taken) {
                true => here.bad(format!("{value} is of a built-in architecture")),
                false => here.name(),
            }
        };
        all.iter().enumerate().map(one).collect::<Result<Vec<_>>>()
    })?;

    let input = at.inner("input", &["scale"])?;
    let output = at.inner("output", &["scale", "cap"])?;
    let layer = at.inner("layer", &["flow", "norm", "feed", "attention", "residual"])?;
    let norm = layer.inner("norm", &["kind", "before", "before_feed", "offset"])?;
    let feed = layer.inner("feed", &["activation", "gated"])?;
    let attention = layer.inner("attention", &["kind", "rotate", "window", "scale", "cap", "clamp"])?;
    let residual = layer.inner("residual", &["scale"])?;

    let rules = at.maybe("layers", |r| {
        let Some(all) = r.value.as_array().filter(|a| a.len() <= MOST_RULES) else {
            return r.bad(format!("not a list of up to {MOST_RULES} rules"));
        };
        let one = |(i, value)| {
            let at = At { value, path: format!("{}[{i}]", r.path) };
            let at = at.object(&["every", "at", "from", "to", "marked", "attention"])?;
            let number = |key: &str| at.maybe(key, At::count);
            let which = match (number("every")?, number("at")?, number("from")?, number("to")?, at.maybe("marked", At::name)?) {
                (Some(every), Some(n), None, None, None) if n < every => Which::Every(every, n),
                (None, None, Some(from), Some(to), None) if from <= to => Which::Range(from, to),
                (None, None, None, None, Some(key)) => Which::Marked(key),
                _ => return at.bad("needs \"every\" and a smaller \"at\", or \"from\" and a \"to\" not before it, or \"marked\""),
            };
            Ok((which, Each::read(&at.inner("attention", &EACH)?)?))
        };
        all.iter().enumerate().map(one).collect::<Result<Vec<_>>>()
    })?;

    let tensors = at.maybe("tensors", |t| {
        let path = t.path.clone();
        let all = t.names()?;
        match all.iter().find(|(_, ours)| !TENSORS.contains(ours) && !OUTSIDE.contains(ours)) {
            Some((theirs, ours)) => Err(Error::Format(format!("{path}.{theirs}: no tensor is called {ours:?}"))),
            None => Ok(all),
        }
    })?;
    let (outside, inside): (Vec<_>, Vec<_>) = tensors.unwrap_or_default().into_iter().partition(|(_, n)| OUTSIDE.contains(n));
    let keys = at.maybe("keys", At::names)?.unwrap_or_default();
    let flows = [("serial", Flow::Serial), ("parallel", Flow::Parallel), ("parallel_two_norms", Flow::ParallelTwoNorms)];
    // With the names that `config.json` gives them.
    let activations: [(&str, (Activation, &[&str])); 5] = [
        ("silu", (Activation::Silu, &["silu", "swish"])),
        ("gelu_tanh", (Activation::Gelu, &["gelu_new", "gelu_pytorch_tanh"])),
        ("gelu", (Activation::GeluErf, &["gelu"])),
        ("relu", (Activation::Relu, &["relu"])),
        ("relu2", (Activation::Relu2, &["relu2"])),
    ];
    let activation = feed.maybe("activation", |a| a.one_of(&activations))?;
    let plan = Plan {
        flow: layer.maybe("flow", |f| f.one_of(&flows))?,
        norm: norm.maybe("kind", |n| n.one_of(&[("rms", NormKind::Rms), ("layer", NormKind::Layer), ("plain", NormKind::Plain)]))?,
        norm_before: norm.maybe("before", At::bool)?,
        named_by_place: norm.maybe("before_feed", |n| n.one_of(&[("ffn_norm", false), ("post_attention_norm", true)]))?,
        activation: activation.map(|a| a.0),
        gated: feed.maybe("gated", At::bool)?,
        embd_scale: input.maybe("scale", Number::read)?,
        residual_scale: residual.maybe("scale", Number::read)?,
        score_scale: attention.maybe("scale", Number::read)?,
        score_cap: attention.maybe("cap", Number::read)?,
        clamp: attention.maybe("clamp", Number::read)?,
        logit_scale: output.maybe("scale", Number::read)?,
        logit_cap: output.maybe("cap", Number::read)?,
        layer: Each::read(&attention)?,
        rules: rules.unwrap_or_default(),
        keys,
    };
    let own_windows = plan.each().any(|each| each.window.is_some());
    let eps = plan.keys.iter().find(|(ours, _)| [super::LAYER_EPS, super::RMS_EPS].contains(ours));
    let first = |own: Vec<(&'static str, &'static str)>| -> Names { Box::leak(own.into_boxed_slice()) };
    Ok(Arch {
        name,
        hugging_face: Box::leak(hugging_face.unwrap_or_default().into_boxed_slice()),
        outer: None,
        interleaved: at.maybe("interleaved", At::bool)?.unwrap_or(base.interleaved),
        same_rows: at.maybe("same_rows", At::bool)?.unwrap_or(base.same_rows),
        activations: match activation {
            Some((_, names)) => Box::leak(Box::new([("hidden_act", names), ("hidden_activation", names)])),
            None => base.activations,
        },
        norm_eps: match (eps, plan.norm) {
            (Some(&(ours, theirs)), _) => (theirs, ours),
            (None, None) => base.norm_eps,
            (None, Some(NormKind::Rms)) => (base.norm_eps.0, super::RMS_EPS),
            (None, Some(_)) => (base.norm_eps.0, super::LAYER_EPS),
        },
        partial_rope: true,
        windows: if own_windows { windows } else { base.windows },
        root: at.maybe("root", At::name)?.unwrap_or(base.root),
        layer: Box::leak([&[first(inside)], base.layer].concat().into_boxed_slice()),
        outside: first([&outside[..], base.outside].concat()),
        norm_offset: norm.maybe("offset", At::number)?.map_or(base.norm_offset, |n| n as f32),
        plan: Some(Box::leak(Box::new(plan))),
        ..*base
    })
}

/// What `config.json` says of the windows. Which layers have them is for the file: see [`Plan::check_kinds`].
fn windows(config: &Json, _: usize) -> Result<Windows> {
    let each = config["layer_types"].as_array();
    let each = each.map(|kinds| kinds.iter().map(|k| k == "sliding_attention").collect());
    Ok(int(config, "sliding_window").map(|window| (window, each)))
}

impl Plan {
    /// Before anything is reserved for the layers.
    pub fn check_layers(&self, k: &Keys) -> Result<()> {
        match k.int("block_count")? {
            1..=MOST_LAYERS => Ok(()),
            n => Err(wrong(k, "block_count", &format!("is {n}, and not from 1 to {MOST_LAYERS}"))),
        }
    }

    /// The configuration `c` of the base with the changes of the file.
    pub fn apply(&self, mut c: Config, k: &Keys) -> Result<Config> {
        if k.num(k.arch.norm_eps.1).is_none() {
            return Err(wrong(k, k.arch.norm_eps.1, "is not in the model"));
        }
        c.flow = self.flow.unwrap_or(c.flow);
        c.norm = self.norm.unwrap_or(c.norm);
        c.norm_before = self.norm_before.unwrap_or(c.norm_before);
        c.named_by_place = self.named_by_place.unwrap_or(c.named_by_place);
        c.activation = self.activation.unwrap_or(c.activation);
        c.gated = self.gated.unwrap_or(c.gated);
        for (number, to, what) in [
            (&self.embd_scale, &mut c.embd_scale, "input.scale"),
            (&self.residual_scale, &mut c.residual_scale, "layer.residual.scale"),
            (&self.score_scale, &mut c.score_scale, "layer.attention.scale"),
            (&self.score_cap, &mut c.score_cap, "layer.attention.cap"),
            (&self.clamp, &mut c.clamp, "layer.attention.clamp"),
            (&self.logit_scale, &mut c.logit_scale, "output.scale"),
            (&self.logit_cap, &mut c.logit_cap, "output.cap"),
        ] {
            if let Some(number) = number {
                *to = number.factor(k, what)?;
            }
        }
        let marks = |key: &str, i: usize| match k.get(key) {
            Some(Value::Array(each)) if each.len() >= c.layers => {
                each[i].as_bool().ok_or_else(|| wrong(k, key, "is not a list of true and false"))
            }
            _ => Err(wrong(k, key, "is not a list with a value for each layer")),
        };
        let mut linear = None;
        for i in 0..c.layers {
            let mut rule = None;
            for (which, each) in &self.rules {
                let on = match *which {
                    Which::Every(every, at) => i % every == at,
                    Which::Range(from, to) => (from..=to).contains(&i),
                    Which::Marked(key) => marks(key, i)?,
                };
                if on {
                    rule = Some(each);
                    break;
                }
            }
            if let Some(window) = rule.and_then(|r| r.window.as_ref()).or(self.layer.window.as_ref()) {
                // Zero is llama.cpp's way to say that there is none.
                c.windows[i] = match window.of(k)?.filter(|&w| w != 0.0) {
                    Some(w) if w < 1.0 || w > u32::MAX.into() || w.fract() != 0.0 => {
                        return Err(Error::Format(format!("a window of {w} in {}", c.arch)));
                    }
                    w => w.map(|w| w as usize),
                };
            }
            if let Some(rotates) = rule.and_then(|r| r.rotates).or(self.layer.rotates) {
                c.unrotated[i] = !rotates;
            }
            if let Some(on) = rule.and_then(|r| r.linear).or(self.layer.linear) {
                linear.get_or_insert_with(|| vec![false; c.layers])[i] = on;
            }
        }
        if let Some(linear) = linear {
            c.delta = if linear.contains(&true) { Some((qwen35::shape(k)?, linear)) } else { None };
        }
        Ok(c)
    }

    fn each(&self) -> impl Iterator<Item = &Each> {
        self.rules.iter().map(|(_, each)| each).chain([&self.layer])
    }

    /// Whether the kinds of layers of `config.json` are those that the file gives.
    pub fn check_kinds(&self, config: &Json, metadata: &Metadata) -> Result<()> {
        if !self.each().any(|each| each.window.is_some() || each.linear.is_some()) {
            // It is for the base to say, which has checked them.
            return Ok(());
        }
        let Some(kinds) = config["layer_types"].as_array() else { return Ok(()) };
        let c = Config::from_metadata(metadata)?;
        let kind = |i: usize| match (&c.delta, c.windows[i]) {
            (Some((_, linear)), _) if linear[i] => "linear_attention",
            (_, Some(_)) => "sliding_attention",
            (_, None) => "full_attention",
        };
        match (0..c.layers).find(|&i| kinds.get(i).is_none_or(|k| k != kind(i))) {
            Some(i) => refuse(&format!("layer {i} of the kind {}, and {} for {},", kinds.get(i).unwrap_or(&Json::Null), kind(i), c.arch)),
            None => Ok(()),
        }
    }

    /// Whether the tensors have the sizes that the configuration says, before reading any.
    pub fn check_shapes(w: &Weights, c: &Config) -> Result<()> {
        let bad = |why: String| Err(Error::Format(format!("{}: {why}", c.arch)));
        let (heads, kv_heads) = (c.heads * c.head_dim, c.kv_heads * c.head_dim);
        if heads == 0 || kv_heads == 0 || !c.heads.is_multiple_of(c.kv_heads) || c.rope.dims > c.head_dim || !c.rope.dims.is_multiple_of(2) {
            let of = (c.heads, c.kv_heads, c.head_dim, c.rope.dims);
            return bad(format!("{} heads, {} of keys, of {} values, of which {} rotate", of.0, of.1, of.2, of.3));
        }
        // The width of the feed-forward layer `i`, by the matrix that leaves it.
        let wide = |i| {
            let down = w.info(&format!("blk.{i}.ffn_down.weight"));
            down.and_then(|down| down.shape.get(1).copied()).unwrap_or(0)
        };
        for name in w.names() {
            let (module, end) = name.rsplit_once('.').unwrap_or((name, ""));
            let (layer, module) = match module.strip_prefix("blk.").and_then(|m| m.split_once('.')) {
                Some((i, module)) => (i.parse::<usize>().ok().filter(|&i| i < c.layers), module),
                None => (None, module),
            };
            let linear = c.delta.as_ref().is_some_and(|(_, on)| layer.is_some_and(|i| on[i]));
            // Zero is any size.
            let (rows, columns) = match module {
                "token_embd" | "output" => (0, c.embd),
                "output_norm" | "attn_norm" | "post_attention_norm" | "ffn_norm" | "post_ffw_norm" => (c.embd, 1),
                // With a gate for each value.
                "attn_q" => (heads * if c.delta.is_some() { 2 } else { 1 }, c.embd),
                "attn_k" | "attn_v" => (kv_heads, c.embd),
                "attn_qkv" if !linear => (heads + 2 * kv_heads, c.embd),
                "attn_output" => (c.embd, heads),
                "ffn_gate" => (layer.map_or(0, wide), c.embd),
                "ffn_up" | "ffn_gate_up" => {
                    // With the gate in the same matrix.
                    let joined = module == "ffn_gate_up"
                        || (c.gated && layer.is_some_and(|i| !w.contains(&format!("blk.{i}.ffn_gate.weight"))));
                    (layer.map_or(0, wide) * if joined { 2 } else { 1 }, c.embd)
                }
                "ffn_down" => (c.embd, 0),
                _ => continue,
            };
            let Some(shape) = w.info(name).map(|i| i.shape) else { continue };
            let columns = if end == "bias" { 1 } else { columns };
            let got = (shape.first().copied().unwrap_or(0), shape.iter().skip(1).product::<usize>());
            if (rows != 0 && got.0 != rows) || (columns != 0 && got.1 != columns) {
                let any = |n: usize| if n == 0 { "any".into() } else { n.to_string() };
                return bad(format!("{name} is {shape:?}, and not [{}, {}]", any(rows), any(columns)));
            }
        }
        Ok(())
    }
}
