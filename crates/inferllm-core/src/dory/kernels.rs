//! What a gated delta product of Dory 2.0 computes around its matrices, in few launches on the GPUs:
//! `kernels.c` for CUDA, HIP and OpenCL, and WGSL for the others. As forja's operations they are about
//! forty for each layer and token, and a token of the 4B goes through 56 of these layers.
//!
//! Every function returns `None` where there is no kernel, as on the CPU. `dory.rs` has the same made
//! of operations, which is what the tests compare with.

use super::ProductShape;
use forja::custom::{Kernel, Wgsl};
use forja::{DType, Tensor};
use std::sync::LazyLock;

/// Values of a key at most: `KEY` in the kernels.
const KEY: usize = 64;
/// Rows up to which a kernel that does some work again is faster than several that do not.
pub const FEW_ROWS: usize = 8;
/// Items of a group, and values that its keys have at most, in the kernels.
const GROUP: usize = 256;
const KEYS: usize = 1024;
const SOURCE: &str = include_str!("kernels.c");
/// Written by `scripts/build_ptx.py`.
const PTX: &str = include_str!("../../assets/dory.ptx");

/// The exponential of a large number may not be infinite in WGSL, so it is never asked for.
const FUNCTIONS: &str = "
fn soft(x: f32) -> f32 { let e = exp(-abs(x)); return select(1.0, e, x < 0.0) / (1.0 + e); }
fn silu(x: f32) -> f32 { return x * soft(x); }
";

fn kernel(name: &str, inputs: usize, functions: &str, body: &str) -> Kernel {
    Kernel {
        name: name.into(),
        cpu: None,
        wgsl: Some(Wgsl {
            output: "f32".into(),
            inputs: vec!["f32".into(); inputs],
            body: body.into(),
            functions: format!("{FUNCTIONS}{functions}"),
        }),
        c: Some(SOURCE.into()),
        ptx: Some(PTX.into()),
    }
}

/// As in `kernels.c`.
const SIZES: &str = "
let time = param(0u); let heads = param(1u); let of_keys = param(2u); let m = param(3u);
let dk = param(4u); let dv = param(5u); let before = param(6u) - 1u;
let nv = m * heads * dv; let nk = m * of_keys * dk; let n = nv + nk + of_keys * dk; let memory = heads * dk * dv;
";
/// As `input` in `kernels.c`: `a` is what the sequence keeps, `b` the values, `c` the keys and `d` the queries.
const INPUT: &str = "
struct Sizes { memory: u32, before: u32, n: u32, nv: u32, nk: u32 }
fn input(r: u32, c0: u32, z: Sizes) -> f32 {
    if (r < z.before) { return a[z.memory + r * z.n + c0]; }
    let row = r - z.before;
    if (c0 < z.nv) { return b[row * z.nv + c0]; }
    let at = c0 - z.nv;
    if (at < z.nk) { return c[row * z.nk + at]; }
    return d[row * (z.n - z.nv - z.nk) + at - z.nk];
}
";
static STEP: LazyLock<Kernel> = LazyLock::new(|| Kernel { wgsl: None, ..kernel("dory_step", 7, "", "") });
static STEPS: LazyLock<Kernel> = LazyLock::new(|| Kernel { wgsl: None, ..kernel("dory_steps", 7, "", "") });

// The other GPUs have no memory of the group here, so they do the convolution first: its keys are for several heads.

static MIX: LazyLock<Kernel> = LazyLock::new(|| {
    let body = "let z = Sizes(memory, before, n, nv, nk);
let r = i / n; let at = i % n;
if (r >= time) { o[i] = input(r, at, z); return; }
var y = 0.0;
for (var u = 0u; u <= before; u++) { y += input(r + u, at, z) * e[2u * heads + at * (before + 1u) + u]; }
o[i] = silu(y);";
    Kernel { c: None, ptx: None, ..kernel("dory_mix", 5, INPUT, &format!("{SIZES}{body}")) }
});

/// Its loops have a fixed end, which leaves the arrays in registers.
/// `a` is what the sequence keeps, `b` what [`MIX`] gives, `c` dt and a, `d` alpha and `e` beta.
static AFTER_MIX: LazyLock<Kernel> = LazyLock::new(|| {
    let body = "if (i < before * n) { o[memory + i] = b[time * n + i]; }
if (i >= heads * dv) { return; }
let head = i / dv; let j = i % dv; let start = head * dk * dv + j;
var s: array<f32, 64>;
var k: array<f32, 64>;
for (var u = 0u; u < 64u; u++) { s[u] = select(0.0, a[start + min(u, dk - 1u) * dv], u < dk); }
for (var t = 0u; t < time; t++) {
    let x = d[t * heads + head] + c[head];
    var keep = exp((max(x, 0.0) + log(1.0 + exp(-abs(x)))) * c[heads + head]);
    for (var r = 0u; r <= m; r++) {
        let row = t * n + nv + (r * of_keys + head / (heads / of_keys)) * dk;
        var dot = 0.0; var sum = 0.0;
        for (var u = 0u; u < 64u; u++) { let y = select(0.0, b[row + min(u, dk - 1u)], u < dk); k[u] = y; dot += y * s[u]; sum += y * y; }
        if (r == m) {
            o[memory + before * n + t * heads * dv + i] = dot / sqrt((sum + 1e-6) * f32(dk));
            break;
        }
        let unit = 1.0 / sqrt(sum + 1e-6);
        let value = b[t * n + (r * heads + head) * dv + j];
        let change = (value - keep * unit * dot) * unit * soft(e[(t * m + r) * heads + head]);
        for (var u = 0u; u < 64u; u++) { s[u] = k[u] * change + keep * s[u]; }
        keep = 1.0;
    }
}
for (var u = 0u; u < 64u; u++) { if (u < dk) { o[start + u * dv] = s[u]; } }";
    Kernel { c: None, ptx: None, ..kernel("dory_after_mix", 5, "", &format!("{SIZES}{body}")) }
});

static GATE: LazyLock<Kernel> = LazyLock::new(|| {
    kernel(
        "dory_gate",
        3,
        "",
        "let n = param(1u); let first = i / n * n; let at = param(3u);
var sum = 0.0;
for (var u = first; u < first + n; u++) { let z = a[at + u] * silu(b[u]); sum += z * z; }
o[i] = a[at + i] * silu(b[i]) / sqrt(sum / f32(n) + bitcast<f32>(param(2u))) * c[i % param(0u)];",
    )
});

static GATES: LazyLock<Kernel> = LazyLock::new(|| Kernel { wgsl: None, ..kernel("dory_gates", 3, "", "") });

static ADD: LazyLock<Kernel> = LazyLock::new(|| kernel("dory_add", 3, "", "o[i] = a[i] + b[i] * c[i % param(0u)];"));

static ADD_TWO: LazyLock<Kernel> = LazyLock::new(|| Kernel { wgsl: None, ..kernel("dory_add_two", 5, "", "") });

static NORM: LazyLock<Kernel> = LazyLock::new(|| Kernel { wgsl: None, ..kernel("dory_norm", 4, "", "") });

static SUM: LazyLock<Kernel> = LazyLock::new(|| kernel("dory_sum", 3, "", "o[i] = a[i] + b[i] + c[i % param(0u)];"));

static UP: LazyLock<Kernel> = LazyLock::new(|| Kernel { wgsl: None, ..kernel("dory_up", 5, "", "") });

static SQUARE: LazyLock<Kernel> =
    LazyLock::new(|| kernel("dory_square", 1, "", "let y = max(a[i], 0.0); o[i] = y * y;"));

fn launch(k: &Kernel, inputs: &[&Tensor], params: &[usize], shape: &[usize]) -> Option<Tensor> {
    if inputs.iter().any(|t| t.dtype() != DType::F32) {
        return None;
    }
    let params: Vec<u32> = params.iter().map(|&p| p as u32).collect();
    Tensor::launch(k, inputs, &params, shape, DType::F32)
}

/// What [`step`] gives.
pub struct Step {
    /// What the product keeps of the sequence, and what the heads answer from value `at` on, `[time, heads * value]`.
    pub all: Tensor,
    pub at: usize,
}

/// What the heads answer to some tokens. `inputs`: the products of the values, the keys and the queries. `fixed`: `ssm_dt`,
/// `ssm_a` and the convolution, one after another. `kept`: the `all` of the last call, or its first `at` values.
pub fn step(kept: &Tensor, [v, k, q]: [&Tensor; 3], fixed: &Tensor, [alpha, beta]: [&Tensor; 2], c: &ProductShape) -> Option<Step> {
    // The heads of a group of items, with their keys: `dory_step` holds these together.
    let shared = (GROUP / c.value + 2).div_ceil(c.heads / c.key_heads) + 1;
    if c.key > KEY || shared.min(c.key_heads) * c.key > KEYS {
        return None;
    }
    let time = v.shape()[0];
    let params = [time, c.heads, c.key_heads, c.count, c.key, c.value, c.kernel];
    let at = c.kept();
    let shape = [at + time * c.heads * c.value];
    // `dory_steps` has these sizes only: the others go token by token.
    let many = time > FEW_ROWS && (c.key, c.value, c.count, c.kernel) == (KEY, 32, 3, 4);
    let whole = launch(if many { &STEPS } else { &STEP }, &[kept, v, k, q, fixed, alpha, beta], &params, &shape);
    let all = whole.or_else(|| {
        let mixed = launch(&MIX, &[kept, v, k, q, fixed], &params, &[(time + c.kernel - 1) * c.channels()])?;
        launch(&AFTER_MIX, &[kept, &mixed, fixed, alpha, beta], &params, &shape)
    })?;
    Some(Step { all, at })
}

/// What the heads answer times `silu(gate)`, normalized in groups of `together` values and scaled. With a few rows every
/// value adds up its group. `None` also where there is nothing faster than forja's operations.
pub fn gate(y: &Step, gate: &Tensor, scale: &Tensor, together: usize, eps: f32) -> Option<Tensor> {
    let params = [gate.shape()[1], together, eps.to_bits() as usize, y.at];
    let kernel = match gate.shape()[0] <= FEW_ROWS {
        true => &GATE,
        false if (GROUP..=4 * GROUP).contains(&together) => &GATES,
        false => return None,
    };
    launch(kernel, &[&y.all, gate, scale], &params, gate.shape())
}

/// `x + y * gate`, with a `gate` for all the rows.
fn add(x: &Tensor, y: &Tensor, gate: &Tensor) -> Tensor {
    launch(&ADD, &[x, y, gate], &[gate.len()], x.shape()).unwrap_or_else(|| x + &(y * gate))
}

/// A state and what a layer adds to it, `y * gate`. With a few rows the sum waits, as each launch costs more than its work:
/// the next normalization does it on the way, and the next sum adds two.
pub struct State {
    x: Tensor,
    more: Option<[Tensor; 2]>,
}

impl State {
    pub fn new(x: Tensor) -> State {
        State { x, more: None }
    }

    /// The sum.
    pub fn whole(&mut self) -> &Tensor {
        if let Some([y, gate]) = self.more.take() {
            self.x = add(&self.x, &y, &gate);
        }
        &self.x
    }

    pub fn rms_norm(&mut self, scale: &Tensor, eps: f32) -> Tensor {
        let n = scale.len();
        if let Some([y, gate]) = &self.more
            && n.is_multiple_of(GROUP)
            && let Some(done) = launch(&NORM, &[&self.x, y, gate, scale], &[n, eps.to_bits() as usize], self.x.shape())
        {
            return done;
        }
        self.whole().rms_norm(scale, eps)
    }

    pub fn add(&mut self, y: Tensor, gate: &Tensor) {
        if let Some([y1, gate1]) = &self.more
            && let Some(done) = launch(&ADD_TWO, &[&self.x, y1, gate1, &y, gate], &[gate.len()], self.x.shape())
        {
            (self.x, self.more) = (done, None);
            return;
        }
        self.whole();
        self.more = Some([y, gate.clone()]);
        if self.x.shape()[0] > FEW_ROWS {
            self.whole();
        }
    }
}

/// `x + y + shift`, with a `shift` for all the rows.
pub fn sum(x: &Tensor, y: &Tensor, shift: &Tensor) -> Tensor {
    launch(&SUM, &[x, y, shift], &[shift.len()], x.shape()).unwrap_or_else(|| &(x + y) + shift)
}

/// `h + (x * gate) w^T + shift`, with a `shift` for all the rows. Only for a few rows and a `w` in `Q8_0`.
pub fn up(h: &Tensor, x: &Tensor, gate: &Tensor, w: &Tensor, shift: &Tensor) -> Option<Tensor> {
    let ([rows, values], columns) = ([h.shape()[0], h.shape()[1]], x.shape()[1]);
    if rows > FEW_ROWS || w.dtype() != DType::Q8_0 || !values.is_multiple_of(GROUP) || ![256, 512].contains(&columns) {
        return None;
    }
    Tensor::launch(&UP, &[h, x, gate, w, shift], &[values as u32, columns as u32], h.shape(), DType::F32)
}

/// `relu(x)^2`.
pub fn square(x: &Tensor) -> Tensor {
    launch(&SQUARE, &[x], &[], x.shape()).unwrap_or_else(|| {
        let x = x.relu();
        &x * &x
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use forja::Device;
    use forja::io::Weight;

    fn device() -> Device {
        let id = std::env::var("FORJA_TEST_DEVICE").unwrap_or_else(|_| "cpu".into());
        Device::open(&id).unwrap()
    }

    /// Numbers from -1 to 1.
    fn noise(shape: &[usize], seed: usize, device: &Device) -> Tensor {
        let len = shape.iter().product::<usize>();
        let value = |i: usize| (i.wrapping_mul(2654435761).wrapping_add(seed * 977) % 100_003) as f32 / 50_001.5 - 1.0;
        Tensor::from_vec((0..len).map(value).collect(), shape, device)
    }

    #[test]
    fn a_product_and_what_goes_around_it() {
        let device = device();
        for k in [256, 512] {
            let [h, x, gate, shift] = [&[3, 768][..], &[3, k], &[k], &[768]].map(|shape| noise(shape, shape[0], &device));
            let w = Weight::from(noise(&[768, k], 7, &device)).convert(DType::Q8_0.into()).unwrap();
            let Weight::Tensor(raw) = &w else { panic!("it is a tensor") };
            let Some(got) = up(&h, &x, &gate, raw, &shift) else { return };
            let want = &(&h + &w.product(&(&x * &gate))) + &shift;
            let most = got.to_vec().iter().zip(want.to_vec()).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(most < 2e-5, "{k}: {most}");
        }
    }

    #[test]
    fn sums_that_wait() {
        let device = device();
        let [x, scale] = [noise(&[2, 768], 1, &device), noise(&[768], 2, &device)];
        let (mut state, mut want) = (State::new(x.clone()), x);
        for i in 3..8 {
            let [y, gate] = [noise(&[2, 768], i, &device), noise(&[768], 9 * i, &device)];
            want = &want + &(&y * &gate);
            state.add(y, &gate);
            let [got, want] = [state.rms_norm(&scale, 1e-5), want.rms_norm(&scale, 1e-5)].map(|t| t.to_vec());
            assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-5), "sum {i}");
        }
        assert!(state.whole().to_vec().iter().zip(want.to_vec()).all(|(a, b)| (a - b).abs() < 1e-5));
    }

    /// With the sizes of `dory_steps`, which the small model does not have.
    #[test]
    fn many_tokens_are_as_one_by_one() {
        let device = device();
        let c = ProductShape { heads: 10, key_heads: 2, key: 64, value: 32, kernel: 4, count: 3 };
        let (time, values, keys) = (45, 10 * 32, 2 * 64);
        let noise = |shape: &[usize], seed: usize| noise(shape, seed, &device);
        let [v, k, q] = [3 * values, 3 * keys, keys].map(|n| noise(&[time, n], n));
        let [alpha, beta] = [10, 30].map(|n| noise(&[time, n], n));
        let fixed = Tensor::cat(&[&noise(&[10], 1), &(&noise(&[10], 2) - 1.0), &noise(&[4 * c.channels()], 3)], 0);
        let run = |parts: &[usize]| {
            let (mut kept, mut from) = (Tensor::zeros(&[c.kept()], &device), 0);
            let (mut answers, mut gated) = (Vec::new(), Vec::new());
            for &t in parts {
                let part = |x: &Tensor| x.narrow(0, from, t);
                let y = step(&kept, [&part(&v), &part(&k), &part(&q)], &fixed, [&part(&alpha), &part(&beta)], &c)?;
                let all = y.all.to_vec();
                answers.extend_from_slice(&all[y.at..]);
                // A row is a single group.
                let open = noise(&[45, values], 4).narrow(0, from, t);
                let scale = noise(&[values], 5);
                let small = gate(&y, &open, &scale, values, 1e-5).unwrap_or_else(|| {
                    let y = y.all.narrow(0, y.at, t * values).reshape(&[t, values]);
                    open.swiglu(&y).rms_norm(&scale, 1e-5)
                });
                gated.extend(small.to_vec());
                kept = Tensor::from_vec(all[..y.at].to_vec(), &[y.at], &device);
                from += t;
            }
            answers.extend(kept.to_vec());
            answers.extend(gated);
            Some(answers)
        };
        let Some(want) = run(&[1; 45]) else { return };
        for parts in [&[45][..], &[1, 9, 2, 16, 17]] {
            let got = run(parts).unwrap();
            let most = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(got.len() == want.len() && most < 1e-5, "{parts:?}: {most}");
        }
    }

    #[test]
    fn the_ptx_is_of_this_source() {
        let step = |h: u64, &b: &u8| (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
        let hash = SOURCE.as_bytes().iter().fold(0xcbf2_9ce4_8422_2325, step);
        assert!(PTX.starts_with(&format!("// kernels.c {hash:016x}\n")), "run scripts/build_ptx.py");
    }
}
