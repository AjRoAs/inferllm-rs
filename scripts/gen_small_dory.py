"""Writes tests/data/small-dory: a tiny Dory 2.0 (`dory2`) in GGUF with random weights, and the logits
that its graph gives in f64. The graph is written here after llama.cpp's pull request 32766, whose
program gives the same: see docs/RESULTADOS.md.

Usage: python scripts/gen_small_dory.py   (needs nothing else)
"""

import json
import math
import pathlib
import random
import struct

target = pathlib.Path(__file__).parent.parent / "tests/data/small-dory"
VOCABULARY = 320
IDS = [(7 * i * i + 3 * i + 5) % 256 for i in range(32)]
PATTERN, INPUT, MIDDLE, OUTPUT, LOOPS, MOST = "M-M*-M*", 2, 3, 2, 3, 4
EMBD, HEADS, KV_HEADS, HEAD, FEED, EPS = 32, 4, 2, 8, 48, 1e-5
COND, ADAPTER = 16, 6
# Heads of the values, of the keys, sizes of a key and of a value, corrections for each token.
HV, HK, SK, SV, COUNT, KERNEL = 4, 2, 6, 10, 3, 4

random.seed(11)
tensors = {}


def put(name, shape, scale, middle=0.0):
    """Random weights as they are read: rounded to f32. A matrix is a list of rows."""
    draw = lambda: struct.unpack("f", struct.pack("f", random.gauss(middle, scale)))[0]
    rows = [[draw() for _ in range(shape[-1])] for _ in range(shape[0] if len(shape) > 1 else 1)]
    tensors[name] = (shape, rows if len(shape) > 1 else rows[0])


def linear(name, inputs, out, scale):
    put(f"{name}.weight", [out, inputs], scale)
    put(f"{name}.bias", [out], scale)


put("token_embd.weight", [VOCABULARY, EMBD], 1.0)
put("output.weight", [VOCABULARY, EMBD], 0.6)
put("output_norm.weight", [EMBD], 0.2, 1.0)
put("loop_entry_norm.weight", [EMBD], 0.2, 1.0)
put("state_alpha.weight", [EMBD], 0.4, 0.3)
linear("loop_cond_up", 2 * COND, COND, 0.3)
linear("loop_cond_down", COND, COND, 0.4)
for name in ["loop_entry_gamma", "loop_entry_beta", "loop_exit_gate", "loop_input_mix"]:
    linear(name, COND, EMBD, 0.15)
linear("state_update", EMBD, EMBD, 0.15)
for i, kind in enumerate(PATTERN):
    b = f"blk.{i}"
    put(f"{b}.attn_norm.weight", [EMBD], 0.2, 1.0)
    if i >= INPUT:
        for name in ["loop_gamma", "loop_beta", "loop_gate"]:
            linear(f"{b}.{name}", COND, EMBD, 0.15)
        linear(f"{b}.loop_adapter_gate", COND, ADAPTER, 0.4)
        put(f"{b}.loop_adapter_down.weight", [ADAPTER, EMBD], 0.2)
        put(f"{b}.loop_adapter_up.weight", [EMBD, ADAPTER], 0.3)
    shapes = {
        "-": dict(ffn_up=[FEED, EMBD], ffn_down=[EMBD, FEED]),
        "*": dict(
            attn_q=[HEADS * HEAD, EMBD], attn_k=[KV_HEADS * HEAD, EMBD], attn_v=[KV_HEADS * HEAD, EMBD],
            attn_output=[EMBD, HEADS * HEAD],
        ),
        "M": dict(
            attn_q=[HK * SK, EMBD], attn_k=[COUNT * HK * SK, EMBD], attn_v=[COUNT * HV * SV, EMBD],
            attn_gate=[HV * SV, EMBD], ssm_alpha=[HV, EMBD], ssm_beta=[COUNT * HV, EMBD], ssm_out=[EMBD, HV * SV],
        ),
    }[kind]
    for name, shape in shapes.items():
        # With larger ones the loops amplify the rounding of f32 over the tolerance of the tests.
        put(f"{b}.{name}.weight", shape, 0.07)
    if kind == "M":
        put(f"{b}.ssm_a", [HV], 0.1, -0.4)
        put(f"{b}.ssm_dt.bias", [HV], 0.3, -0.5)
        put(f"{b}.ssm_norm.weight", [HV * SV], 0.2, 1.0)
        put(f"{b}.ssm_conv1d.weight", [COUNT * HV * SV + (COUNT + 1) * HK * SK, KERNEL], 0.5)

get = lambda name: tensors[name][1]
dot = lambda a, b: math.fsum(x * y for x, y in zip(a, b))
product = lambda name, x: [dot(row, x) for row in get(f"{name}.weight")]
affine = lambda name, x: [a + b for a, b in zip(product(name, x), get(f"{name}.bias"))]
sigmoid = lambda x: 1 / (1 + math.exp(-x))
silu = lambda x: x * sigmoid(x)
softplus = lambda x: math.log1p(math.exp(x))


def rms(x, w=None):
    size = math.sqrt(dot(x, x) / len(x) + EPS)
    return [a / size * b for a, b in zip(x, w or [1.0] * len(x))]


def condition(progress, budget):
    half, out = COND // 2, []
    for value in [progress, budget]:
        at = [100 * value * math.exp(-math.log(100) / half * i) for i in range(half)]
        out += [math.cos(a) for a in at] + [math.sin(a) for a in at]
    return affine("loop_cond_down", [silu(a) for a in affine("loop_cond_up", out)])


def attention(b, xs):
    cut = lambda row, h: row[h * HEAD : (h + 1) * HEAD]
    q, k, v = ([product(f"{b}.attn_{n}", x) for x in xs] for n in "qkv")
    out = []
    for t in range(len(xs)):
        joined = []
        for h in range(HEADS):
            of = h * KV_HEADS // HEADS
            scores = [dot(cut(q[t], h), cut(k[s], of)) / math.sqrt(HEAD) for s in range(t + 1)]
            weights = [math.exp(s - max(scores)) for s in scores]
            total = math.fsum(weights)
            joined += [math.fsum(w * cut(v[s], of)[j] for s, w in enumerate(weights)) / total for j in range(HEAD)]
        out.append(product(f"{b}.attn_output", joined))
    return out


def gated_delta_product(b, xs):
    keys, values, out = HK * SK, HV * SV, []
    mixed = [product(f"{b}.attn_v", x) + product(f"{b}.attn_k", x) + product(f"{b}.attn_q", x) for x in xs]
    memory = [[[0.0] * SV for _ in range(SK)] for _ in range(HV)]
    unit = lambda x: [a / math.sqrt(dot(x, x) + 1e-6) for a in x]
    for t, x in enumerate(xs):
        seen = [mixed[t - KERNEL + 1 + j] if t - KERNEL + 1 + j >= 0 else None for j in range(KERNEL)]
        rows = enumerate(get(f"{b}.ssm_conv1d.weight"))
        now = [silu(math.fsum(w * s[c] for w, s in zip(row, seen) if s)) for c, row in rows]
        decay = [
            math.exp(softplus(a + dt) * scale)
            for a, dt, scale in zip(product(f"{b}.ssm_alpha", x), get(f"{b}.ssm_dt.bias"), get(f"{b}.ssm_a"))
        ]
        gain = [sigmoid(g) for g in product(f"{b}.ssm_beta", x)]
        answer = []
        for h in range(HV):
            of, m = h // (HV // HK), memory[h]
            m[:] = [[decay[h] * a for a in row] for row in m]
            for r in range(COUNT):
                at = COUNT * values + r * keys + of * SK
                k = unit(now[at : at + SK])
                v = now[r * values + h * SV : r * values + (h + 1) * SV]
                known = [math.fsum(k[i] * m[i][j] for i in range(SK)) for j in range(SV)]
                for i in range(SK):
                    for j in range(SV):
                        m[i][j] += k[i] * gain[r * HV + h] * (v[j] - known[j])
            at = COUNT * (values + keys) + of * SK
            q = unit(now[at : at + SK])
            answer += [math.fsum(q[i] * m[i][j] for i in range(SK)) / math.sqrt(SK) for j in range(SV)]
        answer = [a * silu(g) for a, g in zip(answer, product(f"{b}.attn_gate", x))]
        size = values // HK
        answer = [a for g in range(HK) for a in rms(answer[g * size : (g + 1) * size])]
        out.append(product(f"{b}.ssm_out", [a * w for a, w in zip(answer, get(f"{b}.ssm_norm.weight"))]))
    return out


def layer(i, xs, c=None):
    b = f"blk.{i}"
    hs = [rms(x, get(f"{b}.attn_norm.weight")) for x in xs]
    if c:
        gamma, beta, gate = (affine(f"{b}.loop_{n}", c) for n in ["gamma", "beta", "gate"])
        inside = affine(f"{b}.loop_adapter_gate", c)
        hs = [[a * (1 + g) + s for a, g, s in zip(h, gamma, beta)] for h in hs]
        for t, h in enumerate(hs):
            low = [a * g for a, g in zip(product(f"{b}.loop_adapter_down", h), inside)]
            hs[t] = [a + d for a, d in zip(h, product(f"{b}.loop_adapter_up", low))]
    if PATTERN[i] == "M":
        ys = gated_delta_product(b, hs)
    elif PATTERN[i] == "*":
        ys = attention(b, hs)
    else:
        ys = [product(f"{b}.ffn_down", [max(a, 0) ** 2 for a in product(f"{b}.ffn_up", h)]) for h in hs]
    if c:
        ys = [[a * (1 + g) for a, g in zip(y, gate)] for y in ys]
    return [[a + d for a, d in zip(x, y)] for x, y in zip(xs, ys)]


def logits(loops):
    xs = [get("token_embd.weight")[i] for i in IDS]
    for i in range(INPUT):
        xs = layer(i, xs)
    start, states = xs, xs
    alpha = [softplus(a) for a in get("state_alpha.weight")]
    for k in range(loops):
        c = condition((k + 1) / loops, loops / MOST)
        entered = [[a + b for a, b in zip(s, x)] for s, x in zip(states, start)]
        xs = entered
        if k > 0:
            gamma, beta, mix = (affine(f"loop_{n}", c) for n in ["entry_gamma", "entry_beta", "input_mix"])
            xs = [rms(x, get("loop_entry_norm.weight")) for x in xs]
            xs = [
                [a * (1 + g) + b + m * s for a, g, b, m, s in zip(x, gamma, beta, mix, first)]
                for x, first in zip(xs, start)
            ]
        for i in range(INPUT, INPUT + MIDDLE):
            xs = layer(i, xs, c)
        leave = [g + (k == 0) for g in affine("loop_exit_gate", c)]
        opened = [[sigmoid(u) * a for u, a in zip(affine("state_update", e), alpha)] for e in entered]
        states = [
            [s + o * (x - s) * g for s, o, x, g in zip(state, open_, x, leave)]
            for state, open_, x in zip(states, opened, xs)
        ]
    for i in range(INPUT + MIDDLE, len(PATTERN)):
        states = layer(i, states, c)
    return [product("output", rms(s, get("output_norm.weight"))) for s in states]


def byte_chars():
    plain = [*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    rest = [b for b in range(256) if b not in plain]
    chars = {b: chr(b) for b in plain} | {b: chr(256 + i) for i, b in enumerate(rest)}
    return [chars[b] for b in range(256)]


def write(path):
    text = lambda s: struct.pack("<Q", len(s.encode())) + s.encode()
    # The types of GGUF that this file uses: u32, i32, f32, bool, text and list.
    def value(v):
        if isinstance(v, bool):
            return 7, struct.pack("<B", v)
        if isinstance(v, int):
            return 4, struct.pack("<I", v)
        if isinstance(v, float):
            return 6, struct.pack("<f", v)
        if isinstance(v, str):
            return 8, text(v)
        kind = 5 if isinstance(v[0], int) else 8
        parts = b"".join(struct.pack("<i", x) if kind == 5 else text(x) for x in v)
        return 9, struct.pack("<IQ", kind, len(v)) + parts

    tokens = byte_chars() + [f"<|{i}|>" for i in range(256, VOCABULARY)]
    tokens[300] = "<|end|>"
    metadata = {
        "general.architecture": "dory2",
        "general.name": "small-dory",
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "pixtral",
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.token_type": [1] * 256 + [3] * (VOCABULARY - 256),
        "tokenizer.ggml.merges": [f"{tokens[97]} {tokens[98]}"],
        "tokenizer.ggml.eos_token_id": 300,
    }
    own = {
        "block_count": len(PATTERN),
        "context_length": 512,
        "embedding_length": EMBD,
        "feed_forward_length": FEED,
        "attention.head_count": HEADS,
        "attention.head_count_kv": KV_HEADS,
        "attention.key_length": HEAD,
        "attention.value_length": HEAD,
        "attention.layer_norm_rms_epsilon": EPS,
        "input_layer_count": INPUT,
        "recurrent_layer_count": MIDDLE,
        "output_layer_count": OUTPUT,
        "num_loops": LOOPS,
        "layer_pattern": PATTERN,
        "recurrent_kv_cache_mode": "per_loop",
        "loop_conditioning.hidden_size": COND,
        "loop_conditioning.max_loops": MOST,
        "loop_adapter_rank": ADAPTER,
        "loop_input_mixing": True,
        "ssm.conv_kernel": KERNEL,
        "ssm.inner_size": HV * SV,
        "ssm.state_size": SK,
        "ssm.time_step_rank": HV,
        "ssm.group_count": HK,
        "ssm.householder_count": COUNT,
    }
    metadata |= {f"dory2.{k}": v for k, v in own.items()}
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata))
    for k, v in metadata.items():
        kind, data = value(v)
        head += text(k) + struct.pack("<I", kind) + data
    body = b""
    for name, (shape, rows) in tensors.items():
        head += text(name) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *reversed(shape), 0, len(body))
        flat = [x for row in rows for x in row] if len(shape) > 1 else rows
        data = struct.pack(f"<{len(flat)}f", *flat)
        body += data + b"\0" * (-len(data) % 32)
    path.write_bytes(head + b"\0" * (-len(head) % 32) + body)


target.mkdir(parents=True, exist_ok=True)
write(target / "model.gguf")
# With the loops of the file, and with others.
cases = {str(n): [[round(x, 6) for x in row] for row in logits(n)] for n in [LOOPS, 1]}
(target / "logits.json").write_text(json.dumps(dict(ids=IDS, loops=cases)))
last = cases[str(LOOPS)][-1]
print(f"logits from {min(last):.2f} to {max(last):.2f}")
