"""Writes tests/data/small-rwkv7: a tiny RWKV 7 (`rwkv7`) in GGUF with random weights, and its logits in f64.
transformers does not have this model: it is written here token by token, as the paper defines it ("RWKV-7 Goose with
Expressive Dynamic State Evolution", arXiv 2503.14456), and llama.cpp gives the same logits with
heads of 64 values, as in the published models: its vectors cannot do shorter ones.

Usage: python scripts/gen_small_rwkv7.py   (needs torch)
"""

import json
import math
import pathlib
import struct

import torch

target = pathlib.Path(__file__).parent.parent / "tests/data/small-rwkv7"
VOCABULARY = 320
IDS = [(7 * i * i + 3 * i + 5) % 256 for i in range(32)]
LAYERS, EMBD, HEAD, FEED, RANK, EPS = 3, 32, 8, 48, 6, 1e-5
HEADS = EMBD // HEAD

random = torch.Generator().manual_seed(13)
tensors = {}


def put(name, shape, scale, middle=0.0):
    """Random weights in f32, as they are read."""
    tensors[name] = middle + scale * torch.randn(shape, generator=random)


def norm(name):
    put(f"{name}.weight", [EMBD], 0.2, 1.0)
    put(f"{name}.bias", [EMBD], 0.1)


put("token_embd.weight", [VOCABULARY, EMBD], 1.0)
put("output.weight", [VOCABULARY, EMBD], 0.3)
norm("token_embd_norm")
norm("output_norm")
for i in range(LAYERS):
    b = f"blk.{i}"
    norm(f"{b}.attn_norm")
    norm(f"{b}.attn_norm_2")
    norm(f"{b}.time_mix_ln")
    # In this order: receptance, decay, key, value, learning rate and gate.
    tensors[f"{b}.time_mix_lerp_fused.weight"] = torch.rand([6, 1, 1, EMBD], generator=random)
    tensors[f"{b}.channel_mix_lerp_k.weight"] = torch.rand([1, 1, EMBD], generator=random)
    for part, middle in [("w", -2.0), ("a", 0.0), ("v", 0.0)]:
        put(f"{b}.time_mix_{part}0.weight", [EMBD], 1.0, middle)
    for part in "wavg":
        put(f"{b}.time_mix_{part}1.weight", [RANK, EMBD], 0.3)
        put(f"{b}.time_mix_{part}2.weight", [EMBD, RANK], 0.5)
    put(f"{b}.time_mix_k_k.weight", [EMBD], 0.2, 0.8)
    put(f"{b}.time_mix_k_a.weight", [EMBD], 0.2, 1.0)
    put(f"{b}.time_mix_r_k.weight", [EMBD], 0.2)
    for part in ["receptance", "key", "value", "output"]:
        put(f"{b}.time_mix_{part}.weight", [EMBD, EMBD], 0.15)
    put(f"{b}.channel_mix_key.weight", [FEED, EMBD], 0.15)
    put(f"{b}.channel_mix_value.weight", [EMBD, FEED], 0.15)

wide = {name: t.double() for name, t in tensors.items()}


def layer_norm(x, name, eps=EPS):
    x = (x - x.mean(-1, keepdim=True)) / (x.var(-1, unbiased=False, keepdim=True) + eps).sqrt()
    return x.flatten() * wide[f"{name}.weight"] + wide[f"{name}.bias"]


def time_mix(b, x, state, first):
    """`first` has the value of the first layer, or nothing if it is this one."""
    get = lambda name: wide[f"{b}.time_mix_{name}.weight"]
    at = [torch.lerp(x, state["time"], lerp.flatten()) for lerp in get("lerp_fused")]
    x_r, x_w, x_k, x_v, x_a, x_g = at
    state["time"] = x
    heads = lambda t: t.view(HEADS, HEAD)
    r = heads(get("receptance") @ x_r)
    w = heads(torch.exp(-math.exp(-0.5) * torch.sigmoid(get("w0") + get("w2") @ torch.tanh(get("w1") @ x_w))))
    k, v = get("key") @ x_k, get("value") @ x_v
    if first:
        v = torch.lerp(v, first[0], torch.sigmoid(get("v0") + get("v2") @ (get("v1") @ x_v)))
    else:
        first.append(v)
    v = heads(v)
    a = torch.sigmoid(get("a0") + get("a2") @ (get("a1") @ x_a))
    g = get("g2") @ torch.sigmoid(get("g1") @ x_g)
    erased = torch.nn.functional.normalize(heads(k * get("k_k")), dim=-1, eps=1e-12)
    k, a = heads(k * (1 + get("k_a") * (a - 1))), heads(a)
    out = []
    for h in range(HEADS):
        # Of values (rows) by keys (columns).
        s = state["heads"][h]
        forget = torch.diag(w[h]) - torch.outer(erased[h], erased[h] * a[h])
        s = s @ forget + torch.outer(v[h], k[h])
        state["heads"][h] = s
        out.append(s @ r[h])
    y = layer_norm(torch.stack(out), f"{b}.time_mix_ln", 64e-5)
    own = (k * r * heads(get("r_k"))).sum(-1, keepdim=True) * v
    return get("output") @ (g * (y + own.flatten()))


def channel_mix(b, x, state):
    get = lambda name: wide[f"{b}.channel_mix_{name}.weight"]
    k = get("key") @ torch.lerp(x, state["channel"], get("lerp_k").flatten())
    state["channel"] = x
    return get("value") @ torch.relu(k) ** 2


def logits():
    zeros = lambda *shape: torch.zeros(shape, dtype=torch.float64)
    states = [dict(time=zeros(EMBD), channel=zeros(EMBD), heads=zeros(HEADS, HEAD, HEAD)) for _ in range(LAYERS)]
    out = []
    for token in IDS:
        x, first = layer_norm(wide["token_embd.weight"][token], "token_embd_norm"), []
        for i, state in enumerate(states):
            b = f"blk.{i}"
            x = x + time_mix(b, layer_norm(x, f"{b}.attn_norm"), state, first)
            x = x + channel_mix(b, layer_norm(x, f"{b}.attn_norm_2"), state)
        out.append(wide["output.weight"] @ layer_norm(x, "output_norm"))
    return torch.stack(out)


def write(path):
    text = lambda s: struct.pack("<Q", len(s.encode())) + s.encode()

    # The types of GGUF that this file uses: u32, i32, f32, text and list.
    def value(v):
        if isinstance(v, int):
            return 4, struct.pack("<I", v)
        if isinstance(v, float):
            return 6, struct.pack("<f", v)
        if isinstance(v, str):
            return 8, text(v)
        kind = 5 if isinstance(v[0], int) else 8
        parts = b"".join(struct.pack("<i", x) if kind == 5 else text(x) for x in v)
        return 9, struct.pack("<IQ", kind, len(v)) + parts

    tokens = ["<s>"] + [repr(bytes([b]))[2:-1] for b in range(256)]
    metadata = {
        "general.architecture": "rwkv7",
        "general.name": "small-rwkv7",
        "tokenizer.ggml.model": "rwkv",
        "tokenizer.ggml.tokens": tokens + [f"[PAD{i}]" for i in range(len(tokens), VOCABULARY)],
        "tokenizer.ggml.token_type": [3] + [1] * 256 + [5] * (VOCABULARY - len(tokens)),
        "tokenizer.ggml.bos_token_id": 0,
        "tokenizer.ggml.eos_token_id": 0,
    }
    own = {
        "block_count": LAYERS,
        "context_length": 1 << 20,
        "embedding_length": EMBD,
        "feed_forward_length": FEED,
        "attention.head_count": 0,
        "attention.layer_norm_epsilon": EPS,
        "wkv.head_size": HEAD,
    }
    own |= {f"attention.{k}_lora_rank": RANK for k in ["decay", "iclr", "value_residual_mix", "gate"]}
    metadata |= {f"rwkv7.{k}": v for k, v in own.items()}
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata))
    for k, v in metadata.items():
        kind, data = value(v)
        head += text(k) + struct.pack("<I", kind) + data
    body = b""
    for name, t in tensors.items():
        head += text(name) + struct.pack(f"<I{t.dim()}QIQ", t.dim(), *reversed(t.shape), 0, len(body))
        data = t.contiguous().numpy().astype("<f4").tobytes()
        body += data + b"\0" * (-len(data) % 32)
    path.write_bytes(head + b"\0" * (-len(head) % 32) + body)


if __name__ == "__main__":
    target.mkdir(parents=True, exist_ok=True)
    write(target / "model.gguf")
    rows = logits()
    (target / "logits.json").write_text(json.dumps(dict(ids=IDS, logits=[[round(x, 5) for x in row] for row in rows.tolist()])))
    print(f"logits from {rows.min():.2f} to {rows.max():.2f}")
