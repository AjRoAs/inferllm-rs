"""Exact reference for qwen2, qwen3 and llama GGUF models: the same graph as inferllm-rs in float64,
with the stored weights dequantized by gguf-py and nothing else rounded.

Usage (as a module): logprobs(model_path, tokens, positions_from, k=10)
returns, for every position from `positions_from` on, a dict {token id: log probability} of the
k most likely next tokens, as llama-server and `inferllm-rs logprobs` print them.
"""

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize


class Model:
    def __init__(self, path):
        r = GGUFReader(path)
        self.meta = {k: f.contents() for k, f in r.fields.items() if not k.startswith("tokenizer.")}
        self.arch = self.meta["general.architecture"]
        self.tensors = {t.name: t for t in r.tensors}

    def get(self, name):
        t = self.tensors[name]
        a = dequantize(t.data, t.tensor_type).astype(np.float64)
        return a.reshape([int(d) for d in reversed(t.shape)])

    def has(self, name):
        return name in self.tensors

    def m(self, key, default=None):
        return self.meta.get(f"{self.arch}.{key}", default)


def rms(x, w, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def rope(x, pos, dims, base, interleaved, factors):
    # x: [heads, t, d]
    half = dims // 2
    inv = base ** (-2.0 * np.arange(half) / dims)
    if factors is not None:
        inv = inv / factors
    ang = pos[:, None] * inv[None, :]
    c, s = np.cos(ang), np.sin(ang)
    r, rest = x[..., :dims], x[..., dims:]
    if interleaved:
        a, b = r[..., 0::2], r[..., 1::2]
        out = np.empty_like(r)
        out[..., 0::2], out[..., 1::2] = a * c - b * s, b * c + a * s
    else:
        a, b = r[..., :half], r[..., half:]
        out = np.concatenate([a * c - b * s, b * c + a * s], -1)
    return np.concatenate([out, rest], -1)


def forward(model, tokens):
    """Logits [len(tokens), vocab] in float64."""
    md = model
    embd, heads = md.m("embedding_length"), md.m("attention.head_count")
    kv = md.m("attention.head_count_kv", heads)
    hd = md.m("attention.key_length", embd // heads)
    eps = float(md.m("attention.layer_norm_rms_epsilon", 1e-5))
    base = float(md.m("rope.freq_base", 10000.0))
    dims = md.m("rope.dimension_count", hd)
    interleaved = md.arch == "llama"
    factors = md.get("rope_freqs.weight") if md.has("rope_freqs.weight") else None
    t = len(tokens)
    pos = np.arange(t, dtype=np.float64)
    x = md.get("token_embd.weight")[tokens]
    causal = np.triu(np.full((t, t), -np.inf), 1)
    for i in range(md.m("block_count")):
        p = f"blk.{i}."
        h = rms(x, md.get(p + "attn_norm.weight"), eps)

        def proj(name, n):
            y = h @ md.get(p + name + ".weight").T
            if md.has(p + name + ".bias"):
                y = y + md.get(p + name + ".bias")
            return y.reshape(t, n, hd).transpose(1, 0, 2)

        q, k, v = proj("attn_q", heads), proj("attn_k", kv), proj("attn_v", kv)
        if md.has(p + "attn_q_norm.weight"):
            q = rms(q, md.get(p + "attn_q_norm.weight"), eps)
            k = rms(k, md.get(p + "attn_k_norm.weight"), eps)
        q, k = rope(q, pos, dims, base, interleaved, factors), rope(k, pos, dims, base, interleaved, factors)
        g = heads // kv
        k, v = np.repeat(k, g, 0), np.repeat(v, g, 0)
        s = q @ k.transpose(0, 2, 1) / np.sqrt(hd) + causal
        s = np.exp(s - s.max(-1, keepdims=True))
        a = (s / s.sum(-1, keepdims=True)) @ v
        x = x + a.transpose(1, 0, 2).reshape(t, heads * hd) @ md.get(p + "attn_output.weight").T
        h = rms(x, md.get(p + "ffn_norm.weight"), eps)
        gate, up = h @ md.get(p + "ffn_gate.weight").T, h @ md.get(p + "ffn_up.weight").T
        x = x + (gate / (1 + np.exp(-gate)) * up) @ md.get(p + "ffn_down.weight").T
    out = md.get("output.weight") if md.has("output.weight") else md.get("token_embd.weight")
    return rms(x, md.get("output_norm.weight"), eps) @ out.T


def logprobs(path, tokens, start, k=10):
    logits = forward(Model(path), np.array(tokens))
    rows = []
    for row in logits[start - 1:]:
        lp = row - row.max()
        lp = lp - np.log(np.exp(lp).sum())
        top = np.argsort(-lp)[:k]
        rows.append({int(j): float(lp[j]) for j in top})
    return rows
