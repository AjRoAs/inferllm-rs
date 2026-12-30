"""Writes tests/data/samplers.json: the candidates that the samplers of llama.cpp leave, with their probabilities.

Usage: python scripts/gen_samplers.py   (needs llama-cpp-python 0.3.38, gguf and numpy)
"""

import ctypes
import json
import pathlib
import tempfile

import gguf
import llama_cpp as L
import numpy as np

target = pathlib.Path(__file__).parent.parent / "tests/data/samplers.json"
DEFAULT = ["penalties", "dry", "top_n_sigma", "top_k", "typ_p", "top_p", "min_p", "xtc", "temperature"]
BREAKERS = ["\n", ":", '"', "*"]


def byte_chars():
    plain = [*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    rest = [b for b in range(256) if b not in plain]
    chars = {b: chr(b) for b in plain} | {b: chr(256 + i) for i, b in enumerate(rest)}
    return [chars[b] for b in range(256)]


# Tokens with a breaker inside, at the end and at the start.
B = byte_chars()
word = lambda text: "".join(B[b] for b in text.encode())
MERGES = [("a", "b"), ("a", ":"), (":", "c"), ("x", "a"), (word("\n"), word("\n")), ("xa", ":c"), ("ab", "ab")]
TOKENS = B + [a + b for a, b in MERGES]
BY_TEXT = {t: i for i, t in enumerate(TOKENS)}


def vocabulary():
    """A model of llama.cpp with only the tokenizer."""
    path = tempfile.mktemp(suffix=".gguf")
    w = gguf.GGUFWriter(path, "llama")
    w.add_context_length(64), w.add_embedding_length(8), w.add_block_count(1), w.add_feed_forward_length(8)
    w.add_head_count(1), w.add_layer_norm_rms_eps(1e-5)
    w.add_tokenizer_model("gpt2"), w.add_tokenizer_pre("qwen2")
    w.add_token_list(TOKENS), w.add_token_types([1] * len(TOKENS))
    w.add_token_merges([" ".join(m) for m in MERGES])
    w.write_header_to_file(), w.write_kv_data_to_file(), w.close()
    p = L.llama_model_default_params()
    p.vocab_only = True
    model = L.llama_model_load_from_file(path.encode(), p)
    pathlib.Path(path).unlink()
    return model, L.llama_model_get_vocab(model)


MODEL, VOCAB = vocabulary()


def chain(o, breakers):
    """As common/sampling.cpp puts it together."""
    of = lambda name, default: o.get(name, default)
    keep, seed = of("min_keep", 0), 1
    texts = (ctypes.c_char_p * len(breakers))(*[b.encode() for b in breakers])
    make = {
        "penalties": lambda: L.llama_sampler_init_penalties(len(TOKENS), 64, of("repeat_penalty", 1.0), 0.0, 0.0),
        "dry": lambda: L.llama_sampler_init_dry(VOCAB, of("dry_multiplier", 0.0), of("dry_base", 1.75),
                                                of("dry_allowed_length", 2), of("dry_penalty_last_n", 64), texts, len(breakers)),
        "top_n_sigma": lambda: L.llama_sampler_init_top_n_sigma(of("top_n_sigma", -1.0)),
        "top_k": lambda: L.llama_sampler_init_top_k(of("top_k", 0)),
        "typ_p": lambda: L.llama_sampler_init_typical(of("typical_p", 1.0), keep),
        "top_p": lambda: L.llama_sampler_init_top_p(of("top_p", 1.0), keep),
        "min_p": lambda: L.llama_sampler_init_min_p(of("min_p", 0.0), keep),
        "xtc": lambda: L.llama_sampler_init_xtc(of("xtc_probability", 0.0), of("xtc_threshold", 0.1), keep, seed),
        "temperature": lambda: L.llama_sampler_init_temp_ext(of("temperature", 1.0), of("dynatemp_range", 0.0), of("dynatemp_exponent", 1.0)),
    }
    tau, eta = of("mirostat_tau", 5.0), of("mirostat_eta", 0.1)
    steps = [make[name]() for name in of("samplers", DEFAULT)] + [L.llama_sampler_init_dist(seed)]
    if o.get("mirostat"):
        steps = [L.llama_sampler_init_temp(of("temperature", 1.0))]
        one = lambda: L.llama_sampler_init_mirostat(len(TOKENS), seed, tau, eta, 100)
        steps.append(one() if o["mirostat"] == 1 else L.llama_sampler_init_mirostat_v2(seed, tau, eta))
    out = L.llama_sampler_chain_init(L.llama_sampler_chain_default_params())
    for step in steps:
        L.llama_sampler_chain_add(out, step)
    return out


def left(sampler, logits):
    data = (L.llama_token_data * len(logits))(*[L.llama_token_data(i, float(l), 0.0) for i, l in enumerate(logits)])
    all_ = L.llama_token_data_array(data, len(logits), -1, False)
    L.llama_sampler_apply(sampler, ctypes.byref(all_))
    found = sorted((all_.data[i].id, all_.data[i].p) for i in range(all_.size) if all_.data[i].p > 0)
    return dict(ids=[i for i, _ in found], p=[float(np.float32(p)) for _, p in found], chosen=all_.data[all_.selected].id)


rng = np.random.default_rng(3)
# Peaked, flat, and one with two that share the top.
LOGITS = [np.float32(rng.normal(0, s, len(TOKENS))).round(4) for s in (3.0, 0.7)]
LOGITS[1][[40, 41]] = 4.0
LOGITS = [l.tolist() for l in LOGITS]

ids = lambda text: [BY_TEXT[t] for t in text]
loop = ids(["a", "b", "c", "c", "b", "c", "y", "a", "b", "c"])
cases = []


def case(options, text=(), breakers=BREAKERS, steps=(0, 1)):
    sampler = chain(options, breakers)
    for token in text:
        L.llama_sampler_accept(sampler, token)
    cases.append(dict(options=options, text=list(text), breakers=breakers,
                      steps=[dict(logits=i, **left(sampler, LOGITS[i])) for i in steps]))
    L.llama_sampler_free(sampler)


for options in [
    dict(top_k=40, top_p=0.95, min_p=0.05, temperature=0.8),
    dict(top_n_sigma=1.5), dict(top_n_sigma=2.0, top_k=20, temperature=0.7),
    dict(typical_p=0.5), dict(typical_p=0.9, top_k=30, temperature=1.3), dict(typical_p=0.2, min_keep=5),
    dict(top_p=0.3, min_keep=7), dict(min_p=0.4, min_keep=9), dict(min_p=0.2), dict(top_p=0.6),
    dict(xtc_probability=1.0, xtc_threshold=0.05), dict(xtc_probability=1.0, xtc_threshold=0.01, top_k=6, min_keep=4),
    dict(xtc_probability=1.0, xtc_threshold=0.6), dict(xtc_probability=1.0, xtc_threshold=0.05, temperature=0.0),
    dict(temperature=0.0), dict(temperature=0.0, typical_p=0.3),
    dict(temperature=1.0, dynatemp_range=0.6), dict(temperature=0.5, dynatemp_range=0.9, dynatemp_exponent=2.5, top_k=12),
    dict(temperature=0.9, dynatemp_range=0.5, top_n_sigma=2.0),
    dict(top_k=9, top_p=0.7, temperature=1.7, samplers=["temperature", "top_p", "top_k"]),
    dict(min_p=0.1, typical_p=0.8, top_k=50, samplers=["min_p", "typ_p", "top_k", "typ_p"]),
    dict(top_k=9, temperature=0.3, samplers=["top_k"]),
]:
    case(options)
for version in (1, 2):
    case(dict(mirostat=version), steps=(0, 1, 1, 0, 1, 0))
    case(dict(mirostat=version, mirostat_tau=2.0, mirostat_eta=0.4, temperature=1.4, top_k=3), steps=(1, 0, 1, 1, 0, 1))
dry = dict(dry_multiplier=0.8)
case(dry, loop)
case(dict(dry, dry_allowed_length=0, dry_base=1.2), loop)
case(dict(dry, dry_allowed_length=1, dry_penalty_last_n=6), loop)
case(dict(dry, dry_multiplier=2.0, dry_base=3.0, temperature=0.0), loop)
case(dict(dry, repeat_penalty=1.3, top_k=30, samplers=["top_k", "dry", "penalties", "temperature"]), loop)
case(dry, ids("aaaaaaaaaaaa"))
case(dict(dry, dry_base=5.0, dry_multiplier=1.0), ids("ab" * 32))
# With breakers alone, inside of a token, and in several.
case(dry, ids(["q", "r", ":", "s", "t", "q", "r", ":", "s", "t"]))
case(dry, ids(["q", "r", "xa:c", "s", "t", "u", "q", "r", "xa:c", "s", "t", "u"]))
text = ids(["q", "xa", ":c", "s", "t", "u", "q", "xa", ":c", "s", "t", "u"])
for breakers in ["a:c", "xa:cs", "a:cz", "tu", "cst"], ["a:c"], ["a:cz"], ["cst"], []:
    case(dry, text, breakers)
accent = ids([*"qr", *word("ñ"), *"stqr", *word("ñ"), *"st"])
case(dry, accent, ["ñz"])

merges = [" ".join(m) for m in MERGES]
target.write_text(json.dumps(dict(tokens=TOKENS, merges=merges, logits=LOGITS, cases=cases), ensure_ascii=False) + "\n")
print(len(cases), "cases,", target.stat().st_size, "bytes")
