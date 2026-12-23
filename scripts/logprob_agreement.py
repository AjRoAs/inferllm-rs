"""How close forja's next-token log probabilities are to llama.cpp's, position by position.

Usage: python scripts/logprob_agreement.py FORJA_LLM MODEL.gguf URL [URL ...] [-n 64] [--device cpu]

Each URL is a running llama-server for MODEL (for example one started with
`-dev none -ngl 0 -fa off -ctk f32 -ctv f32` and one with the defaults). The first one writes
the greedy reference text of every prompt; then forja and every server score the same tokens,
and the differences of the log probabilities of the ten most likely tokens are summarized:
forja against each server, and the servers against each other as the baseline of what
llama.cpp's own precision settings change.
"""

import argparse
import json
import subprocess
import urllib.request
from pathlib import Path

from prompts import PROMPTS

ap = argparse.ArgumentParser()
ap.add_argument("forja", type=Path)
ap.add_argument("model", type=Path)
ap.add_argument("urls", nargs="+")
ap.add_argument("-n", type=int, default=64)
ap.add_argument("--device", default="cpu")
ap.add_argument("--cache", default="f32")
ap.add_argument("--exact", action="store_true", help="also score with reference_f64.py, the graph in float64")
args = ap.parse_args()


def post(url, path, body):
    req = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))


def forja_tokens(prompt):
    out = subprocess.run([str(args.forja), "tokenize", "-m", str(args.model), "-p", prompt], capture_output=True, check=True)
    return [int(l.split("->")[0]) for l in out.stdout.decode().splitlines()]


def server_logprobs(url, tokens, n):
    """Top-10 log probabilities after each prefix tokens[:len - n + i], i = 0..n."""
    rows = []
    for i in range(n + 1):
        d = post(url, "/completion", {"prompt": tokens[: len(tokens) - n + i], "n_predict": 1, "n_probs": 10,
                                      "temperature": 0, "cache_prompt": True, "post_sampling_probs": False})
        # The server holds back a token that ends inside a UTF-8 character, and its probabilities
        # with it: that position is skipped.
        probs = d.get("completion_probabilities")
        rows.append({t["id"]: t["logprob"] for t in probs[0]["top_logprobs"]} if probs else None)
    return rows


def forja_logprobs(prompt, ref):
    out = subprocess.run([str(args.forja), "logprobs", "-m", str(args.model), "-p", prompt, "--ref", ref, "-k", "10",
                          "--device", args.device, "--cache", args.cache], capture_output=True, check=True)
    return [{int(a): float(b) for a, b in (x.split(":") for x in l.split())} for l in out.stdout.decode().splitlines()]


def compare(a, b):
    """|differences| of the tokens in both top-10 lists, and how often the top token agrees."""
    diffs, same_top, n = [], 0, 0
    for x, y in zip(a, b):
        if x is None or y is None:
            continue
        diffs += [abs(x[t] - y[t]) for t in x.keys() & y.keys()]
        same_top += max(x, key=x.get) == max(y, key=y.get)
        n += 1
    return diffs, same_top, n


names = ["forja"] + [f"llama{i}" for i in range(len(args.urls))] + ["exact"] * args.exact
pairs = [(0, j) for j in range(1, len(names))] + [(i, j) for i in range(1, len(names)) for j in range(i + 1, len(names))]
stats = {p: ([], 0, 0) for p in pairs}
for prompt in PROMPTS:
    ref = post(args.urls[0], "/completion", {"prompt": prompt, "n_predict": args.n, "temperature": 0, "cache_prompt": False})["content"]
    p_ids = forja_tokens(prompt)
    r_ids = post(args.urls[0], "/tokenize", {"content": ref, "add_special": False, "parse_special": False})["tokens"]
    rows = [forja_logprobs(prompt, ref)] + [server_logprobs(u, p_ids + r_ids, len(r_ids)) for u in args.urls]
    if args.exact:
        import reference_f64
        rows.append(reference_f64.logprobs(str(args.model), p_ids + r_ids, len(p_ids)))
    for (i, j) in pairs:
        d, s, n = compare(rows[i], rows[j])
        old = stats[(i, j)]
        stats[(i, j)] = (old[0] + d, old[1] + s, old[2] + n)
    print(f"scored {len(r_ids) + 1:3} positions  {prompt[:40]!r}", flush=True)

print(f"\n{args.model.name}, forja on {args.device}; servers: " + ", ".join(f"llama{i} = {u}" for i, u in enumerate(args.urls)))
print(f"{'pair':18} {'positions':>9} {'same top':>9} {'mean |d|':>9} {'p99 |d|':>9} {'max |d|':>9}")
for (i, j), (d, s, n) in stats.items():
    d = sorted(d)
    print(f"{names[i] + ' vs ' + names[j]:18} {n:9} {s / n:9.1%} {sum(d) / len(d):9.4f} {d[int(0.99 * (len(d) - 1))]:9.4f} {d[-1]:9.4f}")
