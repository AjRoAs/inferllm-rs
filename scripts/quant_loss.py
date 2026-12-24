"""What quantized weights cost: log probabilities against those of the `f32` weights, both on forja.

Usage: python scripts/quant_loss.py INFERLLM F32.gguf [--device cpu] [-n 64] --  NAME=MODEL.gguf[,flags] ...

`--` starts the variants, such as `q8=model-Q8_0.gguf` or `q4k=F32.gguf,--quant,q4_k`. Every one reads
the prompts of prompts.py followed by the greedy text of the `f32` weights. Prints, over all
positions of that text: how often the most likely token is the same, the mean and p99 difference of
the log probability of the 10 most likely tokens, and the mean loss of log probability on the text.
"""

import argparse
import statistics
import subprocess
import sys
from pathlib import Path

from prompts import PROMPTS

ap = argparse.ArgumentParser()
ap.add_argument("forja", type=Path)
ap.add_argument("model", type=Path)
ap.add_argument("--device", default="cpu")
ap.add_argument("-n", type=int, default=64)
ap.add_argument("variants", nargs="+")
args = ap.parse_args()


def run(command, model, prompt, *more):
    cmd = [args.forja, command, "-m", model, "-p", prompt, "--device", args.device, *more]
    r = subprocess.run([str(c) for c in cmd], capture_output=True)
    if r.returncode != 0:
        sys.exit(f"{command} failed: {r.stderr.decode(errors='replace')[-2000:]}")
    return r.stdout.decode(errors="replace")


def logprobs(model, prompt, text, *more):
    lines = run("logprobs", model, prompt, "--ref", text, "-k", "200", *more).splitlines()
    return [{int(i): float(p) for i, p in (x.split(":") for x in l.split())} for l in lines]


texts = [run("generate", args.model, p, "-n", str(args.n), "--no-display-prompt").rstrip("\n") for p in PROMPTS]
exact = [logprobs(args.model, p, t) for p, t in zip(PROMPTS, texts)]
for variant in args.variants:
    name, rest = variant.split("=", 1)
    model, *flags = rest.split(",")
    same, far, lost = [], [], []
    for p, t, want in zip(PROMPTS, texts, exact):
        got = logprobs(model, p, t, *flags)
        assert len(got) == len(want)
        for a, b in zip(want, got):
            top = list(a)[:10]
            same.append(top[0] == next(iter(b)))
            # A token outside the 200 most likely ones is at most as likely as the last of them.
            low = min(b.values())
            far += [abs(a[i] - b.get(i, low)) for i in top]
            lost.append(a[top[0]] - b.get(top[0], low))
    far.sort()
    print(f"{args.model.name} {name} on {args.device}: {len(same)} positions, same first token {100 * statistics.mean(same):.1f} %, "
          f"|d| mean {statistics.mean(far):.3f} p99 {far[int(0.99 * len(far))]:.2f}, loss {statistics.mean(lost):+.4f} nats/token", flush=True)
