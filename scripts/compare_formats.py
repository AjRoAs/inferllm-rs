"""Greedy generation from two files of the same model, for example its safetensors and its GGUF.

Usage: python scripts/compare_formats.py INFERLLM A B [--device cpu] [--dtype f32] [-n 128]

A and B are what `-m` takes. Compares the tokens of every prompt and of the text after it, and
prints how far apart the two best tokens were where the texts split. Exits with 1 if any differs.
"""

import argparse
import subprocess
import sys

from prompts import PROMPTS


def generate(program, model, prompt, n, options):
    """The tokens of the prompt, those generated and their text."""
    cmd = [program, "generate", "-m", model, "-p", prompt, "-n", str(n), "--ids", "--no-display-prompt", *options]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        sys.exit(f"{' '.join(cmd)}\n{r.stderr.decode(errors='replace')[-2000:]}")
    ids = {}
    for line in r.stderr.decode(errors="replace").splitlines():
        for key in ("prompt ids: ", "generated ids: "):
            if line.startswith(key):
                ids[key] = [int(x) for x in line[len(key):].strip("[]").split(",") if x.strip()]
    return ids["prompt ids: "], ids["generated ids: "], r.stdout.decode(errors="replace").removesuffix("\n")


def margin(program, model, prompt, text, options):
    """Where the model leaves `text`, and by how much."""
    cmd = [program, "margin", "-m", model, "-p", prompt, "--ref", text, *options]
    return subprocess.run(cmd, capture_output=True).stdout.decode(errors="replace").strip()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("program")
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="f32")
    ap.add_argument("-n", type=int, default=128)
    args = ap.parse_args()
    options = ["--device", args.device, "--dtype", args.dtype]
    same = 0
    for prompt in PROMPTS:
        a, b = (generate(args.program, m, prompt, args.n, options) for m in (args.a, args.b))
        if a == b:
            same += 1
            print(f"  same  {len(a[1]):4} tokens  {prompt[:40]!r}", flush=True)
            continue
        print(f"  DIFF  prompt {'same' if a[0] == b[0] else 'DIFFERS'}  {prompt[:40]!r}")
        print(f"        {margin(args.program, args.a, prompt, b[2], options)}", flush=True)
    print(f"{args.a} and {args.b} on {args.device}: {same} of {len(PROMPTS)} the same")
    sys.exit(same != len(PROMPTS))
