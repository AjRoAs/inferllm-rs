"""Greedy generation of inferllm-rs against llama.cpp, prompt by prompt.

Usage: python scripts/compare_llama.py LLAMA_DIR INFERLLM MODEL.gguf [MODEL.gguf ...]
       [--device cpu] [-n 128] [--cache f32|f16|q8_0] [--llama-device none]
       [--long BOXES] [--file TEXT ...] [--llama-args ARGS] [--forja-args ARGS]

LLAMA_DIR holds llama-completion and llama-tokenize. llama.cpp runs on its CPU backend unless
--llama-device names one of its devices. Prints one line per prompt and exits with 1 when any
text or prompt tokenization differs. --long and --file replace the short prompts.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from prompts import PROMPTS, long_prompt

ap = argparse.ArgumentParser()
ap.add_argument("llama_dir", type=Path)
ap.add_argument("forja", type=Path)
ap.add_argument("models", nargs="+", type=Path)
ap.add_argument("--device", default="cpu")
ap.add_argument("--llama-device", default="none")
ap.add_argument("-n", type=int, default=128)
ap.add_argument("--cache", default="f32")
ap.add_argument("--llama-args", default="", help="extra llama-completion flags, such as '-fa off -ctk f32 -ctv f32'")
ap.add_argument("--forja-args", default="", help="extra inferllm-rs flags, such as '--rope-scaling yarn --rope-scale 4'")
ap.add_argument("--long", type=int, nargs="*", default=[], help="facts in a generated prompt, about 23 tokens each")
ap.add_argument("--file", type=Path, nargs="*", default=[], help="prompts in files")
args = ap.parse_args()
prompts = [long_prompt(n) for n in args.long] + [f.read_text() for f in args.file] or PROMPTS


def run(cmd):
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        sys.exit(f"{cmd[0]} failed: {r.stderr.decode(errors='replace')[-2000:]}")
    return r.stdout.decode(errors="replace"), r.stderr.decode(errors="replace")


def llama_ids(model, prompt):
    out, _ = run([str(args.llama_dir / "llama-tokenize"), "-m", str(model), "-p", prompt, "--ids", "--log-disable"])
    return [int(x) for x in out.strip().strip("[]").split(",") if x.strip()]


failed = 0
for model in args.models:
    print(f"== {model.name} on forja {args.device} (cache {args.cache}) {args.forja_args}, llama.cpp {args.llama_device} {args.llama_args}, {args.n} tokens")
    for prompt in prompts:
        ngl = "0" if args.llama_device == "none" else "99"
        ref, _ = run([str(args.llama_dir / "llama-completion"), "-m", str(model), "-p", prompt, "-n", str(args.n),
                      "--temp", "0", "-dev", args.llama_device, "-ngl", ngl, "-no-cnv", "--no-display-prompt",
                      "-s", "1", "--no-warmup", *args.llama_args.split()])
        # llama-completion marks the end-of-text token instead of stopping silently.
        ref = ref.rstrip("\n").removesuffix(" [end of text]")
        got, err = run([str(args.forja), "generate", "-m", str(model), "-p", prompt, "-n", str(args.n),
                        "--device", args.device, "--cache", args.cache, "--no-display-prompt", "--ids", *args.forja_args.split()])
        ids = next(l for l in err.splitlines() if l.startswith("prompt ids:"))
        ids = [int(x) for x in ids.split(":", 1)[1].strip().strip("[]").split(",") if x.strip()]
        speed = next(l for l in err.splitlines() if "tokens/s" in l).rsplit(" at ", 1)[1]
        ref, got = ref.rstrip("\n"), got.rstrip("\n")
        same_ids = ids == llama_ids(model, prompt)
        if ref == got and same_ids:
            print(f"  same  {len(got):5} chars  {speed:>16}  {len(ids):5} prompt tokens  {prompt[:40]!r}")
            continue
        failed += 1
        common = next((i for i, (a, b) in enumerate(zip(ref, got)) if a != b), min(len(ref), len(got)))
        print(f"  DIFF  tokens {'same' if same_ids else 'DIFFER'}, text equal for {common} of {len(ref)} chars  {prompt[:40]!r}")
        print(f"        llama: {ref[max(0, common - 40):common + 60]!r}")
        print(f"        forja: {got[max(0, common - 40):common + 60]!r}")
        gap, _ = run([str(args.forja), "margin", "-m", str(model), "-p", prompt, "--ref", ref,
                      "--device", args.device, "--cache", args.cache, *args.forja_args.split()])
        print(f"        {gap.strip()}")
sys.exit(1 if failed else 0)
