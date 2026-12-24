"""Speed of generating several texts at once without a server, by turns: `inferllm-rs bench --parallel`
against `llama-batched-bench`.

    python scripts/bench_batch.py LLAMA_DIR INFERLLM MODEL.gguf [--device cuda:0] [--parallel 1 4 16]
        [--rounds 7] [--tokens 128]

A busy machine slows a server more than the GPU, so this says what the kernels give and
bench_server.py what a client sees. Both store keys and values in `f16`. The tables give the median
of the rounds, and the median of the ratios within each round with the worst and the best.
"""

import argparse
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bench import busy  # noqa: E402


def run(command):
    env = {k: v for k, v in os.environ.items() if k != "VK_ICD_FILENAMES"}
    out = subprocess.run(command, capture_output=True, text=True, env=env)
    if out.returncode:
        raise SystemExit(f"{command[0]}: {(out.stdout + out.stderr)[-500:]}")
    return out.stdout


def ours(a, n):
    out = run([a.forja, "bench", "-m", a.model, "--device", a.device, "-p", "0", "-n", str(a.tokens), "-r", "1",
               "--cache", "f16", "--parallel", str(n)])
    return float(re.search(rf"^tg x{n} .*?: ([\d.]+) tokens/s", out, re.M)[1])


def theirs(a, n):
    out = run([f"{a.llama}/llama-batched-bench", "-m", a.model, "-dev", a.llama_device, "-ngl", "99",
               "-c", str(n * (a.tokens + 16)), "-npp", "1", "-ntg", str(a.tokens), "-npl", str(n)])
    # PP, TG, B, N_KV, T_PP, S_PP, T_TG, S_TG, T, S
    rows = [[c.strip() for c in line.strip("| \n").split("|")] for line in out.splitlines()]
    return float(next(r for r in rows if r[0] == "1" and r[2] == str(n))[7])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("llama")
    p.add_argument("forja")
    p.add_argument("model")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--llama-device", default="CUDA0")
    p.add_argument("--parallel", type=int, nargs="+", default=[1, 4, 16])
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--tokens", type=int, default=128)
    a = p.parse_args()
    print(f"{Path(a.model).stem}, {a.device}, {a.tokens} tokens each")
    print("| texts | inferllm-rs | llama.cpp | ratio | cores in use |\n|---|---|---|---|---|", flush=True)
    for n in a.parallel:
        rounds, start = [], (busy(), time.monotonic())
        for i in range(a.rounds):
            order = [ours, theirs] if i % 2 else [theirs, ours]
            r = {f: f(a, n) for f in order}
            rounds.append((r[ours], r[theirs]))
        cores = (busy() - start[0]) / (time.monotonic() - start[1])
        x, y = zip(*rounds)
        ratios = [m / k for m, k in rounds]
        print(f"| {n} | {statistics.median(x):.4g} | {statistics.median(y):.4g} | {statistics.median(ratios):.2f} "
              f"({min(ratios):.2f}-{max(ratios):.2f}) | {cores:.0f} |", flush=True)


if __name__ == "__main__":
    main()
