"""Speed and peak memory of inferllm-rs and llama.cpp, taking turns in every round.

    python scripts/bench.py LLAMA_DIR INFERLLM MODEL... [--devices cpu cuda:0] [--rounds 3] [--wait 600] [--threads 4]

Every measurement is a process of its own (`inferllm-rs bench` and `llama-bench`), which reads a prompt
of 512 tokens and generates 128. The tables give the median of the rounds and the ratio, the median
of the ratios within each round: other programs slow both down, so only numbers of one round can be
compared. Each row of rounds ends with the cores that other programs kept busy meanwhile, for
inferllm-rs and for llama.cpp. With `--wait`, every measurement first waits up to that many seconds for
others to use less than one core. If that never happens, `--threads` gives both programs as many
threads as there are free cores: with more, llama.cpp loses most of its speed waiting for the thread
that has no core. Host memory is the peak resident size, with the pages of the model
file that llama.cpp maps; GPU memory is what nvidia-smi reports for the process, sampled every 50 ms.
"""

import argparse
import json
import os
import re
import resource
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

LLAMA_DEVICE = {"cpu": ("none", 0), "cuda:0": ("CUDA0", 99)}
TICKS = os.sysconf("SC_CLK_TCK")


def gpu_memory(pid):
    out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    ).stdout
    for line in out.splitlines():
        p, mib = line.split(",")
        if int(p) == pid and mib.strip().isdigit():
            return int(mib)
    return 0


def busy():
    """Seconds of processor time that the machine has spent working: user, nice, system, interrupts."""
    v = [int(x) for x in Path("/proc/stat").read_text().split("\n")[0].split()[1:]]
    return (v[0] + v[1] + v[2] + v[5] + v[6]) / TICKS


def ours():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


def quiet(limit):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        start = busy()
        time.sleep(2)
        if busy() - start < 2:
            return


def run(command, gpu, wait, threads=0):
    """Output, peak resident MiB, peak GPU MiB and cores that others used."""
    quiet(wait)
    env = {k: v for k, v in os.environ.items() if k != "VK_ICD_FILENAMES"}
    if threads:
        env["RAYON_NUM_THREADS"] = str(threads)
    with tempfile.TemporaryFile("w+") as out:
        before = busy(), ours(), time.monotonic()
        p = subprocess.Popen(command, stdout=out, stderr=subprocess.DEVNULL, env=env)
        host = card = 0
        while p.poll() is None:
            try:
                status = Path(f"/proc/{p.pid}/status").read_text()
                host = max(host, int(re.search(r"VmHWM:\s+(\d+)", status)[1]) // 1024)
            except (OSError, TypeError):
                pass
            if gpu:
                card = max(card, gpu_memory(p.pid))
            time.sleep(0.05)
        used, own, seconds = (b - a for a, b in zip(before, (busy(), ours(), time.monotonic())))
        out.seek(0)
        text = out.read()
    if p.returncode != 0:
        raise SystemExit(f"{command[0]} failed on {command}")
    return text, host, card, max(0.0, (used - own) / seconds)


def forja(binary, model, device, cache, wait, threads):
    text, *rest = run(
        [binary, "bench", "-m", model, "--device", device, "--cache", cache, "-r", "2"],
        device != "cpu", wait, threads)
    return [float(re.search(rf"^{k}\d+: ([\d.]+)", text, re.M)[1]) for k in ("pp", "tg")] + rest


def llama(folder, model, device, wait, threads):
    # With its defaults, an f16 cache and flash attention: an f32 one makes it several times slower.
    dev, layers = LLAMA_DEVICE[device]
    text, *rest = run(
        [f"{folder}/llama-bench", "-m", model, "-p", "512", "-n", "128", "-r", "2", "-dev", dev,
         "-ngl", str(layers), "-o", "json"] + (["-t", str(threads)] if threads else []), device != "cpu", wait)
    by_kind = {("tg" if r["n_gen"] else "pp"): r["avg_ts"] for r in json.loads(text)}
    return [by_kind["pp"], by_kind["tg"]] + rest


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("llama")
    a.add_argument("forja")
    a.add_argument("models", nargs="+")
    a.add_argument("--devices", nargs="+", default=["cpu"], choices=LLAMA_DEVICE)
    a.add_argument("--rounds", type=int, default=3)
    a.add_argument("--wait", type=float, default=0, help="seconds to wait for a quiet machine")
    a.add_argument("--threads", type=int, default=0, help="of both programs; 0 leaves their defaults")
    a.add_argument("--cache", default="f32", choices=["f32", "f16"], help="of inferllm-rs")
    a = a.parse_args()
    print("| model | device | | inferllm-rs | llama.cpp | ratio |\n|---|---|---|---|---|---|", flush=True)
    for model in a.models:
        for device in a.devices:
            us, them = [], []
            for _ in range(a.rounds):
                us.append(forja(a.forja, model, device, a.cache, a.wait, a.threads))
                them.append(llama(a.llama, model, device, a.wait, a.threads))
            names = ["prompt 512, tokens/s", "generate 128, tokens/s", "peak host MiB", "peak GPU MiB"]
            for i, name in enumerate(names[: 3 + (device != "cpu")]):
                x, y = [r[i] for r in us], [r[i] for r in them]
                ratios = [p / q for p, q in zip(x, y) if q]
                ratio = f"{statistics.median(ratios):.2f} ({', '.join(f'{r:.2f}' for r in ratios)})" if ratios else ""
                print(f"| {Path(model).stem} | {device} | {name} | {statistics.median(x):.0f} "
                      f"| {statistics.median(y):.0f} | {ratio} |")
            others = [", ".join(f"{r[4]:.1f}" for r in side) for side in (us, them)]
            print(f"| | | cores used by others | {others[0]} | {others[1]} | |", flush=True)


if __name__ == "__main__":
    main()
