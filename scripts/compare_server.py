"""Whether texts generated together are the ones that each prompt gives alone, with real models.

    python scripts/compare_server.py INFERLLM MODEL... [--device cpu] [-n 64] [--parallel 6]
        [--forja-args "--quant q4_k"] [--port 18500]

`inferllm-rs generate` answers each prompt alone, in a process of its own. `inferllm-rs serve` gets
all of them at once, with fewer places than prompts, half of them in streaming and each with a
different length. The prompts are those of prompts.py and four long ones that start alike, so that
some of them continue from the cache of others. Greedy.

Where a text differs, `inferllm-rs margin` says how far apart the two candidates are.
"""

import argparse
import http.client
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from prompts import PROMPTS  # noqa: E402

FACTS = "".join(f"Box {i} was packed on day {i * 37 % 365} and its code is {(i * 7919 + 1234) % 9000 + 1000}.\n"
                for i in range(1, 41))
LONG = [FACTS + f"\nThe code of box {i} is" for i in (3, 17, 30, 40)]


def ask(port, prompt, n, stream):
    body = {"prompt": prompt, "max_tokens": n, "temperature": 0, "stream": stream}
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=3600)
    c.request("POST", "/v1/completions", json.dumps(body))
    r = c.getresponse()
    data = r.read()
    if r.status != 200:
        raise SystemExit(f"{r.status}: {data[:500]}")
    if not stream:
        body = json.loads(data)
        return body["choices"][0]["text"], body["usage"]["prompt_tokens_details"]["cached_tokens"]
    events = [json.loads(e[6:]) for e in data.decode().split("\n\n") if e.startswith("data: {")]
    return "".join(e["choices"][0]["text"] for e in events), 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("binary")
    p.add_argument("models", nargs="+")
    p.add_argument("--device", default="cpu")
    p.add_argument("-n", type=int, default=64)
    p.add_argument("--parallel", type=int, default=6)
    p.add_argument("--forja-args", default="")
    p.add_argument("--port", type=int, default=18500)
    a = p.parse_args()
    env = {k: v for k, v in os.environ.items() if k != "VK_ICD_FILENAMES"}
    prompts = list(PROMPTS) + LONG
    failed = False
    for model in a.models:
        common = ["-m", model, "--device", a.device] + a.forja_args.split()
        # Different lengths, so that texts come and go.
        sizes = [a.n - i * 7 % (a.n // 2) for i in range(len(prompts))]

        def run(command, prompt, n, *more):
            with tempfile.NamedTemporaryFile("w", suffix=".txt") as f:
                f.write(prompt)
                f.flush()
                out = subprocess.run([a.binary, command, *common, "-f", f.name, "-n", str(n), *more],
                                     capture_output=True, env=env)
            if out.returncode:
                raise SystemExit(out.stderr.decode()[-500:])
            return out.stdout.decode()

        alone = [run("generate", p, n, "--no-display-prompt")[:-1] for p, n in zip(prompts, sizes)]
        with tempfile.TemporaryFile("w+") as log:
            server = subprocess.Popen(
                [a.binary, "serve", *common, "--parallel", str(a.parallel), "-c", "4096", "--port", str(a.port)],
                stdout=log, stderr=log, env=env)
            try:
                while True:
                    if server.poll() is not None:
                        log.seek(0)
                        raise SystemExit(log.read()[-500:])
                    try:
                        http.client.HTTPConnection("127.0.0.1", a.port, timeout=5).request("GET", "/health")
                        break
                    except OSError:
                        time.sleep(0.2)
                together = [None] * len(prompts)

                def client(i):
                    together[i] = ask(a.port, prompts[i], sizes[i], i % 2 == 1)

                threads = [threading.Thread(target=client, args=(i,)) for i in range(len(prompts))]
                [t.start() for t in threads]
                [t.join() for t in threads]
            finally:
                server.terminate()
                server.wait()
        if None in together:
            raise SystemExit("a request failed")
        same = sum(x == y[0] for x, y in zip(alone, together))
        cached = sum(y[1] for y in together)
        name = " ".join([Path(model).name, a.device, a.forja_args]).strip()
        print(f"{name}: {same} of {len(prompts)} texts the same; {cached} tokens from the cache", flush=True)
        for i, (x, y) in enumerate(zip(alone, together)):
            if x != y[0]:
                failed = True
                print(f"  prompt {i}: {x[-60:]!r}\n         {y[0][-60:]!r}")
                print("   ", run("margin", prompts[i], 1, "--ref", y[0]).strip())
    sys.exit(failed)


if __name__ == "__main__":
    main()
