"""Token ids of `inferllm-rs tokenize` against `llama-tokenize`, which only read the vocabulary, or,
for a directory of Hugging Face, against its tokenizer in transformers.

Usage: python scripts/compare_tokens.py LLAMA_DIR INFERLLM MODEL.gguf|DIR [...] [--fuzz 20] [--file TEXT ...]

LLAMA_DIR is not used if all are directories.

Texts: the prompts of prompts.py, more with odd spaces, bytes and markup, `--fuzz` random mixtures
of all of them and of characters of many scripts, and the files given. Exits with 1 on a difference.
"""

import argparse
import random
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from prompts import PROMPTS

EXTRA = [
    " ", "  ", "\n", "\n\n\n", "\t\t", " a", "a ", "  a  b  ", "▁a ▁▁b", "\u00a0nbsp\u3000wide", "a\r\nb",
    "<s>[INST] Hi [/INST] Hello</s>[INST] More [/INST]", "<s> <s>a</s> b </s>", "<unk><pad>x", "<0x41><0xFF>",
    "<start_of_turn>user\nHi<end_of_turn>\n<start_of_turn>model\n", "<bos><eos> <unused5>", "<table><tr><td>1</td></tr></table>",
    "[INST][/INST] [AVAILABLE_TOOLS] [] [/AVAILABLE_TOOLS]", "<|user|>\nhi</s>\n<|assistant|>\n",
    "camelCase HTTPServer parseJSONFast XMLHttpRequest iOS", "https://a.b/c//d?e=f&g=h#i", "1234567890 3.14159 1,000,000 ½ ٣ Ⅻ",
    "e\u0301te\u0301 A\u0301B \u0301x", "👩‍👩‍👧‍👦 🇨🇱 🏽", "Привет, мир! Γειά σου Κόσμε שלום עולם مرحبا بالعالم नमस्ते दुनिया สวัสดี 안녕하세요",
    "\u0000a\u0001b\u007f".replace("\u0000", ""), "\ue000\U0010fffd 𓀀𒀀 𝔘𝔫𝔦", "a" * 300, " " * 50 + "x", "-" * 100, "ab" * 100, "\n \n  \n",
]

ap = argparse.ArgumentParser()
ap.add_argument("llama_dir", type=Path)
ap.add_argument("forja", type=Path)
ap.add_argument("models", nargs="+", type=Path)
ap.add_argument("--fuzz", type=int, default=20)
ap.add_argument("--file", nargs="*", type=Path, default=[])
args = ap.parse_args()

rng = random.Random(7)
RANGES = [(32, 126), (32, 126), (0xA1, 0x24F), (0x300, 0x36F), (0x370, 0x5FF), (0x900, 0x97F), (0x3040, 0x30FF), (0x4E00, 0x9FFF),
          (0xAC00, 0xD7A3), (0x2000, 0x206F), (0x2190, 0x27BF), (0x1F300, 0x1FAFF)]


def mixture():
    parts = []
    for _ in range(60):
        kind = rng.random()
        if kind < 0.4:
            t = rng.choice(PROMPTS + EXTRA)
            a = rng.randrange(len(t))
            parts.append(t[a:a + rng.randrange(1, 40)])
        elif kind < 0.8:
            low, high = rng.choice(RANGES)
            parts.append("".join(chr(rng.randint(low, high)) for _ in range(rng.randrange(1, 9))))
        else:
            parts.append(rng.choice([" ", "  ", "\n", "\n\n", "\t", "<s>", "</s>", "<eos>", "▁", " \n "]))
    return "".join(parts)


texts = PROMPTS + EXTRA + [mixture() for _ in range(args.fuzz)] + [f.read_text() for f in args.file]
failed = 0
with tempfile.TemporaryDirectory() as d:
    def run(cmd):
        r = subprocess.run([str(c) for c in cmd], capture_output=True)
        if r.returncode != 0:
            sys.exit(f"{cmd[0]} failed: {r.stderr.decode(errors='replace')[-2000:]}")
        return r.stdout.decode(errors="replace")

    for model in args.models:
        same = count = signs = 0
        if model.is_dir():
            from transformers import AutoTokenizer

            theirs = AutoTokenizer.from_pretrained(model, mistral_format=False)


        def both(i):
            file = Path(d) / str(i)
            file.write_bytes(texts[i].encode())
            if model.is_dir():
                want = theirs(texts[i])["input_ids"]
            else:
                want = run([args.llama_dir / "llama-tokenize", "-m", model, "-f", file, "--ids", "--no-escape", "--log-disable"])
                want = [int(x) for x in want.strip().strip("[]").split(",") if x.strip()]
            got = run([args.forja, "tokenize", "-m", model, "-f", file])
            return want, [int(l.split("->")[0]) for l in got.split("\n") if l.strip()]

        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(both, range(len(texts))))
        for text, (want, got) in zip(texts, results):
            count += len(want)
            if got == want:
                same += 1
                continue
            failed += 1
            # transformers does not take it for a space inside added tokens; llama.cpp does.
            signs += "\u2581" in text
            i = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
            print(f"  DIFF {model.name} at token {i} of {len(want)}: want {want[i:i + 6]} got {got[i:i + 6]} in {text[:60]!r}")
        print(f"{model.name}: {same} of {len(texts)} texts, {count} tokens" + f"; {signs} of the others have a \u2581" * (signs > 0))
sys.exit(failed > 0)
