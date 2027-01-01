"""Compares the vectors or the scores of `inferllm-rs embed` and `rerank` with those of transformers, for a directory.

python scripts/compare_embeddings.py INFERLLM DIR mean|cls|last|rank LINES.txt [options of inferllm-rs]

With `rank`, the first line is the question. It needs torch and transformers.
"""

import json
import subprocess
import sys

import torch
import transformers as t

program, model, kind, lines, *options = sys.argv[1:]
with open(lines, encoding="utf-8") as file:
    texts = [line for line in file.read().split("\n") if line.strip()]
tokenizer = t.AutoTokenizer.from_pretrained(model)
command = ["rerank", "-p", texts[0]] if kind == "rank" else ["embed", "--pooling", kind]
command = [program, *command, "-m", model, "-f", lines, *(options or ["--device", "cpu", "--dtype", "f32"])]
got = subprocess.run(command, check=True, stdout=subprocess.PIPE, encoding="utf-8").stdout.splitlines()
assert len(got) == len(texts), (len(got), len(texts))
worst = 0.0
with torch.no_grad():
    if kind == "rank":
        reference = t.AutoModelForSequenceClassification.from_pretrained(model, dtype=torch.float32).eval()
        scores = {text: float(score) for score, text in (line.split("\t", 1) for line in got)}
        for text in texts:
            want = reference(**tokenizer(texts[0], text, return_tensors="pt")).logits[0, 0].item()
            worst = max(worst, abs(want - scores[text]))
            print(f"{want:10.5f} {scores[text]:10.5f} {text[:60]}")
    else:
        reference = t.AutoModel.from_pretrained(model, dtype=torch.float32).eval()
        for text, line in zip(texts, got):
            states = reference(**tokenizer(text, return_tensors="pt")).last_hidden_state[0]
            want = {"mean": states.mean(0), "cls": states[0], "last": states[-1]}[kind]
            worst = max(worst, (want / want.norm() - torch.tensor(json.loads(line))).abs().max().item())
print(f"{model}: {len(texts)} texts, largest difference {worst:.2g}")
