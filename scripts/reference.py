"""Traducciones de referencia con transformers, una frase por lote (sin relleno que las altere).

    python scripts/reference.py MODELO ENTRADA.txt SALIDA.jsonl [--device cpu] [--batch 1] [--limit N]

Cada línea de la salida tiene el texto de origen, sus tokens, los tokens generados, la puntuación
y el texto traducido. Escribe el tiempo total de `generate` por stderr.
"""

import argparse
import json
import sys
import time

import torch
from transformers import MarianMTModel, MarianTokenizer

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("input")
p.add_argument("output")
p.add_argument("--device", default="cpu")
p.add_argument("--batch", type=int, default=1)
p.add_argument("--limit", type=int)
p.add_argument("--threads", type=int)
p.add_argument("--prefix", default="", help="por ejemplo '>>spa<< ' en modelos con varios destinos")
a = p.parse_args()

if a.threads:
    torch.set_num_threads(a.threads)
tokenizer = MarianTokenizer.from_pretrained(a.model)
# transformers 5 carga en el tipo del archivo: en opus-mt puede ser f16.
model = MarianMTModel.from_pretrained(a.model, dtype=torch.float32).eval().to(a.device)
lines = [line.rstrip("\n") for line in open(a.input, encoding="utf-8")][: a.limit]
# Por longitud, como hace translate-rs, para que los lotes tengan poco relleno.
order = sorted(range(len(lines)), key=lambda i: len(lines[i])) if a.batch > 1 else range(len(lines))
order = list(order)
rows = [None] * len(lines)
spent = 0.0
with torch.no_grad():
    for start in range(0, len(order), a.batch):
        ids = order[start : start + a.batch]
        batch = tokenizer([a.prefix + lines[i] for i in ids], return_tensors="pt", padding=True).to(a.device)
        t = time.perf_counter()
        out = model.generate(**batch, return_dict_in_generate=True, output_scores=True)
        sequences = out.sequences.cpu()
        spent += time.perf_counter() - t
        for j, i in enumerate(ids):
            source = batch["input_ids"][j][batch["attention_mask"][j] == 1].tolist()
            tokens = sequences[j].tolist()[1:]
            tokens = tokens[: tokens.index(tokenizer.eos_token_id) + 1]
            text = tokenizer.decode(sequences[j], skip_special_tokens=True)
            score = out.sequences_scores[j].item()
            rows[i] = {"source": lines[i], "input": source, "tokens": tokens, "score": score, "text": text}
with open(a.output, "w", encoding="utf-8") as f:
    for row in rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
print(f"{len(lines)} frases en {spent:.2f} s", file=sys.stderr)
