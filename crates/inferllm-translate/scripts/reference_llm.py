"""Traducciones greedy de referencia con transformers para Hy-MT2, Index-Translate y MADLAD-400.

    python scripts/reference_llm.py MODELO ORIGEN DESTINO ENTRADA.txt SALIDA.jsonl
        [--device cuda] [--dtype bfloat16] [--batch 1] [--limit N]

ORIGEN y DESTINO son códigos (es, en, ca...). Cada línea de la salida tiene el texto de origen, los
tokens de entrada, los generados sin el de fin, y el texto. Los lotes son de entradas con el mismo
número de tokens, así que ninguna lleva relleno.
"""

import argparse
import json
import sys
import time

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

# Nombres en inglés (Hy-MT2) y en chino (Index-Translate).
NAMES = {
    "es": ("Spanish", "西班牙语"),
    "en": ("English", "英语"),
    "ca": ("Catalan", "加泰罗尼亚语"),
    "gl": ("Galician", "加利西亚语"),
    "eu": ("Basque", "巴斯克语"),
    "gn": ("Guarani", "瓜拉尼语"),
    "qu": ("Quechua", "克丘亚语"),
}

p = argparse.ArgumentParser()
for name in ["model", "source", "target", "input", "output"]:
    p.add_argument(name)
p.add_argument("--device", default="cuda")
p.add_argument("--dtype", default="bfloat16")
p.add_argument("--batch", type=int, default=1)
p.add_argument("--limit", type=int)
p.add_argument("--threads", type=int)
p.add_argument("--max", type=int, default=512)
a = p.parse_args()

if a.threads:
    torch.set_num_threads(a.threads)
kind = AutoConfig.from_pretrained(a.model).model_type
tokenizer = AutoTokenizer.from_pretrained(a.model)
auto = AutoModelForSeq2SeqLM if kind == "t5" else AutoModelForCausalLM
model = auto.from_pretrained(a.model, dtype=getattr(torch, a.dtype)).eval().to(a.device)


def encode(text):
    if kind == "t5":
        return tokenizer(f"<2{a.target}> {text}")["input_ids"]
    if kind.startswith("hunyuan"):
        prompt = (
            f"Translate the following text into {NAMES[a.target][0]}. Note that you should only output the "
            f"translated result without any additional explanation:\n\n{text}"
        )
    else:
        source, target = NAMES[a.source][1], NAMES[a.target][1]
        prompt = f"请将以下{source}文本翻译为{target}，直接输出翻译结果，不要进行任何解释。\n\n{text}"
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True, enable_thinking=False, tokenize=False
    )
    return tokenizer(chat, add_special_tokens=False)["input_ids"]


lines = [line.rstrip("\n") for line in open(a.input, encoding="utf-8")][: a.limit]
inputs = [encode(line) for line in lines]
ends = model.generation_config.eos_token_id
ends = set(ends if isinstance(ends, list) else [ends])
order = sorted(range(len(lines)), key=lambda i: len(inputs[i]))
batches = []
for i in order:
    if batches and len(batches[-1]) < a.batch and len(inputs[batches[-1][0]]) == len(inputs[i]):
        batches[-1].append(i)
    else:
        batches.append([i])
rows, spent, made = [None] * len(lines), 0.0, 0
for ids in batches:
    x = torch.tensor([inputs[i] for i in ids], device=a.device)
    t = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            input_ids=x,
            attention_mask=torch.ones_like(x),
            do_sample=False,
            num_beams=1,
            repetition_penalty=1.0,
            max_new_tokens=a.max,
        ).cpu()
    spent += time.perf_counter() - t
    out = out[:, 1:] if kind == "t5" else out[:, x.shape[1] :]
    for i, tokens in zip(ids, out.tolist()):
        end = next((j for j, t in enumerate(tokens) if t in ends), len(tokens))
        tokens = tokens[:end]
        made += len(tokens)
        text = tokenizer.decode(tokens, skip_special_tokens=True).strip()
        rows[i] = {"source": lines[i], "input": inputs[i], "tokens": tokens, "text": text}
with open(a.output, "w", encoding="utf-8") as f:
    for row in rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
memory = f", {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB de VRAM" if a.device.startswith("cuda") else ""
print(f"{a.output}: {len(lines)} frases, {made} tokens en {spent:.1f} s ({made / spent:.1f} tokens/s){memory}", file=sys.stderr)
