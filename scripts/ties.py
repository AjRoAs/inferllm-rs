"""Mide si dos traducciones greedy distintas se separan en un empate.

    python scripts/ties.py MODELO REFERENCIA.jsonl SALIDA.txt [--dtype float32] [--device cpu] [--limit N]

REFERENCIA es de reference_llm.py y SALIDA lo que escribe examples/parity con --out, una línea por
frase. Por cada texto distinto hace una pasada de transformers hasta el primer token que cambia y
escribe a cuánto estaban los dos candidatos, y qué puesto tenía cada uno. Con un empate son los dos
primeros y la distancia es del orden del redondeo del tipo con que se generó.
"""

import argparse
import json
import statistics

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

p = argparse.ArgumentParser()
for name in ["model", "reference", "output"]:
    p.add_argument(name)
p.add_argument("--dtype", default="float32")
p.add_argument("--device", default="cpu")
p.add_argument("--threads", type=int, default=8)
p.add_argument("--limit", type=int)
a = p.parse_args()

torch.set_num_threads(a.threads)
rows = [json.loads(line) for line in open(a.reference, encoding="utf-8")]
ours = open(a.output, encoding="utf-8").read().split("\n")[: len(rows)]
pairs = [(r, o) for r, o in zip(rows, ours) if r["text"] != o]
print(f"{len(ours)} frases, {len(pairs)} distintas", flush=True)
encoder = AutoConfig.from_pretrained(a.model).model_type == "t5"
tokenizer = AutoTokenizer.from_pretrained(a.model)
auto = AutoModelForSeq2SeqLM if encoder else AutoModelForCausalLM
model = auto.from_pretrained(a.model, dtype=getattr(torch, a.dtype)).eval().to(a.device)
ends = model.generation_config.eos_token_id
end = ends[0] if isinstance(ends, list) else ends
gaps, others = [], 0
for row, text in pairs[: a.limit]:
    theirs = row["tokens"] + [end]
    mine = tokenizer(text, add_special_tokens=False)["input_ids"] + [end]
    at = next((i for i, (x, y) in enumerate(zip(theirs, mine)) if x != y), None)
    if at is None:
        others += 1
        continue
    with torch.no_grad():
        if encoder:
            start = [model.config.decoder_start_token_id] + theirs[:at]
            out = model(
                input_ids=torch.tensor([row["input"]], device=a.device),
                decoder_input_ids=torch.tensor([start], device=a.device),
            ).logits[0, -1]
        else:
            x = torch.tensor([row["input"] + theirs[:at]], device=a.device)
            out = model(input_ids=x, logits_to_keep=1).logits[0, -1]
    x, y = out[theirs[at]].item(), out[mine[at]].item()
    ranks = sorted(int((out > v).sum()) + 1 for v in (x, y))
    gaps.append(abs(x - y))
    names = [tokenizer.convert_ids_to_tokens(t[at]) for t in (theirs, mine)]
    print(f"  {x - y:+.4f}  puestos {ranks}  token {at}  {names}", flush=True)
gaps.sort()
if gaps:
    q = lambda f: gaps[min(int(f * len(gaps)), len(gaps) - 1)]
    print(f"{a.output}: {len(gaps)} separaciones; distancia mediana {statistics.median(gaps):.3f}, 90 % bajo {q(0.9):.3f}, máxima {gaps[-1]:.3f}; {others} sin separación en los tokens")
