"""Perplexity of a Hugging Face model with transformers, with the chunks of llama-perplexity.

Usage: hf_perplexity.py MODEL_DIR TEXT CHUNKS [transformers|gptqmodel] [float32|float16]

GPTQModel 7.15 writes names of its own, which only its loader knows.
"""
import math
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

path, text, chunks = sys.argv[1], sys.argv[2], int(sys.argv[3])
loader = sys.argv[4] if len(sys.argv) > 4 else "transformers"
dtype = getattr(torch, sys.argv[5] if len(sys.argv) > 5 else "float32")
try:
    # transformers imports it inside of a context of meta tensors, where the import fails.
    import gptqmodel  # noqa: F401
except ImportError:
    pass
tok = AutoTokenizer.from_pretrained(path)
ids = tok(open(text).read(), return_tensors="pt")["input_ids"][0]
if loader == "gptqmodel":
    model = gptqmodel.GPTQModel.load(path, device="cuda:0").model
else:
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, device_map="cuda:0")
kinds = {}
for m in model.modules():
    if "Linear" in type(m).__name__:
        kinds[type(m).__name__] = kinds.get(type(m).__name__, 0) + 1
total, count = 0.0, 0
with torch.no_grad():
    for c in range(min(chunks, len(ids) // 512)):
        x = ids[c * 512:(c + 1) * 512].to("cuda:0")
        logits = model(x[None]).logits[0, 256:511].double()
        total += torch.nn.functional.cross_entropy(logits, x[257:], reduction="sum").item()
        count += 255
print(f"{loader} {next(model.parameters()).dtype}: {math.exp(total / count):.4f} ({count} tokens) {kinds}")
