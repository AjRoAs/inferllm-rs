"""Quantizes with GPTQModel or AutoAWQ, on the same chunks of text as `inferllm-rs gptq|awq`.

Usage: quant_reference.py gptq|awq HF_DIR TEXT OUT_DIR [group] [samples]
"""
import sys

import torch
from transformers import AutoTokenizer

kind, path, text, out = sys.argv[1:5]
group = int(sys.argv[5]) if len(sys.argv) > 5 else 128
samples = int(sys.argv[6]) if len(sys.argv) > 6 else 128
tok = AutoTokenizer.from_pretrained(path)
ids = tok(open(text).read())["input_ids"]
chunks = [ids[i * 512:(i + 1) * 512] for i in range(samples)]
assert len(chunks[-1]) == 512
if kind == "gptq":
    from gptqmodel import CalibrationConfig, GPTQModel, QuantizeConfig

    config = QuantizeConfig(bits=4, group_size=group, sym=True, damp_percent=0.05)
    model = GPTQModel.load(path, config)
    model.quantize(CalibrationConfig(dataset=[{"input_ids": c, "attention_mask": [1] * 512} for c in chunks]))
    model.save(out)
else:
    import awq.quantize.quantizer as module
    from awq import AutoAWQForCausalLM

    # Its own sampling drops and joins texts: these are given as they are.
    module.get_calib_dataset = lambda **_: [torch.tensor([c]) for c in chunks]
    model = AutoAWQForCausalLM.from_pretrained(path, safetensors=True)
    model.quantize(tok, quant_config={"zero_point": True, "q_group_size": group, "w_bit": 4, "version": "GEMM"},
                   max_calib_samples=samples, max_calib_seq_len=512)
    model.save_quantized(out)
    tok.save_pretrained(out)
print("written to", out)
