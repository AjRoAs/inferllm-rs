"""Greedy generation from directories of Hugging Face against transformers.

Usage: python scripts/compare_transformers.py INFERLLM DIR [DIR ...] [--device cpu]
       [--torch-device cpu] [-n 64]

Needs torch and transformers, with gptqmodel for GPTQ and AWQ models and bitsandbytes for its own.
Both sides compute in f32. For every prompt it compares the tokens of the prompt and of the text,
and then scores the text of transformers with both: the mean difference of the log probabilities
of the ten most likely tokens. Exits with 1 if a text differs by more than a tie: a gap of
`--tie` logits between the two tokens, on both sides.
"""

import argparse
import subprocess
import sys

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from compare_formats import generate, margin
from prompts import PROMPTS

ap = argparse.ArgumentParser()
ap.add_argument("program")
ap.add_argument("models", nargs="+")
ap.add_argument("--device", default="cpu")
ap.add_argument("--torch-device", default="cpu")
ap.add_argument("-n", type=int, default=64)
ap.add_argument("--tie", type=float, default=0.02)
args = ap.parse_args()
options = ["--device", args.device]


def load(path):
    config = AutoConfig.from_pretrained(path)
    quantized = getattr(config, "quantization_config", None) or {}
    method = quantized.get("quant_method")
    if method in ("gptq", "awq"):
        # transformers imports it with tensors on the "meta" device, where it fails.
        import gptqmodel  # noqa: F401

        # The kernels that it prefers only take f16.
        quantized["backend"] = {"gptq": "torch", "awq": "torch_awq"}[method]
    model = AutoModelForCausalLM.from_pretrained(path, config=config, dtype=torch.float32, device_map=args.torch_device)
    # Files of bitsandbytes ask for bf16, whatever `dtype` says.
    for module in model.modules():
        if hasattr(module, "compute_dtype"):
            module.compute_dtype = torch.float32
            module.compute_type_is_set = True
    for t in [*model.parameters(), *model.buffers()]:
        if t.is_floating_point():
            t.data = t.data.float()
    # Some packages turn it on, and products are no longer in f32.
    torch.backends.cuda.matmul.allow_tf32 = False
    return model.eval()


def logprobs(model_path, prompt, text):
    cmd = [args.program, "logprobs", "-m", model_path, "-p", prompt, "--ref", text, "-k", "10", *options]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout.decode()
    return [{int(a): float(b) for a, b in (x.split(":") for x in line.split())} for line in out.splitlines()]


failed = 0
for path in args.models:
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = load(path)
    kinds = sorted({type(m).__name__ for m in model.modules() if "Linear" in type(m).__name__})
    assert model(torch.tensor([[0]], device=args.torch_device)).logits.dtype == torch.float32
    print(f"== {path}: {', '.join(kinds)} on {args.torch_device}, forja on {args.device}", flush=True)
    same = same_prompt = 0
    differences = []
    for prompt in PROMPTS:
        ids = tokenizer(prompt)["input_ids"]
        with torch.no_grad():
            out = model.generate(
                torch.tensor([ids], device=args.torch_device), attention_mask=torch.ones(1, len(ids), device=args.torch_device),
                max_new_tokens=args.n, do_sample=False, repetition_penalty=1.0, temperature=None, top_p=None, top_k=None,
            )[0].tolist()
            ends = model.generation_config.eos_token_id
            ends = ends if isinstance(ends, list) else [ends]
            want = out[len(ids):]
            if want and want[-1] in ends:
                want.pop()
            logits = model(torch.tensor([ids + want], device=args.torch_device)).logits[0].float().cpu()
        got_ids, got, text = generate(args.program, path, prompt, args.n, options)
        same_prompt += got_ids == ids
        reference = tokenizer.decode(want, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        # Only where the text gives the same tokens again: it is what `logprobs` takes.
        rows = logprobs(path, prompt, reference) if got_ids == ids and reference else []
        if len(rows) == len(want) + 1:
            theirs = torch.log_softmax(logits.double(), -1)
            for i, row in enumerate(rows):
                differences += [abs(theirs[len(ids) - 1 + i, t].item() - lp) for t, lp in row.items()]
        if got == want:
            same += 1
            print(f"  same  {len(want):4} tokens  {prompt[:40]!r}", flush=True)
            continue
        at = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
        gap = float("inf")
        if at < len(got) and at < len(want):
            row = logits[len(ids) - 1 + at]
            gap = (row[want[at]] - row[got[at]]).item()
        ours = margin(args.program, path, prompt, reference, options)
        failed += gap > args.tie or got_ids != ids
        print(f"  DIFF  prompt {'same' if got_ids == ids else 'DIFFERS'}, from token {at} of {len(want)}  {prompt[:40]!r}")
        print(f"        transformers gives it {gap:.4f} logits less; {ours}", flush=True)
    d = sorted(differences) or [float("nan")]
    print(f"{path}: prompts {same_prompt} of {len(PROMPTS)}, texts {same} of {len(PROMPTS)}, "
          f"log probabilities apart {sum(d) / len(d):.2e} on average, {d[-1]:.2e} at most, over {len(d)}", flush=True)
sys.exit(failed > 0)
