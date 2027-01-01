"""Greedy generation from directories of Hugging Face against transformers.

Usage: python scripts/compare_transformers.py INFERLLM DIR [DIR ...] [--device cpu]
       [--torch-device cpu] [-n 64] [--long BOXES ...] [--arch FILE.json]

Needs torch and transformers, with gptqmodel for GPTQ and AWQ models and bitsandbytes for its own.
Both sides compute in f32. For every prompt it compares the tokens of the prompt and of the text,
and then scores the text of transformers with both: the mean difference of the log probabilities
of the ten most likely tokens. Exits with 1 if a text differs by more than a tie: a gap of
`--tie` logits between the two tokens, on both sides. `--long 380` runs prompts of 380 facts, about
8500 tokens, in place of those of prompts.py. `--arch` is an architecture in JSON that this program does not
have, to know whether it is right. The two programs do not hold the model at the same time.
"""

import argparse
import gc
import subprocess
import sys

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

from compare_formats import generate
from prompts import PROMPTS, long_prompt

ap = argparse.ArgumentParser()
ap.add_argument("program")
ap.add_argument("models", nargs="+")
ap.add_argument("--device", default="cpu")
ap.add_argument("--torch-device", default="cpu")
ap.add_argument("-n", type=int, default=64)
ap.add_argument("--tie", type=float, default=0.02)
ap.add_argument("--long", type=int, nargs="*", default=[])
ap.add_argument("--arch")
args = ap.parse_args()
options = ["--device", args.device, *(["--arch", args.arch] if args.arch else [])]
prompts = [long_prompt(n) for n in args.long] or PROMPTS


def load(path):
    config = AutoConfig.from_pretrained(path)
    quantized = getattr(config, "quantization_config", None) or {}
    method = quantized.get("quant_method")
    if method in ("gptq", "awq"):
        # transformers imports it with tensors on the "meta" device, where it fails.
        import gptqmodel  # noqa: F401

        # The kernels that it prefers only take f16.
        quantized["backend"] = {"gptq": "torch", "awq": "torch_awq"}[method]
    # Ministral 3 also sees images, and is not in the list of those that only read.
    kind = AutoModelForImageTextToText if config.model_type == "mistral3" else AutoModelForCausalLM
    model = kind.from_pretrained(path, config=config, dtype=torch.float32, device_map=args.torch_device)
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


def follow(command, model_path, prompt, ids, more=()):
    """What `margin` or `logprobs` print of a prompt that these tokens follow."""
    cmd = [args.program, command, "-m", model_path, "-p", prompt, "--ref-ids", " ".join(map(str, ids)), *more, *options]
    return subprocess.run(cmd, capture_output=True, check=True).stdout.decode(errors="replace").strip()


def logprobs(model_path, prompt, ids):
    out = follow("logprobs", model_path, prompt, ids, ["-k", "10"])
    return [{int(a): float(b) for a, b in (x.split(":") for x in line.split())} for line in out.splitlines()]


def reference(tokenizer, model, prompt):
    """The tokens of the prompt, those that follow and the logits from the end of the prompt on."""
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
        logits = model(torch.tensor([ids + want], device=args.torch_device), logits_to_keep=len(want) + 1).logits[0]
    return ids, want, logits.float().cpu()


failed = 0
for path in args.models:
    # With `tekken.json` there is another tokenizer, which takes special tokens as text.
    tokenizer = AutoTokenizer.from_pretrained(path, mistral_format=False)
    model = load(path)
    kinds = sorted({type(m).__name__ for m in model.modules() if "Linear" in type(m).__name__})
    assert model(torch.tensor([[0]], device=args.torch_device)).logits.dtype == torch.float32
    print(f"== {path}: {', '.join(kinds)} on {args.torch_device}, forja on {args.device}", flush=True)
    references = [reference(tokenizer, model, prompt) for prompt in prompts]
    del model
    gc.collect()
    torch.cuda.empty_cache()
    same = same_prompt = 0
    differences = []
    for prompt, (ids, want, logits) in zip(prompts, references):
        got_ids, got, text = generate(args.program, path, prompt, args.n, options)
        same_prompt += got_ids == ids
        rows = logprobs(path, prompt, want) if got_ids == ids and want else []
        if rows:
            assert len(rows) == len(want) + 1
            theirs = torch.log_softmax(logits.double(), -1)
            for i, row in enumerate(rows):
                differences += [abs(theirs[i, t].item() - lp) for t, lp in row.items()]
        what = f"prompt of {len(ids)} tokens  {prompt[:40]!r}"
        if got == want:
            same += 1
            print(f"  same  {len(want):4} tokens  {what}", flush=True)
            continue
        at = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
        gap = float("inf")
        if at < len(got) and at < len(want):
            gap = (logits[at, want[at]] - logits[at, got[at]]).item()
        ours = follow("margin", path, prompt, want)
        failed += gap > args.tie or got_ids != ids
        print(f"  DIFF  prompt {'same' if got_ids == ids else 'DIFFERS'}, from token {at} of {len(want)}  {what}")
        print(f"        transformers gives it {gap:.4f} logits less; {ours}", flush=True)
    d = sorted(differences) or [float("nan")]
    print(f"{path}: prompts {same_prompt} of {len(prompts)}, texts {same} of {len(prompts)}, "
          f"log probabilities apart {sum(d) / len(d):.2e} on average, {d[-1]:.2e} at most, over {len(d)}", flush=True)
sys.exit(failed > 0)
