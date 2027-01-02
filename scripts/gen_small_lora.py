"""Writes tests/data/lora-{hunyuan,qwen35,qwen35-heads,qwen3next}: adapters of PEFT for the models of gen_small_models.py, with random
weights, and the logits that PEFT gives with them in f64.

Usage: python scripts/gen_small_lora.py   (needs transformers 5.27 and peft 0.22)
"""

import json
import pathlib

import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, HunYuanDenseV1Config
from transformers import Qwen3NextConfig
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

root = pathlib.Path(__file__).parent.parent / "tests/data"


def exact(model, ids):
    """The logits in f64, also where the model converts to f32 inside."""
    real_float, real_to = torch.Tensor.float, torch.Tensor.to
    wide = lambda a: torch.float64 if a is torch.float32 else a
    torch.Tensor.float = torch.Tensor.double
    torch.Tensor.to = lambda t, *a, **k: real_to(t, *map(wide, a), **{n: wide(x) for n, x in k.items()})
    try:
        with torch.no_grad():
            return model(input_ids=torch.tensor([ids])).logits[0]
    finally:
        torch.Tensor.float, torch.Tensor.to = real_float, real_to


ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj"]
FEED = ["gate_proj", "up_proj", "down_proj"]
for name, targets in [("hunyuan", ATTENTION + FEED), *((name, ATTENTION + FEED + ["in_proj_qkv", "in_proj_a", "out_proj"]) for name in ["qwen35", "qwen35-heads"]),
    ("qwen3next", ["in_proj_qkvz", "in_proj_ba", "out_proj", "o_proj"])]:
    source = root / f"small-{name}"
    written = json.loads((source / "config.json").read_text())
    tensors = load_file(source / "model.safetensors")
    if name == "qwen3next":
        config = Qwen3NextConfig(**written)
    elif name != "hunyuan":
        config = Qwen3_5TextConfig(**written["text_config"])
        tensors = {k.replace("model.language_model.", "model."): v for k, v in tensors.items()}
        tensors = {k: v for k, v in tensors.items() if not k.startswith(("model.visual.", "mtp."))}
    else:
        config = HunYuanDenseV1Config(**written)
    # The other way to calculate experts takes no f64.
    config._experts_implementation = "eager"
    model = AutoModelForCausalLM.from_config(config, dtype=torch.float32).eval()
    missing = model.load_state_dict(tensors, strict=False)
    assert missing.missing_keys == ["lm_head.weight"][: config.tie_word_embeddings] and not missing.unexpected_keys, missing
    model.tie_weights()
    case = json.loads((source / "logits.json").read_text())
    plain = exact(model.double(), case["ids"])
    assert (plain - torch.tensor(case["logits"], dtype=torch.float64)).abs().max() < 2e-5, "not the model of the logits"

    torch.manual_seed(5)
    peft = get_peft_model(model.float(), LoraConfig(r=2, lora_alpha=6, target_modules=targets)).eval()
    with torch.no_grad():
        for key, p in peft.named_parameters():
            if "lora_" in key:
                p.normal_(0.0, 0.15)
    target = root / f"lora-{name}"
    peft.save_pretrained(target)
    (target / "README.md").unlink()
    if name.startswith("qwen35"):
        # As trained over the model that also reads images, whose names have one part more.
        path = target / "adapter_model.safetensors"
        save_file({k.replace(".model.layers.", ".model.language_model.layers."): v for k, v in load_file(path).items()}, path)
    logits = exact(peft.double(), case["ids"])
    rows = [[round(x, 5) for x in row] for row in logits.tolist()]
    (target / "logits.json").write_text(json.dumps(dict(ids=case["ids"], logits=rows)))
    print(name, float((logits - plain).abs().max()), sum(f.stat().st_size for f in target.iterdir()))
