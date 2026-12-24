"""Writes tests/data/small-{qwen35,hunyuan}: tiny models with random weights, stored like the
published ones, and the logits that transformers gives with them in f64: in f32 it is off by 1.4e-4.

Usage: python scripts/gen_small_models.py INDEX_TRANSLATE_DIR HY_MT2_DIR   (needs transformers 5.27)

Only the pre-tokenizer of those directories is used.
"""

import json
import pathlib
import sys

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, HunYuanDenseV1Config
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

root = pathlib.Path(__file__).parent.parent / "tests/data"
VOCABULARY = 320
IDS = [(7 * i * i + 3 * i + 5) % 256 for i in range(40)]


def byte_chars():
    plain = [*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    rest = [b for b in range(256) if b not in plain]
    chars = {b: chr(b) for b in plain} | {b: chr(256 + i) for i, b in enumerate(rest)}
    return [chars[b] for b in range(256)]


def exact(model):
    """The logits in f64, also where the model converts to f32 inside."""
    real_float, real_to = torch.Tensor.float, torch.Tensor.to
    wide = lambda a: torch.float64 if a is torch.float32 else a
    torch.Tensor.float = torch.Tensor.double
    torch.Tensor.to = lambda t, *a, **k: real_to(t, *map(wide, a), **{n: wide(x) for n, x in k.items()})
    try:
        return model(torch.tensor([IDS])).logits[0]
    finally:
        torch.Tensor.float, torch.Tensor.to = real_float, real_to


qwen = Qwen3_5TextConfig(
    vocab_size=VOCABULARY, hidden_size=48, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2,
    num_key_value_heads=1, head_dim=32, linear_conv_kernel_dim=4, linear_key_head_dim=12, linear_value_head_dim=20,
    linear_num_key_heads=3, linear_num_value_heads=3, max_position_embeddings=512, rms_norm_eps=1e-6,
    layer_types=["linear_attention"] * 3 + ["full_attention"], tie_word_embeddings=True, eos_token_id=300,
    rope_parameters=dict(
        rope_type="default", rope_theta=10000.0, partial_rotary_factor=0.25, mrope_section=[2, 1, 1],
        mrope_interleaved=True,
    ),
)
hunyuan = HunYuanDenseV1Config(
    vocab_size=VOCABULARY, hidden_size=48, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
    num_key_value_heads=2, head_dim=16, max_position_embeddings=512, rms_norm_eps=1e-5, tie_word_embeddings=True,
    eos_token_id=300, bos_token_id=301, pad_token_id=302,
    rope_parameters=dict(rope_type="dynamic", rope_theta=10000.0, alpha=1000.0, factor=1.0),
)
for name, config, source in [("small-qwen35", qwen, sys.argv[1]), ("small-hunyuan", hunyuan, sys.argv[2])]:
    torch.manual_seed(3)
    model = AutoModelForCausalLM.from_config(config, dtype=torch.float32).eval()
    with torch.no_grad():
        for key, p in model.named_parameters():
            if key.endswith("A_log"):
                p.copy_(torch.log(torch.linspace(0.05, 6.0, p.numel())))
            elif key.endswith("dt_bias"):
                p.copy_(torch.linspace(-3.0, 0.5, p.numel()))
            elif "norm" in key:
                # Away from 0 and from 1, in the way that each kind of norm stores them.
                around = 0.0 if name == "small-qwen35" and "linear_attn.norm" not in key else 1.0
                p.copy_(around + 0.3 * torch.randn_like(p))
            else:
                p.normal_(0.0, 0.5 if "conv1d" in key else 0.15 if "embed" not in key else 1.0)
        tensors = {k: v.clone().contiguous() for k, v in model.state_dict().items() if k != "lm_head.weight"}
        logits = exact(model.double())
    target = root / name
    target.mkdir(parents=True, exist_ok=True)
    written = config.to_dict()
    if name == "small-qwen35":
        # As a model that also reads images: with parts that a text does not use.
        tensors = {k.replace("model.", "model.language_model.", 1): v for k, v in tensors.items()}
        tensors["model.visual.patch_embed.proj.weight"] = torch.zeros(2, 2)
        tensors["mtp.norm.weight"] = torch.zeros(2)
        written = dict(model_type="qwen3_5", text_config=written, tie_word_embeddings=True, vision_config={})
    else:
        written["rope_scaling"] = dict(type="dynamic", alpha=1000.0, factor=1.0)
        written["rope_theta"] = 10000.0
        del written["rope_parameters"]
    save_file(tensors, target / "model.safetensors", metadata={"format": "pt"})
    (target / "config.json").write_text(json.dumps(written, indent=1) + "\n")
    pre = json.load(open(pathlib.Path(source) / "tokenizer.json"))["pre_tokenizer"]
    tokenizer = dict(
        added_tokens=[dict(id=300, content="<|end|>", special=True)],
        pre_tokenizer=pre,
        post_processor=None,
        model=dict(type="BPE", vocab={c: i for i, c in enumerate(byte_chars())}, merges=[]),
    )
    (target / "tokenizer.json").write_text(json.dumps(tokenizer, ensure_ascii=False))
    # A token that only this file has, as in Index-Translate.
    decoder = {"303": dict(content="<think>", special=False)}
    (target / "tokenizer_config.json").write_text(json.dumps(dict(eos_token="<|end|>", added_tokens_decoder=decoder)))
    rows = [[round(x, 5) for x in row] for row in logits.tolist()]
    (target / "logits.json").write_text(json.dumps(dict(ids=IDS, logits=rows)))
    print(name, logits.shape, float(logits.std()), sum(f.stat().st_size for f in target.iterdir()))
