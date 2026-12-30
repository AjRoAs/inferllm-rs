"""Writes tests/data/small-{mixtral,mamba,qwen2moe,qwen3moe}: tiny Mixtral, Mamba and Qwen MoE models with random
weights in Hugging Face layout, and the exact logits that `transformers` gives in f64.

Usage: python scripts/gen_stage5_models.py [NAME...]   (needs torch, transformers, safetensors, numpy)
"""

import json
import pathlib
import sys

import torch
from safetensors.torch import save_file
from transformers import (
    MambaConfig, MambaForCausalLM, MixtralConfig, MixtralForCausalLM,
    Qwen2MoeConfig, Qwen2MoeForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM,
)

root = pathlib.Path(__file__).parent.parent / "tests/data"
VOCABULARY = 320
IDS = [(7 * i * i + 3 * i + 5) % 256 for i in range(32)]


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


def write_tokenizer(target: pathlib.Path):
    # Minimal byte-level BPE tokenizer matching tests/data/small-qwen35.
    regex = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    tokenizer = dict(
        added_tokens=[dict(id=300, content="<|end|>", special=True)],
        pre_tokenizer=dict(
            type="Sequence",
            pretokenizers=[
                dict(type="Split", pattern=dict(Regex=regex), behavior="Isolated", invert=False),
                dict(type="ByteLevel", add_prefix_space=False, trim_offsets=False, use_regex=False),
            ],
        ),
        post_processor=None,
        model=dict(type="BPE", vocab={c: i for i, c in enumerate(byte_chars())}, merges=[]),
    )
    (target / "tokenizer.json").write_text(json.dumps(tokenizer, ensure_ascii=False))
    (target / "tokenizer_config.json").write_text(json.dumps(dict(eos_token="<|end|>")))


# 1. Mixtral (MoE: 4 experts, top_k=2, 2 layers, GQA 4/2 heads)
mixtral_cfg = MixtralConfig(
    vocab_size=VOCABULARY,
    hidden_size=48,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=12,
    num_local_experts=4,
    num_experts_per_tok=2,
    max_position_embeddings=512,
    rms_norm_eps=1e-5,
    rope_theta=10000.0,
    tie_word_embeddings=True,
    eos_token_id=300,
)

# 2. Mamba-1 (2 layers, d_model=48, d_state=8, d_conv=4, expand=2, dt_rank=4)
mamba_cfg = MambaConfig(
    vocab_size=VOCABULARY,
    hidden_size=48,
    state_size=8,
    num_hidden_layers=2,
    conv_kernel=4,
    expand=2,
    intermediate_size=96,
    time_step_rank=4,
    use_bias=False,
    use_conv_bias=True,
    layer_norm_epsilon=1e-5,
    tie_word_embeddings=True,
    eos_token_id=300,
)

# 3. Qwen2-MoE and Qwen3-MoE. As those published: only Qwen3-MoE scales the weights of the chosen experts to add up to 1.
qwen = dict(
    vocab_size=VOCABULARY,
    hidden_size=48,
    intermediate_size=64,
    moe_intermediate_size=32,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    num_experts=6,
    num_experts_per_tok=3,
    max_position_embeddings=512,
    rms_norm_eps=1e-6,
    tie_word_embeddings=False,
    eos_token_id=300,
)
qwen2_cfg = Qwen2MoeConfig(**qwen, shared_expert_intermediate_size=40, norm_topk_prob=False)
qwen3_cfg = Qwen3MoeConfig(**qwen, head_dim=16, norm_topk_prob=True)
for config in (mixtral_cfg, qwen2_cfg, qwen3_cfg):
    config._experts_implementation = "eager"


def by_expert(tensors):
    """Those of each expert apart, as in the files of Qwen, and not stacked as transformers has them."""
    out = {}
    for key, t in tensors.items():
        start, stacked, which = key.partition(".experts.")
        if not stacked:
            out[key] = t
            continue
        for e, one in enumerate(t):
            parts = zip(("gate_proj", "up_proj"), one.chunk(2)) if which == "gate_up_proj" else [(which, one)]
            for proj, part in parts:
                out[f"{start}.experts.{e}.{proj}.weight"] = part.clone()
    return out


for name, cls, config in [
    ("small-mixtral", MixtralForCausalLM, mixtral_cfg),
    ("small-mamba", MambaForCausalLM, mamba_cfg),
    ("small-qwen2moe", Qwen2MoeForCausalLM, qwen2_cfg),
    ("small-qwen3moe", Qwen3MoeForCausalLM, qwen3_cfg),
]:
    if sys.argv[1:] and name not in sys.argv[1:]:
        continue
    torch.manual_seed(7)
    model = cls(config).eval()
    with torch.no_grad():
        for key, p in model.named_parameters():
            if key.endswith("A_log"):
                p.copy_(torch.log(torch.linspace(0.5, 4.0, p.numel())).reshape_as(p))
            elif key.endswith("dt_proj.bias"):
                p.copy_(torch.linspace(-2.0, 0.2, p.numel()))
            elif key.endswith(".D"):
                p.copy_(1.0 + 0.2 * torch.randn_like(p))
            elif "norm" in key:
                p.copy_(1.0 + 0.2 * torch.randn_like(p))
            elif "gate" in key and name == "small-mixtral" or key.endswith("mlp.gate.weight"):
                # Well-separated router weights so top-k never ties between f32 and f64.
                p.normal_(0.0, 0.8)
            else:
                p.normal_(0.0, 0.4 if "conv1d" in key else 0.15 if "embed" not in key else 1.0)
        tensors = {
            k: v.clone().float().contiguous()
            for k, v in model.state_dict().items()
            if k != "lm_head.weight" or not config.tie_word_embeddings
        }
        # Re-load the f32 rounded weights before running f64 reference so f32 and f64 start from identical weights.
        for k, v in tensors.items():
            model.state_dict()[k].copy_(v)
        if hasattr(model, "tie_weights"):
            model.tie_weights()
        logits = exact(model.double())

    target = root / name
    target.mkdir(parents=True, exist_ok=True)
    written = config.to_dict()
    if "qwen" in name:
        tensors = by_expert(tensors)
    save_file(tensors, target / "model.safetensors", metadata={"format": "pt"})
    (target / "config.json").write_text(json.dumps(written, indent=1) + "\n")
    write_tokenizer(target)
    rows = [[round(x, 5) for x in row] for row in logits.tolist()]
    (target / "logits.json").write_text(json.dumps(dict(ids=IDS, logits=rows)))
    print(name, logits.shape, float(logits.std()))
    for k, v in tensors.items():
        if "layers.0." in k or "layers." not in k:
            print(" ", k, tuple(v.shape))
