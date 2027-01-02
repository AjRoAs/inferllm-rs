"""Writes tests/data/small-*: a tiny model with random weights for each architecture of crates/inferllm-model/src/arch,
stored like the published ones, and the logits that transformers gives with it in f64: in f32 it is off by 1.4e-4.
That of Dory 2.0 is of gen_small_dory.py.

Usage: python scripts/gen_small_models.py [--out DIR] [NAME...]   (needs torch and transformers 5.27)

To add one, write its line in MODELS. Its weights depend only on it, so the others stay as they are.
"""

import argparse
import json
import pathlib
import re

import torch
import transformers as t
from safetensors.torch import save_file

VOCABULARY = 320


def usual(**more):
    """The sizes of most of them."""
    sizes = dict(
        vocab_size=VOCABULARY, hidden_size=48, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=512, rms_norm_eps=1e-6, tie_word_embeddings=False,
        eos_token_id=300, bos_token_id=301, pad_token_id=302,
    )
    return sizes | more


LFM2 = dict(
    vocab_size=VOCABULARY, hidden_size=48, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, conv_L_cache=3,
    layer_types=["conv", "full_attention", "conv", "conv"], max_position_embeddings=512, norm_eps=1e-5, eos_token_id=300,
    rope_parameters=dict(rope_type="default", rope_theta=10000.0),
)
QWEN35 = dict(
    vocab_size=VOCABULARY, hidden_size=48, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2,
    num_key_value_heads=1, head_dim=32, linear_conv_kernel_dim=4, linear_key_head_dim=12, linear_value_head_dim=20,
    linear_num_key_heads=3, linear_num_value_heads=3, max_position_embeddings=512, rms_norm_eps=1e-6,
    layer_types=["linear_attention"] * 3 + ["full_attention"], tie_word_embeddings=True, eos_token_id=300,
    rope_parameters=dict(
        rope_type="default", rope_theta=10000.0, partial_rotary_factor=0.25, mrope_section=[2, 1, 1],
        mrope_interleaved=True,
    ),
)
# With a table of groups of tokens that is not too small, and fewer tokens to choose than the text has.
QWEN4 = QWEN35 | dict(
    tie_word_embeddings=False, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
    layer_types=["linear_attention", "linear_attention", "full_attention", "linear_attention", "full_attention"],
    num_hidden_layers=5, output_gate_type="sigmoid", hc_count=3, hc_lowrank=20, indexer_n_heads=3, indexer_kv_heads=1,
    indexer_head_dim=16, indexer_budget=8, indexer_compress_ratio=4,
)
HUNYUAN = dict(
    vocab_size=VOCABULARY, hidden_size=48, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
    num_key_value_heads=2, head_dim=16, max_position_embeddings=512, rms_norm_eps=1e-5, tie_word_embeddings=True,
    eos_token_id=300, bos_token_id=301, pad_token_id=302,
    rope_parameters=dict(rope_type="dynamic", rope_theta=10000.0, alpha=1000.0, factor=1.0),
)
MIXTRAL = dict(
    vocab_size=VOCABULARY, hidden_size=48, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
    num_key_value_heads=2, head_dim=12, num_local_experts=4, num_experts_per_tok=2, max_position_embeddings=512,
    rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=True, eos_token_id=300,
)
MAMBA = dict(
    vocab_size=VOCABULARY, hidden_size=48, state_size=8, num_hidden_layers=2, conv_kernel=4, expand=2,
    intermediate_size=96, time_step_rank=4, use_bias=False, use_conv_bias=True, layer_norm_epsilon=1e-5,
    tie_word_embeddings=True, eos_token_id=300,
)
MAMBA2 = dict(
    vocab_size=VOCABULARY, hidden_size=48, state_size=8, num_hidden_layers=2, conv_kernel=4, expand=2, num_heads=6,
    head_dim=16, n_groups=2, layer_norm_epsilon=1e-5, eos_token_id=300, bos_token_id=301, pad_token_id=302,
)
# Of the kinds that the published ones have: mostly without attention, and without positions in it.
HYBRID = dict(
    layer_types=["mamba", "attention", "mamba"], num_hidden_layers=3, mamba_n_heads=6, mamba_d_state=8, mamba_d_conv=4,
    mamba_expand=2, mamba_n_groups=1, embedding_multiplier=3.0, residual_multiplier=0.4, attention_multiplier=0.2,
    logits_scaling=2.5, position_embedding_type="nope", shared_intermediate_size=40,
)
# Mamba 2 is as wide as it wants.
FALCON_H1 = dict(
    mamba_d_ssm=48, mamba_n_heads=6, mamba_d_head=8, mamba_d_state=8, mamba_n_groups=2, mamba_norm_before_gate=False,
    head_dim=12, mamba_rms_norm=False, embedding_multiplier=2.5, lm_head_multiplier=0.5, key_multiplier=0.7,
    attention_in_multiplier=1.5, attention_out_multiplier=0.6, ssm_in_multiplier=1.25, ssm_out_multiplier=0.8,
    mlp_multipliers=[0.9, 0.6], ssm_multipliers=[0.35, 0.5, 0.7, 1.4, 1.1],
)
# As those published: only Qwen3-MoE scales the weights of the chosen experts to add up to 1.
QWEN_MOE = dict(
    vocab_size=VOCABULARY, hidden_size=48, intermediate_size=64, moe_intermediate_size=32, num_hidden_layers=2,
    num_attention_heads=4, num_key_value_heads=2, num_experts=6, num_experts_per_tok=3, max_position_embeddings=512,
    rms_norm_eps=1e-6, tie_word_embeddings=False, eos_token_id=300,
)
# With a window shorter than the text, and layers with it and without it.
GEMMA = dict(head_dim=16, tie_word_embeddings=True, sliding_window=9, query_pre_attn_scalar=16)

TIED = dict(tie_word_embeddings=True)
# A third of a head of 12 values.
PARTIAL = dict(rope_type="default", rope_theta=10000.0, partial_rotary_factor=1 / 3)
# As those published: the first layer without experts, and two experts that every token goes through.
APART = dict(
    num_hidden_layers=3, moe_intermediate_size=24, n_routed_experts=8, num_experts_per_tok=3, n_shared_experts=2,
    first_k_dense_replace=1, routed_scaling_factor=1.5,
)
LATENT = dict(**APART, num_key_value_heads=4, kv_lora_rank=20, qk_nope_head_dim=10, qk_rope_head_dim=6, v_head_dim=14)


def yarn(scale):
    """Past the positions that it was trained with."""
    return dict(
        rope_type="yarn", rope_theta=10000.0, factor=8.0, original_max_position_embeddings=16, beta_fast=32.0,
        beta_slow=1.0, mscale=scale, mscale_all_dim=scale)


GRANITE = dict(
    embedding_multiplier=3.0, residual_multiplier=0.4, attention_multiplier=0.2, logits_scaling=2.5,
    num_local_experts=6, num_experts_per_tok=3)
# Windows where the published ones have them.
SWASH = dict(
    num_hidden_layers=5, sliding_window=9, layer_types=["full_attention", "sliding_attention", "sliding_attention", "full_attention",
                                                        "sliding_attention"])
# The first layer without experts and the last one without a window.
COHERE_MOE = dict(
    tie_word_embeddings=True, head_dim=16, logit_scale=0.5, num_hidden_layers=5, sliding_window=9, num_experts=6,
    num_experts_per_tok=3, num_shared_experts=2, first_k_dense_replace=1, prefix_dense_intermediate_size=40)

MODELS = {
    "llama": (t.LlamaForCausalLM, lambda: t.LlamaConfig(**usual(rope_parameters=dict(
        rope_type="llama3", rope_theta=10000.0, factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0,
        original_max_position_embeddings=32)))),
    # The text passes the positions that it was trained with, so its queries grow.
    "mistral3": (t.Ministral3ForCausalLM, lambda: t.Ministral3Config(**usual(head_dim=16, rope_parameters=dict(
        rope_type="yarn", rope_theta=1000000.0, factor=16.0, original_max_position_embeddings=16, beta_fast=32.0,
        beta_slow=1.0, mscale=1.0, mscale_all_dim=1.0, llama_4_scaling_beta=0.1)))),
    "qwen2": (t.Qwen2ForCausalLM, lambda: t.Qwen2Config(**usual())),
    "qwen3": (t.Qwen3ForCausalLM, lambda: t.Qwen3Config(**usual(head_dim=16))),
    "qwen2moe": (t.Qwen2MoeForCausalLM, lambda: t.Qwen2MoeConfig(
        **QWEN_MOE, shared_expert_intermediate_size=40, norm_topk_prob=False)),
    "qwen3moe": (t.Qwen3MoeForCausalLM, lambda: t.Qwen3MoeConfig(**QWEN_MOE, head_dim=16, norm_topk_prob=True)),
    "qwen35": (t.Qwen3_5ForCausalLM, lambda: t.Qwen3_5TextConfig(**QWEN35)),
    # Three heads for each key, and two.
    "qwen35-heads": (t.Qwen3_5ForCausalLM, lambda: t.Qwen3_5TextConfig(**QWEN35 | dict(linear_num_key_heads=2, linear_num_value_heads=6))),
    "qwen35moe": (t.Qwen3_5MoeForCausalLM, lambda: t.Qwen3_5MoeTextConfig(**QWEN35 | dict(linear_num_key_heads=2, linear_num_value_heads=4,
        tie_word_embeddings=False, moe_intermediate_size=32, shared_expert_intermediate_size=40, num_experts=6, num_experts_per_tok=3))),
    "qwen3next": (t.Qwen3NextForCausalLM, lambda: t.Qwen3NextConfig(**QWEN35 | dict(linear_num_key_heads=2, linear_num_value_heads=4,
        tie_word_embeddings=False, moe_intermediate_size=32, shared_expert_intermediate_size=40, num_experts=6, num_experts_per_tok=3,
        rope_parameters=dict(rope_type="default", rope_theta=10000.0, partial_rotary_factor=0.25)))),
    "qwen4": (t.Qwen4ForCausalLM, lambda: t.Qwen4TextConfig(**QWEN4)),
    "qwen4moe": (t.Qwen4MoeForCausalLM, lambda: t.Qwen4MoeTextConfig(**QWEN4 | dict(
        moe_intermediate_size=32, shared_expert_intermediate_size=40, num_experts=6, num_experts_per_tok=3, ple_layer_ids=[2],
        ple_embed_dim=48, ple_conv_kernel_size=4, ngram_size=3, heads_per_ngram=2, ngram_vocab_size_base=50,
        make_ngram_vocab_size_divisible_by=16, split_ngram_parts=3))),
    "gemma": (t.GemmaForCausalLM, lambda: t.GemmaConfig(**usual(head_dim=16, tie_word_embeddings=True))),
    "gemma2": (t.Gemma2ForCausalLM, lambda: t.Gemma2Config(**usual(
        **GEMMA, num_hidden_layers=3, attn_logit_softcapping=5.0, final_logit_softcapping=20.0))),
    "gemma3": (t.Gemma3ForCausalLM, lambda: t.Gemma3TextConfig(**usual(
        **GEMMA, num_hidden_layers=7, rope_parameters=dict(
            full_attention=dict(rope_type="linear", rope_theta=1000000.0, factor=2.0),
            sliding_attention=dict(rope_type="default", rope_theta=10000.0))))),
    "hunyuan": (t.HunYuanDenseV1ForCausalLM, lambda: t.HunYuanDenseV1Config(**HUNYUAN)),
    # As in the published files, the settings of the experts are a list with one for each layer.
    "hunyuan-moe": (t.HunYuanMoEV1ForCausalLM, lambda: t.HunYuanMoEV1Config(**HUNYUAN | dict(
        head_dim=12, num_experts=6, moe_topk=[3, 3], moe_intermediate_size=[64, 64], num_shared_expert=[1, 1]))),
    # Half of each head rotates.
    "minimax-m2": (t.MiniMaxM2ForCausalLM, lambda: t.MiniMaxM2Config(**usual(
        head_dim=16, rotary_dim=8, num_local_experts=6, num_experts_per_tok=3, scoring_func="sigmoid", rope_theta=10000.0))),
    # The first layer without experts, and another after the last one that guesses several tokens at once.
    "hy_v3": (t.HYV3ForCausalLM, lambda: t.HYV3Config(**usual(
        num_hidden_layers=3, head_dim=16, moe_intermediate_size=24, num_experts=8, num_experts_per_tok=3, num_shared_experts=2,
        router_scaling_factor=1.5, first_k_dense_replace=1, num_nextn_predict_layers=1,
        rope_parameters=dict(rope_type="default", rope_theta=10000.0)))),
    "mixtral": (t.MixtralForCausalLM, lambda: t.MixtralConfig(**MIXTRAL)),
    "mamba": (t.MambaForCausalLM, lambda: t.MambaConfig(**MAMBA)),
    "mamba2": (t.Mamba2ForCausalLM, lambda: t.Mamba2Config(**MAMBA2)),
    "granite": (t.GraniteForCausalLM, lambda: t.GraniteConfig(**usual(
        embedding_multiplier=3.0, residual_multiplier=0.4, attention_multiplier=0.2, logits_scaling=2.5))),
    "granitehybrid": (t.GraniteMoeHybridForCausalLM, lambda: t.GraniteMoeHybridConfig(**usual(
        **{**HYBRID, "shared_intermediate_size": 64}, num_local_experts=0, num_experts_per_tok=0))),
    "granitehybrid-experts": (t.GraniteMoeHybridForCausalLM, lambda: t.GraniteMoeHybridConfig(**usual(
        **HYBRID, num_local_experts=4, num_experts_per_tok=2))),
    "falcon-h1": (t.FalconH1ForCausalLM, lambda: t.FalconH1Config(**usual(**FALCON_H1))),
    # With the norm, and the table of embeddings again at the end, which then has two factors.
    "falcon-h1-tied": (t.FalconH1ForCausalLM, lambda: t.FalconH1Config(**{
        **usual(**FALCON_H1), "mamba_rms_norm": True, "tie_word_embeddings": True, "key_multiplier": 1.0})),
    # Layers 1 and 3 have experts, and layer 2 attention.
    "lfm2": (t.Lfm2ForCausalLM, lambda: t.Lfm2Config(**LFM2, intermediate_size=90, block_multiple_of=8)),
    # Each kind of attention, and a window shorter than the text.
    "lfm3": (t.Lfm3ForCausalLM, lambda: t.Lfm3Config(**{k: v for k, v in LFM2.items() if k != "rope_parameters"} | dict(
        intermediate_size=64, head_dim=16, conv_L_cache=7, sliding_window=8, pad_token_id=0,
        layer_types=["conv", "sliding_attention", "conv", "full_attention"]))),
    # As in the published files, each expert apart, and the first layer without them.
    "lfm2moe": (t.Lfm2MoeForCausalLM, lambda: t.Lfm2MoeConfig(**LFM2, intermediate_size=64, moe_intermediate_size=32, num_dense_layers=1,
        num_experts=6, num_experts_per_tok=3)),
    "jamba": (t.JambaForCausalLM, lambda: t.JambaConfig(**usual(
        num_hidden_layers=4, num_experts=4, num_experts_per_tok=2, attn_layer_period=4, attn_layer_offset=2,
        mamba_d_state=8, mamba_d_conv=4, mamba_expand=2, mamba_dt_rank=3))),
    # With a layer that does not rotate.
    "smollm3": (t.SmolLM3ForCausalLM, lambda: t.SmolLM3Config(**usual(num_hidden_layers=5))),
    "ernie4_5": (t.Ernie4_5ForCausalLM, lambda: t.Ernie4_5Config(**usual(head_dim=16, use_bias=True))),
    "seed_oss": (t.SeedOssForCausalLM, lambda: t.SeedOssConfig(**usual(head_dim=16))),
    "arcee": (t.ArceeForCausalLM, lambda: t.ArceeConfig(**usual())),
    "phi3": (t.Phi3ForCausalLM, lambda: t.Phi3Config(**usual(sliding_window=9))),
    "glm4": (t.Glm4ForCausalLM, lambda: t.Glm4Config(**usual(head_dim=16))),
    "exaone4": (t.Exaone4ForCausalLM, lambda: t.Exaone4Config(**usual(num_hidden_layers=4, sliding_window=9))),
    "olmo": (t.OlmoForCausalLM, lambda: t.OlmoConfig(**usual(clip_qkv=0.5))),
    "olmo2": (t.Olmo2ForCausalLM, lambda: t.Olmo2Config(**usual())),
    "olmo3": (t.Olmo3ForCausalLM, lambda: t.Olmo3Config(**usual(
        num_hidden_layers=4, sliding_window=9, rope_parameters=dict(
            full_attention=dict(rope_type="linear", rope_theta=10000.0, factor=2.0),
            sliding_attention=dict(rope_type="default", rope_theta=10000.0))))),
    "command-r": (t.CohereForCausalLM, lambda: t.CohereConfig(**usual(**TIED, layer_norm_eps=1e-5, logit_scale=0.5))),
    "cohere2": (t.Cohere2ForCausalLM, lambda: t.Cohere2Config(**usual(
        **TIED, layer_norm_eps=1e-5, logit_scale=0.5, num_hidden_layers=4, sliding_window=9))),
    "phi2": (t.PhiForCausalLM, lambda: t.PhiConfig(**usual(layer_norm_eps=1e-5))),
    "stablelm": (t.StableLmForCausalLM, lambda: t.StableLmConfig(**usual(
        layer_norm_eps=1e-5, use_qkv_bias=True, rope_parameters=PARTIAL))),
    "stablelm-parallel": (t.StableLmForCausalLM, lambda: t.StableLmConfig(**usual(
        layer_norm_eps=1e-5, use_parallel_residual=True, rope_parameters=PARTIAL))),
    "gptneox": (t.GPTNeoXForCausalLM, lambda: t.GPTNeoXConfig(**usual(layer_norm_eps=1e-5, rope_parameters=PARTIAL))),
    "gptneox-serial": (t.GPTNeoXForCausalLM, lambda: t.GPTNeoXConfig(**usual(
        layer_norm_eps=1e-5, use_parallel_residual=False, rope_parameters=PARTIAL))),
    "starcoder2": (t.Starcoder2ForCausalLM, lambda: t.Starcoder2Config(**usual(**TIED, sliding_window=9))),
    "deepseek2": (t.DeepseekV2ForCausalLM, lambda: t.DeepseekV2Config(**usual(
        **LATENT, q_lora_rank=None, rope_parameters=yarn(0.707)))),
    "deepseek3": (t.DeepseekV3ForCausalLM, lambda: t.DeepseekV3Config(**usual(
        **LATENT, q_lora_rank=12, n_group=4, topk_group=2, rope_parameters=yarn(1.0)))),
    # The text passes several times the positions that it was trained with, and its queries grow each time.
    "mistral4": (t.Mistral4ForCausalLM, lambda: t.Mistral4Config(**usual(
        **LATENT, q_lora_rank=12, rope_parameters=yarn(1.0) | dict(original_max_position_embeddings=7, llama_4_scaling_beta=0.1)))),
    "glm4moe": (t.Glm4MoeForCausalLM, lambda: t.Glm4MoeConfig(**usual(
        **APART, head_dim=16, attention_bias=True, use_qk_norm=True, n_group=4, topk_group=2))),
    "dots1": (t.Dots1ForCausalLM, lambda: t.Dots1Config(**usual(**APART, head_dim=16, norm_topk_prob=True))),
    "olmoe": (t.OlmoeForCausalLM, lambda: t.OlmoeConfig(**usual(num_experts=6, num_experts_per_tok=3))),
    "granitemoe": (t.GraniteMoeForCausalLM, lambda: t.GraniteMoeConfig(**usual(**GRANITE))),
    "granitemoe-shared": (t.GraniteMoeSharedForCausalLM, lambda: t.GraniteMoeSharedConfig(**usual(
        **GRANITE, shared_intermediate_size=40))),
    # Layers of both kinds that do not rotate, and another base in the others.
    "granite_swa": (t.GraniteSWAForCausalLM, lambda: t.GraniteSWAConfig(**usual(
        **SWASH, tie_word_embeddings=True, embedding_multiplier=3.0, residual_multiplier=0.4, attention_multiplier=0.2,
        logits_scaling=2.5, layer_rope_theta=[5000.0, 0, 5000.0, 0, 5000.0]))),
    "granitemoe_swa": (t.GraniteMoeSWAForCausalLM, lambda: t.GraniteMoeSWAConfig(**usual(
        **SWASH, **GRANITE, tie_word_embeddings=True, shared_intermediate_size=40))),
    # Experts in layers 1 and 3 of 4.
    "ernie4_5-moe": (t.Ernie4_5_MoeForCausalLM, lambda: t.Ernie4_5_MoeConfig(**usual(
        num_hidden_layers=4, moe_intermediate_size=24, moe_num_experts=8, moe_k=3, moe_num_shared_experts=2,
        moe_layer_start_index=1, moe_layer_interval=2, use_bias=True))),
    "cohere2moe": (t.Cohere2MoeForCausalLM, lambda: t.Cohere2MoeConfig(**usual(
        **COHERE_MOE, layer_norm_eps=1e-5, rms_norm_eps=None))),
    "cohere2moe-sigmoid": (t.Cohere2MoeForCausalLM, lambda: t.Cohere2MoeConfig(**usual(
        **COHERE_MOE, expert_selection_fn="sigmoid", norm_topk_prob=True))),
    # The text passes the positions that it was trained with and the window of the first and third layers.
    "gpt-oss": (t.GptOssForCausalLM, lambda: t.GptOssConfig(**usual(
        num_hidden_layers=3, head_dim=16, sliding_window=9, num_local_experts=6, num_experts_per_tok=3,
        rope_parameters=dict(rope_type="yarn", rope_theta=150000.0, factor=32.0, beta_fast=32.0, beta_slow=1.0,
                             truncate=False, original_max_position_embeddings=16)))),
    "exaone-moe": (t.ExaoneMoeForCausalLM, lambda: t.ExaoneMoeConfig(**usual(
        num_hidden_layers=5, head_dim=16, sliding_window=9, moe_intermediate_size=24, num_experts=8, num_experts_per_tok=3,
        num_shared_experts=2, routed_scaling_factor=2.5))),
    # Two layers without experts, and two with them and a window before the last one.
    "flint": (t.FlintForCausalLM, lambda: t.FlintConfig(**usual(
        num_hidden_layers=5, head_dim=16, sliding_window=9, moe_intermediate_size=24, shared_expert_intermediate_size=48,
        num_experts=8, num_experts_per_tok=3))),
    # The text passes the positions that it was trained with and the window, which are of other layers than usual.
    "mellum": (t.MellumForCausalLM, lambda: t.MellumConfig(**usual(
        num_hidden_layers=4, head_dim=16, sliding_window=9, moe_intermediate_size=32, num_experts=6, num_experts_per_tok=3,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "sliding_attention"], num_mtp_layers=1,
        rope_parameters=dict(
            full_attention=dict(rope_type="yarn", rope_theta=500000.0, factor=16.0, original_max_position_embeddings=16,
                                beta_fast=32.0, beta_slow=1.0, attention_factor=1.2772588722239782),
            sliding_attention=dict(rope_type="default", rope_theta=10000.0))))),
    "nemotron": (t.NemotronForCausalLM, lambda: t.NemotronConfig(**usual(head_dim=16, attention_bias=True))),
}
# The text passes the window. In the first one the last three layers read the keys and values of the first three, and each
# layer gets something of its own of every token. In the others the keys are also the values of the layers without a window.
GEMMA4 = dict(
    vocab_size=VOCABULARY, vocab_size_per_layer_input=VOCABULARY, hidden_size=48, intermediate_size=64, num_attention_heads=4,
    head_dim=16, global_head_dim=32, max_position_embeddings=512, sliding_window=9, final_logit_softcapping=20.0, eos_token_id=300,
    bos_token_id=301, pad_token_id=302,
)
SEES_ALL = dict(num_hidden_layers=3, num_key_value_heads=4, num_global_key_value_heads=2, attention_k_eq_v=True, hidden_size_per_layer_input=0,
                layer_types=["sliding_attention", "full_attention", "full_attention"])
MODELS |= {
    "gemma4": (t.Gemma4ForCausalLM, lambda: t.Gemma4TextConfig(**GEMMA4, num_hidden_layers=6, num_key_value_heads=1, num_kv_shared_layers=3,
        hidden_size_per_layer_input=8, use_double_wide_mlp=True, layer_types=["sliding_attention", "sliding_attention", "full_attention"] * 2)),
    "gemma4-dense": (t.Gemma4ForCausalLM, lambda: t.Gemma4TextConfig(**GEMMA4, **SEES_ALL)),
    "gemma4-moe": (t.Gemma4ForCausalLM, lambda: t.Gemma4TextConfig(**GEMMA4, **SEES_ALL, enable_moe_block=True, num_experts=6, top_k_experts=3,
        moe_intermediate_size=32)),
}
# Those that read a whole text at once, and what gives its states. Their case has the states of a pair of texts and, if they
# have a classifier, its score.
def encoder(**more):
    return usual(pad_token_id=1, **{"num_labels": 1, "num_key_value_heads": 4, **more})


class JinaBertModel(torch.nn.Module):
    """Jina v2, that transformers does not have: after the code that comes with its models, whose names it keeps. With
    `ranks`, as their rerankers v1, and without it as the model for code, which has more norms."""

    ranks = False

    def __init__(self, c):
        super().__init__()
        nn, size, self.config = torch.nn, c.hidden_size, c
        norm = lambda: nn.LayerNorm(size, eps=c.layer_norm_eps)
        part = lambda **named: nn.ModuleDict({k: v if isinstance(v, nn.Module) else part(**v) for k, v in named.items()})
        self.embeddings = part(word_embeddings=nn.Embedding(c.vocab_size, size), token_type_embeddings=nn.Embedding(c.type_vocab_size, size),
                               LayerNorm=norm())

        def layer():
            own = dict(query=nn.Linear(size, size), key=nn.Linear(size, size), value=nn.Linear(size, size))
            attention = dict(self=own, output=dict(dense=nn.Linear(size, size), LayerNorm=norm()))
            if self.ranks:
                mlp = dict(gated_layers=nn.Linear(size, 2 * c.intermediate_size, bias=False), wo=nn.Linear(c.intermediate_size, size), layernorm=norm())
                return part(attention=attention, mlp=mlp)
            own |= dict(layer_norm_q=norm(), layer_norm_k=norm())
            mlp = dict(up_gated_layer=nn.Linear(size, 2 * c.intermediate_size, bias=False), down_layer=nn.Linear(c.intermediate_size, size))
            return part(attention=attention, mlp=mlp, layer_norm_1=norm(), layer_norm_2=norm())

        self.encoder = part(layer=nn.ModuleList(layer() for _ in range(c.num_hidden_layers)))
        if self.ranks:
            self.pooler, self.classifier = part(dense=nn.Linear(size, size)), nn.Linear(size, 1)

    def slopes(self, heads):
        """Of ALiBi, where the rerankers halve those after the last power of 2."""
        usual = lambda n: [2.0 ** (-8.0 * (i + 1) / n) for i in range(n)]
        power = 2 ** (heads.bit_length() - 1)
        more = usual(2 * power)[0::2][: heads - power]
        return usual(power) + [s / 2 if self.ranks else s for s in more]

    def states(self, ids, kinds):
        c, e = self.config, self.embeddings
        x = e["LayerNorm"](e["word_embeddings"](ids[0]) + e["token_type_embeddings"](kinds[0]))
        n, heads = len(x), c.num_attention_heads
        at = torch.arange(n)
        slopes = torch.tensor(self.slopes(heads), dtype=torch.float32).to(x.dtype)
        bias = -slopes[:, None, None] * (at[:, None] - at).abs()
        split = lambda y: y.reshape(n, heads, -1).transpose(0, 1)
        for layer in self.encoder["layer"]:
            own, out, mlp = layer["attention"]["self"], layer["attention"]["output"], layer["mlp"]
            q, k, v = own["query"](x), own["key"](x), own["value"](x)
            if not self.ranks:
                q, k = own["layer_norm_q"](q), own["layer_norm_k"](k)
            q, k, v = split(q), split(k), split(v)
            seen = (q @ k.transpose(1, 2) / q.shape[-1] ** 0.5 + bias).softmax(-1) @ v
            a = out["LayerNorm"](out["dense"](seen.transpose(0, 1).reshape(n, -1)) + x)
            a = a if self.ranks else layer["layer_norm_1"](x + a)
            gate, up = mlp["gated_layers" if self.ranks else "up_gated_layer"](a).chunk(2, -1)
            y = mlp["wo" if self.ranks else "down_layer"](torch.nn.functional.gelu(gate) * up)
            x = (mlp["layernorm"] if self.ranks else layer["layer_norm_2"])(a + y)
        return x

    def base_model(self, ids, token_type_ids):
        return t.modeling_outputs.BaseModelOutput(last_hidden_state=self.states(ids, token_type_ids)[None])

    def forward(self, ids, token_type_ids):
        first = self.states(ids, token_type_ids)[:1]
        return t.modeling_outputs.SequenceClassifierOutput(logits=self.classifier(self.pooler["dense"](first).tanh()))


class JinaReranker(JinaBertModel):
    ranks = True


def jina(**more):
    return t.BertConfig(**encoder(position_embedding_type="alibi", feed_forward_type="geglu", num_attention_heads=6, num_key_value_heads=6, **more))


class Parts(torch.nn.Module):
    """For those that transformers does not have: a model whose modules have the names of its files."""

    def part(self, **named):
        return torch.nn.ModuleDict({k: v if isinstance(v, torch.nn.Module) else self.part(**v) for k, v in named.items()})

    def base_model(self, ids, **kinds):
        return t.modeling_outputs.BaseModelOutput(last_hidden_state=self.states(ids[0])[None])

    @staticmethod
    def attention(q, k, v, base=10000.0):
        """Of [heads, tokens, size], with positions that rotate each value with its neighbour."""
        n, size = q.shape[1:]
        angles = torch.arange(n)[:, None] * base ** (-torch.arange(0, size, 2).double() / size)
        turn = torch.polar(torch.ones_like(angles), angles)
        turned = lambda x: torch.view_as_real(torch.view_as_complex(x.double().unflatten(-1, (-1, 2))) * turn).flatten(-2).to(x.dtype)
        seen = (turned(q) @ turned(k).transpose(1, 2) / size**0.5).softmax(-1) @ v
        return seen.transpose(0, 1).reshape(n, -1)


class NeoBertConfig(t.PretrainedConfig):
    model_type = "neobert"


class NeoBERTForSequenceClassification(Parts):
    """NeoBERT, after the code that comes with it."""

    def __init__(self, c):
        super().__init__()
        nn, size, self.config = torch.nn, c.hidden_size, c
        linear, norm = lambda a, b: nn.Linear(a, b, bias=False), lambda: nn.RMSNorm(size, c.norm_eps)
        inner = (2 * c.intermediate_size // 3 + 7) // 8 * 8
        layer = lambda: self.part(attention_norm=norm(), qkv=linear(size, 3 * size), wo=linear(size, size), ffn_norm=norm(),
                                  ffn=dict(w12=linear(size, 2 * inner), w3=linear(inner, size)))
        self.model = self.part(encoder=nn.Embedding(c.vocab_size, size), layer_norm=norm(),
                               transformer_encoder=nn.ModuleList(layer() for _ in range(c.num_hidden_layers)))
        self.dense, self.classifier = nn.Linear(size, size), nn.Linear(size, c.num_labels)

    def states(self, ids):
        x = self.model["encoder"](ids)
        for layer in self.model["transformer_encoder"]:
            qkv = layer["qkv"](layer["attention_norm"](x)).unflatten(-1, (self.config.num_attention_heads, -1)).transpose(0, 1)
            x = x + layer["wo"](self.attention(*qkv.chunk(3, -1)))
            gate, up = layer["ffn"]["w12"](layer["ffn_norm"](x)).chunk(2, -1)
            x = x + layer["ffn"]["w3"](torch.nn.functional.silu(gate) * up)
        return self.model["layer_norm"](x)

    def forward(self, ids):
        return t.modeling_outputs.SequenceClassifierOutput(logits=self.classifier(self.dense(self.states(ids[0])[:1]).tanh()))


class NomicMoeConfig(t.PretrainedConfig):
    model_type = "nomic_bert"


class NomicBertModel(Parts):
    """Nomic Embed v2, after the code that comes with it: experts without a gate in the second layer of every two, and one bias
    for all of them."""

    def __init__(self, c):
        super().__init__()
        nn, size, self.config = torch.nn, c.n_embd, c
        norm = lambda: nn.LayerNorm(size, eps=c.layer_norm_epsilon)

        def layer(i):
            mlp = dict(fc1=nn.Linear(size, c.n_inner), fc2=nn.Linear(c.n_inner, size))
            if i % c.moe_every_n_layers == 1:
                stacked = lambda: nn.Parameter(torch.zeros(c.num_experts * c.n_inner, size))
                experts = nn.ModuleDict(dict(mlp=nn.ParameterDict(dict(w1=stacked(), w2=stacked()))))
                experts.bias = nn.Parameter(torch.zeros(size))
                mlp = dict(router=dict(layer=nn.Linear(size, c.num_experts, bias=False)), experts=experts)
            return self.part(attn=dict(Wqkv=nn.Linear(size, 3 * size), out_proj=nn.Linear(size, size)), mlp=mlp, norm1=norm(), norm2=norm())

        self.embeddings = self.part(word_embeddings=nn.Embedding(c.vocab_size, size), token_type_embeddings=nn.Embedding(1, size))
        self.emb_ln = norm()
        self.encoder = self.part(layers=nn.ModuleList(layer(i) for i in range(c.n_layer)))

    def experts(self, mlp, x):
        c, gelu = self.config, torch.nn.functional.gelu
        weight, chosen = mlp["router"]["layer"](x).softmax(-1).topk(c.moe_top_k)
        ups, downs = (mlp["experts"]["mlp"][k].reshape(c.num_experts, c.n_inner, -1) for k in ("w1", "w2"))
        out = [sum(w * (gelu(ups[e] @ row) @ downs[e]) for w, e in zip(*pair)) for row, *pair in zip(x, weight, chosen)]
        return torch.stack(out) + mlp["experts"].bias

    def states(self, ids):
        x = self.emb_ln(self.embeddings["word_embeddings"](ids) + self.embeddings["token_type_embeddings"].weight[0])
        for layer in self.encoder["layers"]:
            own, mlp = layer["attn"], layer["mlp"]
            q, k, v = (y.unflatten(-1, (self.config.n_head, -1)).transpose(0, 1) for y in own["Wqkv"](x).chunk(3, -1))
            # Here the first half of each head rotates with the second.
            q, k = (y.unflatten(-1, (2, -1)).transpose(-1, -2).flatten(-2) for y in (q, k))
            x = layer["norm1"](x + own["out_proj"](self.attention(q, k, v)))
            y = self.experts(mlp, x) if "experts" in mlp else mlp["fc2"](torch.nn.functional.gelu(mlp["fc1"](x)))
            x = layer["norm2"](x + y)
        return x


CLASSES = dict(num_labels=3, id2label={0: "bad", 1: "so so", 2: "good"}, label2id={"bad": 0, "so so": 1, "good": 2})


def t5(**more):
    return t.T5Config(vocab_size=VOCABULARY, d_model=48, d_ff=64, d_kv=16, num_layers=2, num_decoder_layers=3, num_heads=4,
                      eos_token_id=300, pad_token_id=302, decoder_start_token_id=302, **more)


ENCODERS = {
    "bert": (t.BertForSequenceClassification, lambda: t.BertConfig(**encoder())),
    "xlm-roberta": (t.XLMRobertaForSequenceClassification, lambda: t.XLMRobertaConfig(**encoder(type_vocab_size=1))),
    "nomic-bert": (t.NomicBertModel, lambda: t.NomicBertConfig(**encoder())),
    # A window shorter than the text.
    "modern-bert": (t.ModernBertForSequenceClassification, lambda: t.ModernBertConfig(**encoder(
        num_hidden_layers=5, local_attention=8, classifier_pooling="mean"))),
    "eurobert": (t.EuroBertModel, lambda: t.EuroBertConfig(**encoder(num_key_value_heads=2))),
    "gemma-embedding": (t.Gemma3TextModel, lambda: t.Gemma3TextConfig(**encoder(
        **{**GEMMA, "sliding_window": 8}, num_key_value_heads=1, num_hidden_layers=7, use_bidirectional_attention=True))),
    "neo-bert": (NeoBERTForSequenceClassification, lambda: NeoBertConfig(
        vocab_size=VOCABULARY, hidden_size=48, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, norm_eps=1e-5,
        pad_token_id=1, **CLASSES)),
    "nomic-bert-moe": (NomicBertModel, lambda: NomicMoeConfig(
        vocab_size=VOCABULARY, n_embd=48, n_inner=64, n_layer=4, n_head=4, n_positions=2048, layer_norm_epsilon=1e-5, rotary_emb_base=10000,
        activation_function="gelu", type_vocab_size=1, num_experts=6, moe_top_k=2, moe_every_n_layers=2, moe_normalize_expert_weights=False,
        num_shared_experts=0, prenorm=False, qkv_proj_bias=True, mlp_fc1_bias=True, mlp_fc2_bias=True, pad_token_id=1)),
    # A text can be of several classes.
    "bert-classes": (t.BertForSequenceClassification, lambda: t.BertConfig(**encoder(**CLASSES, problem_type="multi_label_classification"))),
    "jina-bert-v2": (JinaBertModel, jina),
    "jina-reranker": (JinaReranker, jina),
    "jina-bert-v3": (t.JinaEmbeddingsV3Model, lambda: t.JinaEmbeddingsV3Config(**encoder(type_vocab_size=1))),
    "t5encoder": (t.T5EncoderModel, t5),
    # They also write. In the first ones the output matrix is the table of embeddings.
    "t5": (t.T5ForConditionalGeneration, t5),
    "flan-t5": (t.T5ForConditionalGeneration, lambda: t5(feed_forward_proj="gated-gelu", tie_word_embeddings=False)),
    # It writes, and here it gives a score.
    "qwen3-score": (t.Qwen3ForSequenceClassification, lambda: t.Qwen3Config(**encoder(num_key_value_heads=2, head_dim=16))),
}
# Those whose text is a part of a model that also reads images, with the parts that a text does not use.
OUTER = {"lfm2": "lfm2_vl", "lfm3": "lfm3_vl", "qwen35": "qwen3_5", "qwen35-heads": "qwen3_5", "qwen35moe": "qwen3_5_moe", "qwen4": "qwen4", "qwen4moe": "qwen4_moe", "gemma3": "gemma3", "mistral3": "mistral3", "mistral4": "mistral3", "gemma4": "gemma4", "gemma4-moe": "gemma4"}
# Those whose published files have each expert apart.
EACH = ["qwen2moe", "qwen3moe", "jamba", "deepseek2", "deepseek3", "glm4moe", "dots1", "olmoe", "ernie4_5-moe", "cohere2moe",
        "cohere2moe-sigmoid", "lfm2moe", "hunyuan-moe", "minimax-m2", "hy_v3", "mellum", "exaone-moe", "flint"]
# Those whose files also have a layer that guesses a token more, which transformers leaves out: here, the first one again.
GUESSES = ["mellum", "exaone-moe"]
# What the published files of one of them call otherwise.
RENAMED = {"exaone-moe": ("mlp.gate.e_score_", "mlp.e_score_"), "flint": ("self_attn.sinks", "self_attn.softmax_offset")}
# What their `config.json` also says, for llama.cpp's converter.
SAID = {
    "exaone-moe": dict(num_nextn_predict_layers=1, mtp_layer_types=["full_attention"], scoring_func="sigmoid"),
    "flint": dict(router_score_function="sigmoid", softmax_type="learnable", no_rope_layer_indices=[0, 1, 4]),
}
# What the published files call otherwise.
PUBLISHED = {
    "mlp.gate.moe_statics.": "mlp.moe_statics.",
    "block_sparse_moe.router.weight": "block_sparse_moe.router.layer.weight",
    "block_sparse_moe.experts.gate_up_proj": "block_sparse_moe.input_linear.weight",
    "block_sparse_moe.experts.down_proj": "block_sparse_moe.output_linear.weight",
}
# The first two that there were have a longer text, other weights and one more token.
FIRST = ["qwen35", "hunyuan"]

QWEN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+"
    r"|\s+(?!\S)|\s+"
)
SPLITS = {
    "hunyuan": [
        r"\p{N}{1,3}",
        "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+",
        "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+"
        "| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
    ],
    "exaone-moe": [
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]?"
        r"|\s*[\r\n]|\s+(?!\S)|\s+",
    ],
    "flint": [
        r"\p{N}{1,3}",
        "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+",
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    ],
}


def byte_chars():
    plain = [*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    rest = [b for b in range(256) if b not in plain]
    chars = {b: chr(b) for b in plain} | {b: chr(256 + i) for i, b in enumerate(rest)}
    return [chars[b] for b in range(256)]


def exact(model, ids):
    """The logits in f64, also where the model converts to f32 inside."""
    return widely(lambda: model(torch.tensor([ids])).logits[0])


def widely(run):
    real_float, real_to = torch.Tensor.float, torch.Tensor.to
    wide = lambda a: torch.float64 if a is torch.float32 else a
    torch.Tensor.float = torch.Tensor.double
    torch.Tensor.to = lambda t, *a, **k: real_to(t, *map(wide, a), **{n: wide(x) for n, x in k.items()})
    try:
        return run()
    finally:
        torch.Tensor.float, torch.Tensor.to = real_float, real_to


def fill(name, key, p):
    """Random weights, with norms away from 0 and from 1 in the way that each one stores them."""
    first = name in FIRST
    if key.endswith("A_log"):
        first_, last = (0.05, 6.0) if first else (0.5, 4.0)
        p.copy_(torch.log(torch.linspace(first_, last, p.numel())).reshape_as(p))
    elif key.endswith("dt_bias"):
        p.copy_(torch.linspace(-3.0, 0.5, p.numel()))
    elif key.endswith("dt_proj.bias"):
        p.copy_(torch.linspace(-2.0, 0.2, p.numel()))
    elif key.endswith(".D"):
        p.copy_(1.0 + 0.2 * torch.randn_like(p))
    elif "norm" in key or "LayerNorm" in key:
        zero = name.startswith(("gemma", "nemotron")) and not name.startswith("gemma4") or name.startswith(("qwen35", "qwen3next", "qwen4")) and "linear_attn.norm" not in key
        p.copy_((0.0 if zero else 1.0) + (0.3 if first else 0.2) * torch.randn_like(p))
    elif "gate" in key and name == "mixtral" or key.endswith(("mlp.gate.weight", "router.weight", "router.layer.weight", "feed_forward.gate.weight", "mlp.gate.wg.weight")):
        # Well-separated router weights so top-k never ties between f32 and f64.
        p.normal_(0.0, 0.8)
    elif key.endswith(("router.scale", "per_expert_scale")):
        p.copy_((48**0.5 if key.endswith("router.scale") else 1.0) * (1.0 + 0.2 * torch.randn_like(p)))
    elif key.endswith("router.proj.weight"):
        p.normal_(0.0, 0.8)
    elif key.endswith("sinks"):
        p.normal_(0.0, 1.0)
    elif name == "gpt-oss" and ".experts." in key:
        # So that some values pass the limits of the gate.
        p.normal_(0.0, 0.6)
    elif key.endswith(("e_score_correction_bias", "expert_bias")):
        p.normal_(0.0, 0.3)
    else:
        convolution = 0.5 if first else 0.4
        p.normal_(0.0, convolution if "conv1d" in key or "conv.conv" in key else 0.15 if "embed" not in key else 1.0)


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


def write_tokenizer(name, target):
    steps = [
        dict(type="Split", pattern=dict(Regex=regex), behavior="Isolated", invert=False)
        for regex in SPLITS.get(name, [QWEN])
    ]
    steps.append(dict(type="ByteLevel", add_prefix_space=False, trim_offsets=name in SPLITS, use_regex=False))
    tokenizer = dict(
        added_tokens=[dict(id=300, content="<|end|>", special=True)],
        pre_tokenizer=dict(type="Sequence", pretokenizers=steps),
        post_processor=None,
        model=dict(type="BPE", vocab={c: i for i, c in enumerate(byte_chars())}, merges=[]),
    )
    (target / "tokenizer.json").write_text(json.dumps(tokenizer, ensure_ascii=False), encoding="utf-8")
    about = dict(eos_token="<|end|>")
    if name in FIRST:
        # A token that only this file has, as in Index-Translate.
        about["added_tokens_decoder"] = {"303": dict(content="<think>", special=False)}
    (target / "tokenizer_config.json").write_text(json.dumps(about))


def write(name, out):
    cls, config = MODELS[name][0], MODELS[name][1]()
    # The other ways to calculate attention have no limit on its scores.
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    ids = [(7 * i * i + 3 * i + 5) % 256 for i in range(40 if name in FIRST else 32)]
    if name.startswith("qwen4"):
        # The table of groups of tokens has nothing of those before the end of a text.
        ids[11] = 300
    torch.manual_seed(3 if name in FIRST else 7)
    model = cls(config).to(torch.float32).eval()
    with torch.no_grad():
        for key, p in model.named_parameters():
            fill(name, key, p)
        for key, p in model.named_buffers():
            if key.endswith("e_score_correction_bias"):
                p.normal_(0.0, 0.3)
            elif key.endswith("layer_scalar"):
                p.uniform_(0.5, 1.5)
        tensors = {
            k: v.clone().contiguous()
            for k, v in model.state_dict().items()
            if k != "lm_head.weight" or not config.tie_word_embeddings
        }
        logits = exact(model.double(), ids)

    target = out / f"small-{name}"
    target.mkdir(parents=True, exist_ok=True)
    written = config.to_dict() | SAID.get(name, {})
    # The published ones of this are of transformers 5.
    for old, new in PUBLISHED.items() if name != "granitemoe_swa" else []:
        tensors = {k.replace(old, new): v for k, v in tensors.items()}
    if name in EACH:
        tensors = by_expert(tensors)
    if name in RENAMED:
        tensors = {k.replace(*RENAMED[name]): v for k, v in tensors.items()}
    if name in GUESSES:
        first = "model.layers.0."
        tensors |= {k.replace(first, "mtp.layers.0."): v.clone() for k, v in tensors.items() if k.startswith(first)}
        tensors |= {f"mtp.{k}.weight": torch.ones(48) for k in ["norm", "pre_fc_norm_embedding", "pre_fc_norm_hidden"]}
        tensors["mtp.fc.weight"] = torch.eye(48, 96)
    if name in ("lfm2moe", "minimax-m2"):
        for ours, theirs in [("gate_proj", "w1"), ("up_proj", "w3"), ("down_proj", "w2")]:
            tensors = {re.sub(rf"(experts\.\d+)\.{ours}", rf"\1.{theirs}", k): v for k, v in tensors.items()}
    if name == "minimax-m2":
        tensors = {k.replace(".mlp.", ".block_sparse_moe."): v for k, v in tensors.items()}
    if name == "hy_v3":
        for ours, theirs in [("gate.weight", "router.gate.weight"), ("e_score_correction_bias", "expert_bias"), ("shared_experts.", "shared_mlp.")]:
            tensors = {k.replace(f".mlp.{ours}", f".mlp.{theirs}"): v for k, v in tensors.items()}
        last = f"model.layers.{config.num_hidden_layers}."
        tensors |= {k.replace("model.layers.1.", last): v.clone() for k, v in tensors.items() if k.startswith("model.layers.1.")}
        tensors |= {f"{last}{norm}.weight": torch.ones(48) for norm in ["enorm", "hnorm", "final_layernorm"]}
        tensors[f"{last}eh_proj.weight"] = torch.zeros(48, 96)
    if name == "granitehybrid-experts":
        # Those published are older than transformers 5, which writes the other one.
        for new, old in [("experts.gate_up_proj", "input_linear.weight"), ("experts.down_proj", "output_linear.weight"),
                         ("router.weight", "router.layer.weight")]:
            tensors = {k.replace(f"block_sparse_moe.{new}", f"block_sparse_moe.{old}"): v for k, v in tensors.items()}
        written["layer_types"] = HYBRID["layer_types"]
    if name.startswith("qwen4"):
        # As those published.
        written["layer_types"] = QWEN4["layer_types"]
        for key in [k for k in tensors if k.endswith("ngram_embedding.weight")]:
            for i, part in enumerate(tensors.pop(key).chunk(config.split_ngram_parts)):
                tensors[key.replace("weight", f"shard_{i}.weight")] = part.clone()
    if name in OUTER:
        tensors = {k.replace("model.", "model.language_model.", 1): v for k, v in tensors.items()}
        if name == "mistral4":
            # As those published.
            tensors = {re.sub("^model.language_model.", "language_model.model.", k).replace("lm_head.", "language_model.lm_head."): v for k, v in tensors.items()}
        tensors["model.visual.patch_embed.proj.weight"] = torch.zeros(2, 2)
        tensors["mtp.norm.weight"] = torch.zeros(2)
        tied = config.tie_word_embeddings
        if name.startswith("gemma4"):
            tensors["model.embed_vision.embedding_projection.weight"] = torch.zeros(2, 2)
            tensors["model.audio_tower.output_proj.bias"] = torch.zeros(2)
            # As the published files, which are older than transformers 5.27.
            del written["per_layer_config"]
            written |= {key: GEMMA4.get(key, SEES_ALL.get(key)) for key in ["global_head_dim", "num_global_key_value_heads"]}
        written = dict(model_type=OUTER[name], text_config=written, tie_word_embeddings=tied, vision_config={})
    if name.startswith("hunyuan"):
        written |= dict(rope_scaling=dict(type="dynamic", alpha=1000.0, factor=1.0), rope_theta=10000.0)
        del written["rope_parameters"]
    if name == "minimax-m2":
        # As those published, which only say how many values rotate.
        written["rope_theta"] = written.pop("rope_parameters")["rope_theta"]
    save_file(tensors, target / "model.safetensors", metadata={"format": "pt"})
    (target / "config.json").write_text(json.dumps(written, indent=1) + "\n")
    write_tokenizer(name, target)
    rows = [[round(x, 5) for x in row] for row in logits.tolist()]
    (target / "logits.json").write_text(json.dumps(dict(ids=ids, logits=rows)))
    print(name, tuple(logits.shape), float(logits.std()), sum(f.stat().st_size for f in target.iterdir()))


QWEN3_MOE = (t.Qwen3MoeForCausalLM, t.Qwen3MoeConfig)
# The class of transformers that, without its mask, is each one that writes by diffusion, what its `config.json` says of its own, and whether a
# position gives the token after it.
DIFFUSION = {
    "dream": (t.Qwen2ForCausalLM, t.Qwen2Config, usual(), dict(model_type="Dream", mask_token_id=299), True),
    "llada": (t.LlamaForCausalLM, t.LlamaConfig, usual(rms_norm_eps=1e-5), dict(
        model_type="llada", d_model=48, n_layers=2, n_heads=4, n_kv_heads=2, mlp_hidden_size=64, max_sequence_length=512,
        activation_type="silu", block_type="llama", block_group_size=1, layer_norm_type="rms", rope=True, rope_theta=10000.0,
        rms_norm_eps=1e-5, alibi=False, weight_tying=False, vocab_size=VOCABULARY, mask_token_id=299, eos_token_id=300), False),
    "llada-moe": (*QWEN3_MOE, QWEN_MOE | dict(head_dim=12, norm_topk_prob=False), dict(
        model_type="llada", mask_token_id=299, num_experts=6, expert_intermediate_size=32, moe_layer_freq=[1, 1], norm_topk_prob=None), False),
    "rnd1": (*QWEN3_MOE, QWEN_MOE | dict(head_dim=16, norm_topk_prob=True), dict(
        model_type="rnd1", mask_token_id=299, is_causal=False, rope_scaling=False, sliding_window=False), True),
}
LLADA = {
    "model.embed_tokens": "wte", "model.norm": "ln_f", "lm_head": "ff_out", "model.layers": "blocks", "self_attn.": "",
    "o_proj": "attn_out", "post_attention_layernorm": "ff_norm", "input_layernorm": "attn_norm", "mlp.gate_proj": "ff_proj",
    "mlp.up_proj": "up_proj", "mlp.down_proj": "ff_out",
}


def diffuse(logits, prompt, shift, length, steps, block=None, order="confidence", eps=None, guidance=0.0):
    """What LLaDA's `generate.py` writes without sampling, and Dream's `_sample` if there is `eps`: neither takes the other's."""
    mask, block = 299, block or length
    x = torch.tensor(prompt + [mask] * length)
    blocks = length // block
    assert length % block == 0 and steps % blocks == 0
    steps //= blocks
    times = torch.linspace(1, eps or 1, steps + 1)
    for b in range(blocks):
        end = len(prompt) + (b + 1) * block
        for i in range(steps):
            blank = (x == mask) & (torch.arange(len(x)) < end)
            seen = logits(x.tolist())
            if guidance:
                blind = logits([mask] * len(prompt) + x.tolist()[len(prompt):])
                seen = blind + (guidance + 1) * (seen - blind)
            if shift:
                seen = torch.cat([seen[:1], seen[:-1]])
            seen[:, mask] = -torch.inf
            p = seen.softmax(-1)
            best = p.sort(-1, descending=True)
            sure = dict(confidence=best.values[:, 0], margin=best.values[:, 0] - best.values[:, 1],
                        entropy=(p * torch.log(p + 1e-10)).sum(-1))[order].masked_fill(~blank, -torch.inf)
            left = int(blank.sum())
            count = block // steps + (i < block % steps)
            if eps:
                count = int(left * (1 - times[i + 1] / times[i])) if i < steps - 1 else left
            picked = sure.topk(count).indices
            x[picked] = best.indices[picked, 0]
    return x.tolist()[len(prompt):]


def write_diffusion(name, out):
    cls, kind, settings, own, shift = DIFFUSION[name]
    config = kind(**settings)
    config._attn_implementation = config._experts_implementation = "eager"
    torch.manual_seed(7)
    model = cls(config).to(torch.float32).eval()
    with torch.no_grad():
        for key, p in model.named_parameters():
            fill(name, key, p)
        tensors = {k: v.clone().contiguous() for k, v in model.state_dict().items()}
        model = model.double()
        all_see = lambda n: torch.zeros(1, 1, n, n, dtype=torch.float64)
        logits = lambda ids: widely(lambda: model(torch.tensor([ids]), attention_mask=all_see(len(ids))).logits[0])
        ids = [(7 * i * i + 3 * i + 5) % 256 for i in range(20)]
        cases = [dict(length=12, steps=12), dict(length=12, steps=5, order="entropy"), dict(length=16, steps=6, block=8),
                 dict(length=14, steps=6, order="margin", eps=1e-3), dict(length=10, steps=4, eps=0.01, guidance=1.5)]
        texts = [case | dict(tokens=diffuse(logits, ids, shift, **case)) for case in cases]
        canvas = ids + [299] * 12
        rows = [[round(x, 5) for x in row] for row in logits(canvas).tolist()]
    if "moe" in name or name == "rnd1":
        tensors = by_expert(tensors)
    written = config.to_dict()
    if name == "llada":
        written = {}
        for theirs, ours in LLADA.items():
            tensors = {k.replace(theirs, ours): v for k, v in tensors.items()}
        tensors = {f"model.transformer.{k}": v for k, v in tensors.items()}
    target = out / f"small-{name}"
    target.mkdir(parents=True, exist_ok=True)
    save_file(tensors, target / "model.safetensors", metadata={"format": "pt"})
    (target / "config.json").write_text(json.dumps(written | own, indent=1) + "\n")
    write_tokenizer(name, target)
    (target / "logits.json").write_text(json.dumps(dict(ids=canvas, prompt=ids, logits=rows, texts=texts)))
    print(name, [len(set(text["tokens"])) for text in texts], sum(f.stat().st_size for f in target.iterdir()))


def write_encoder(name, out):
    cls, config = ENCODERS[name][0], ENCODERS[name][1]()
    config._attn_implementation = "eager"
    ids, second = [(7 * i * i + 3 * i + 5) % 256 for i in range(32)], 13
    torch.manual_seed(7)
    model = cls(config).to(torch.float32).eval()
    if name == "flan-t5":
        # transformers makes them one, and reads the two that the files have.
        model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.clone())
    with torch.no_grad():
        for key, p in model.named_parameters():
            fill(name, key, p)
        # Those that are the same one go once.
        named = {id(v): k for k, v in reversed(model.state_dict(keep_vars=True).items())}
        tensors = {k: v.clone().contiguous() for k, v in model.state_dict().items() if k in named.values()}
        model = model.double()
        kinds = {}
        if getattr(config, "type_vocab_size", 1) > 1:
            kinds = dict(token_type_ids=torch.tensor([[int(i >= second) for i in range(len(ids))]]))
        reader = model.encoder if name in ("t5", "flan-t5") else model.base_model
        states = widely(lambda: reader(torch.tensor([ids]), **kinds).last_hidden_state[0])
        case = dict(ids=ids, second=second, states=[[round(x, 5) for x in row] for row in states.tolist()])
        if "jina" in name or "t5" in name:
            # More than what goes through attention at once, with distances or angles.
            text = torch.tensor([[(7 * i * i + 3 * i + 5) % 256 for i in range(600)]])
            more = dict(token_type_ids=torch.zeros_like(text)) if kinds else {}
            case["long"] = [round(x, 5) for x in widely(lambda: reader(text, **more).last_hidden_state[0]).mean(0).tolist()]
        if reader is not model.base_model and hasattr(model, "lm_head"):
            case["answer"] = [(5 * i * i + i + 9) % 256 for i in range(20)]
            start = [config.decoder_start_token_id, *case["answer"]]
            logits = widely(lambda: model(input_ids=torch.tensor([ids]), decoder_input_ids=torch.tensor([start])).logits[0])
            case["logits"] = [[round(x, 5) for x in row] for row in logits.tolist()]
        if "Classification" in cls.__name__ or hasattr(model, "classifier"):
            logits = widely(lambda: model(torch.tensor([ids]), **kinds).logits[0])
            if len(logits) == 1:
                case["score"] = round(logits.item(), 5)
            else:
                probabilities = logits.sigmoid() if config.problem_type else logits.softmax(-1)
                case["classes"] = [round(x, 5) for x in probabilities.tolist()]
    target = out / f"small-{name}"
    target.mkdir(parents=True, exist_ok=True)
    save_file(tensors, target / "model.safetensors", metadata={"format": "pt"})
    # That of Jina does not say that it classifies.
    config.architectures = [cls.__name__.replace("Reranker", "BertModel")]
    config.save_pretrained(target)
    if name == "neo-bert":
        # transformers takes it for an option to write, and leaves it out.
        written = json.loads((target / "config.json").read_text())
        (target / "config.json").write_text(json.dumps(written | dict(max_length=512), indent=2) + "\n")
    if name == "flan-t5":
        # As the files that there are.
        written = json.loads((target / "config.json").read_text())
        del written["scale_decoder_outputs"]
        (target / "config.json").write_text(json.dumps(written | dict(tie_word_embeddings=False), indent=2) + "\n")
    write_tokenizer(name, target)
    (target / "states.json").write_text(json.dumps(case))
    print(name, tuple(states.shape), float(states.std()), case.get("score"), sum(f.stat().st_size for f in target.iterdir()))


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--out", type=pathlib.Path, default=pathlib.Path(__file__).parent.parent / "tests/data")
    args.add_argument("names", nargs="*", metavar="NAME")
    args = args.parse_args()
    for name in args.names or [*MODELS, *ENCODERS, *DIFFUSION]:
        (write if name in MODELS else write_diffusion if name in DIFFUSION else write_encoder)(name, args.out)
