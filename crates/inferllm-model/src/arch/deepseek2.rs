//! DeepSeek V2, V3 and R1: multi-head latent attention, and experts after some usual layers. V3 and R1 choose them with a
//! sigmoid and a bias.

use super::{Arch, BIAS, COMMON, EXPERTS, Keys, experts, routed, router};
use crate::latent::LatentShape;
use crate::model::Config;
use crate::source::config::{self, Pairs, Settings, fill};
use forja::io::gguf::Value;
use forja::{Error, Result};
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "deepseek2",
    hugging_face: &["deepseek_v2", "deepseek_v3"],
    build: latent,
    interleaved: true,
    same_rows: true,
    defaults: |config| {
        fill(config, json!({"kv_lora_rank": 512, "q_lora_rank": 1536, "qk_nope_head_dim": 128, "qk_rope_head_dim": 64,
            "v_head_dim": 128, "routed_scaling_factor": 1.0, "rms_norm_eps": 1e-6}));
        fill(config, match config["model_type"] == "deepseek_v2" {
            true => json!({"n_routed_experts": 64, "n_shared_experts": 2, "max_position_embeddings": 2048,
                "moe_intermediate_size": 1407}),
            false => json!({"n_routed_experts": 256, "n_shared_experts": 1, "max_position_embeddings": 4096,
                "moe_intermediate_size": 2048, "first_k_dense_replace": 3, "num_experts_per_tok": 8, "n_group": 8,
                "topk_group": 4, "norm_topk_prob": true}),
        });
        routed(config);
    },
    translate: |arch, config| {
        let mut out = config::usual(arch, config)?;
        // As the converter: a tenth of `mscale_all_dim`.
        let rope = [&config["rope_parameters"], &config["rope_scaling"]].into_iter().find(|r| r.is_object());
        if let Some(rope) = rope.filter(|r| config::rope_kind(r) == Some("yarn")) {
            let (scale, all) = (rope["mscale"].as_f64(), rope["mscale_all_dim"].as_f64());
            let Some(all) = all.filter(|&a| a != 0.0 && scale == Some(a) && rope["attention_factor"].is_null()) else {
                return config::refuse("YaRN with an mscale that is not mscale_all_dim");
            };
            out.insert(format!("{}.rope.scaling.yarn_log_multiplier", arch.name), Value::F32(0.1 * all as f32));
        }
        Ok(out)
    },
    extra: |s| {
        let c = s.config;
        let v2 = c["model_type"] == "deepseek_v2";
        if v2 && (c["norm_topk_prob"] == true || c["topk_method"].as_str().is_some_and(|m| m != "greedy")) {
            return config::refuse("norm_topk_prob = true, or a topk_method other than greedy,");
        }
        sizes(s, !v2)
    },
    layer: &[
        EXPERTS,
        &[
            ("self_attn.q_a_proj", "attn_q_a"),
            ("self_attn.q_a_layernorm", "attn_q_a_norm"),
            ("self_attn.q_b_proj", "attn_q_b"),
            ("self_attn.kv_a_proj_with_mqa", "attn_kv_a_mqa"),
            ("self_attn.kv_a_layernorm", "attn_kv_a_norm"),
            ("self_attn.kv_b_proj", "attn_kv_b"),
            ("post_attention_layernorm", "ffn_norm"),
        ],
        COMMON,
    ],
    alone: BIAS,
    ..Arch::USUAL
};

/// [`Config::usual`] with latent attention and experts.
pub(super) fn latent(k: &Keys) -> Result<Config> {
    let mut c = Config::usual(k)?;
    let no = |what: &str| Err(Error::Format(format!("{} {what} is not supported", k.arch.name)));
    let Some(rank) = k.num("attention.kv_lora_rank") else { return no("without attention.kv_lora_rank") };
    // The first files have the sizes of a head where the later ones have those of the cache.
    let of = |key: &str| k.int(&format!("{key}_mla")).or_else(|_| k.int(key));
    (c.head_dim, c.kv_heads) = (of("attention.key_length")?, 1);
    if c.rope.dims >= c.head_dim {
        return no(&format!("with {} of the {} values of a head that rotate", c.rope.dims, c.head_dim));
    }
    if let Some((_, length)) = &mut c.query_growth {
        *length = k.num("attention.temperature_length").map_or(*length, |n| n as usize);
        if *length == 0 {
            return no("with queries that grow every 0 positions");
        }
    }
    // The files say a tenth of it.
    let growth = k.num("rope.scaling.yarn_log_multiplier").unwrap_or(0.0) as f32 * 10.0;
    if c.rope.yarn.is_some() && growth == 0.0 {
        return no("with YaRN and without yarn_log_multiplier");
    }
    // Only the scores grow: `mscale` and `mscale_all_dim` are the same in these models, and in cos and sin one goes with
    // the other.
    c.yarn_weight = 1.0;
    if let Some(yarn) = &mut c.rope.yarn {
        yarn.magnitude = 1.0;
    }
    router(&mut c, k, false, false)?;
    c.latent = Some(LatentShape { rank: rank as usize, value: of("attention.value_length")?, growth });
    Ok(c)
}

/// The sizes of the latents and the settings of the experts.
pub(super) fn sizes(s: &Settings, sigmoid: bool) -> Result<Pairs> {
    let c = s.config;
    // transformers fixes that of the latents.
    if c["rms_norm_eps"] != 1e-6 || c["rope_interleave"] == false {
        return config::refuse("rms_norm_eps other than 1e-6, or rope_interleave = false,");
    }
    let (rank, turned, value) = (s.need("kv_lora_rank")?, s.need("qk_rope_head_dim")?, s.need("v_head_dim")?);
    let mut out = experts(s, sigmoid)?;
    let sizes = [
        ("attention.head_count_kv", 1),
        ("attention.kv_lora_rank", rank),
        ("attention.key_length", rank + turned),
        ("attention.value_length", rank),
        ("attention.key_length_mla", s.need("qk_nope_head_dim")? + turned),
        ("attention.value_length_mla", value),
        ("rope.dimension_count", turned),
    ];
    out.extend(sizes.map(|(key, v)| (key, Value::U32(v))));
    out.extend(config::int(c, "q_lora_rank").map(|rank| ("attention.q_lora_rank", Value::U32(rank))));
    Ok(out)
}
