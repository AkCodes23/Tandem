//! Architecture identification and the `ModelConfig` parsed from GGUF metadata.

use crate::error::{Result, TandemError};
use crate::gguf::{GgufFile, GgufValue};
use crate::kv_cache::KvConfig;
use crate::model::{DEFAULT_CONTEXT_CAP, KvDType};
use crate::ops::RopeLayout;

const CONTEXT: &str = "ModelConfig::from_gguf";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelArch {
    Llama,
    Qwen2,
    Qwen3,
}

impl ModelArch {
    pub fn from_gguf_arch(raw: &str) -> Result<Self> {
        match raw {
            "llama" => Ok(Self::Llama),
            "qwen2" => Ok(Self::Qwen2),
            "qwen3" => Ok(Self::Qwen3),
            other => Err(TandemError::invalid_input(
                "ModelArch::from_gguf_arch",
                format!("unsupported model architecture '{other}' (supported: llama, qwen2, qwen3)"),
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Llama => "llama",
            Self::Qwen2 => "qwen2",
            Self::Qwen3 => "qwen3",
        }
    }

    pub const fn rope_layout(self) -> RopeLayout {
        match self {
            Self::Llama => RopeLayout::Interleaved,
            Self::Qwen2 | Self::Qwen3 => RopeLayout::NeoX,
        }
    }
}

/// Tensor name fragments that carry a per-frequency RoPE correction.
const ROPE_SCALING_TENSORS: [&str; 3] = ["rope_freqs", "rope_factors_long", "rope_factors_short"];

/// Metadata keys that scale the RoPE frequencies. `attn_factor` only scales attention, but it
/// comes with YaRN and changes the result just as much.
const ROPE_FACTOR_KEYS: [&str; 3] =
    ["rope.scaling.factor", "rope.scale_linear", "rope.scaling.attn_factor"];

fn unsupported_rope(detail: String) -> TandemError {
    TandemError::invalid_input(
        CONTEXT,
        format!(
            "{detail}: this engine computes RoPE frequencies from rope.freq_base alone and does \
             not implement RoPE scaling. Load a GGUF without RoPE scaling."
        ),
    )
}

/// Rejects a model whose RoPE frequencies differ from plain theta.
///
/// Passes when no scaling is declared, when `rope.scaling.type` is `none`, and when another
/// scaling type comes with a factor of exactly 1.
fn check_rope_scaling(gguf: &GgufFile, arch: &str) -> Result<()> {
    if let Some(tensor) = gguf
        .tensors
        .iter()
        .find(|t| ROPE_SCALING_TENSORS.iter().any(|frag| t.name.contains(frag)))
    {
        return Err(unsupported_rope(format!("tensor '{}'", tensor.name)));
    }

    let mut has_unit_factor = false;
    for suffix in ROPE_FACTOR_KEYS {
        let Some(value) = gguf.get_arch_metadata(suffix) else {
            continue;
        };
        let factor = value
            .as_f32()
            .ok_or_else(|| unsupported_rope(format!("key '{arch}.{suffix}' is not a number")))?;
        if factor != 1.0 {
            return Err(unsupported_rope(format!("key '{arch}.{suffix}' = {factor}")));
        }
        has_unit_factor |= suffix != "rope.scaling.attn_factor";
    }

    match gguf.get_arch_metadata("rope.scaling.type").and_then(GgufValue::as_str) {
        None | Some("none") => Ok(()),
        Some(_) if has_unit_factor => Ok(()),
        Some(kind) => Err(unsupported_rope(format!(
            "key '{arch}.rope.scaling.type' = '{kind}' without a scaling factor of 1"
        ))),
    }
}

const HEAD_DIM_KEYS: [&str; 2] = ["attention.value_length", "rope.dimension_count"];
const UNIT_SCALE_KEYS: [&str; 3] = ["embedding_scale", "residual_scale", "logit_scale"];
const ATTENTION_SCALE_KEY: &str = "attention.scale";

fn check_unused_keys(gguf: &GgufFile, arch: &str, head_dim: usize) -> Result<()> {
    let refuse = |suffix: &str, needed: &str| {
        Err(TandemError::invalid_input(
            CONTEXT,
            format!("key '{arch}.{suffix}' is not supported unless it is {needed}"),
        ))
    };
    for suffix in HEAD_DIM_KEYS {
        if gguf.get_arch_metadata(suffix).is_some_and(|v| v.as_usize() != Some(head_dim)) {
            return refuse(suffix, &format!("the head size {head_dim}"));
        }
    }
    for suffix in UNIT_SCALE_KEYS {
        if gguf.get_arch_metadata(suffix).is_some_and(|v| v.as_f32() != Some(1.0)) {
            return refuse(suffix, "1");
        }
    }
    match gguf.get_arch_metadata(ATTENTION_SCALE_KEY) {
        Some(v) if v.as_f32() != Some(0.0) => refuse(ATTENTION_SCALE_KEY, "0"),
        _ => Ok(()),
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub arch: ModelArch,
    pub model_name: String,
    pub num_layers: usize,
    pub hidden_dim: usize,
    pub ffn_dim: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub model_context_length: usize,
    pub max_context_length: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub add_bos_token: bool,
    pub tie_word_embeddings: bool,
}

/// Head count, head dim and the derived FFN/vocab sizes.
const MAX_HEADS: usize = 1024;

struct Dims {
    num_layers: usize,
    hidden_dim: usize,
    ffn_dim: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    vocab_size: usize,
}

fn read_dims(gguf: &GgufFile, arch_str: &str) -> Result<Dims> {
    let req_usize = |suffix: &str| -> Result<usize> {
        gguf.get_arch_metadata(suffix)
            .and_then(GgufValue::as_usize)
            .filter(|&v| v > 0)
            .ok_or_else(|| {
                TandemError::invalid_input(
                    CONTEXT,
                    format!("missing or zero required key '{arch_str}.{suffix}'"),
                )
            })
    };

    let num_layers = req_usize("block_count")?;
    let hidden_dim = req_usize("embedding_length")?;
    let ffn_dim = req_usize("feed_forward_length")?;
    let num_heads = req_usize("attention.head_count")?;
    let num_kv_heads = req_usize("attention.head_count_kv")?;

    if num_heads > MAX_HEADS || num_kv_heads > MAX_HEADS {
        return Err(TandemError::invalid_input(
            CONTEXT,
            format!("num_heads ({num_heads}) and num_kv_heads ({num_kv_heads}) must be at most {MAX_HEADS}"),
        ));
    }
    if num_heads % num_kv_heads != 0 {
        return Err(TandemError::invalid_input(
            CONTEXT,
            format!("num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})"),
        ));
    }

    let head_dim = gguf
        .get_arch_metadata("attention.key_length")
        .and_then(GgufValue::as_usize)
        .filter(|&v| v > 0)
        .unwrap_or_else(|| hidden_dim / num_heads);

    if head_dim < 2 || head_dim % 2 != 0 || head_dim > 256 {
        return Err(TandemError::invalid_input(
            CONTEXT,
            format!("unsupported head_dim {head_dim} (must be even and in 2..=256)"),
        ));
    }

    let vocab_size = gguf
        .get_arch_metadata("vocab_size")
        .and_then(GgufValue::as_usize)
        .filter(|&v| v > 0)
        .or_else(|| {
            gguf.get_metadata("tokenizer.ggml.tokens").and_then(GgufValue::as_array).map(<[_]>::len)
        })
        .filter(|&v| v > 0)
        .ok_or_else(|| {
            TandemError::invalid_input(
                CONTEXT,
                "missing or zero vocab_size / tokenizer.ggml.tokens",
            )
        })?;

    Ok(Dims {
        num_layers,
        hidden_dim,
        ffn_dim,
        num_heads,
        num_kv_heads,
        head_dim,
        vocab_size,
    })
}

fn read_positive_f32(gguf: &GgufFile, suffix: &str, default: f32) -> Result<f32> {
    let value = gguf.get_arch_metadata(suffix).and_then(GgufValue::as_f32).unwrap_or(default);
    if !value.is_finite() || value <= 0.0 {
        return Err(TandemError::invalid_input(
            CONTEXT,
            format!("invalid {suffix} {value}"),
        ));
    }
    Ok(value)
}

impl ModelConfig {
    pub fn from_gguf(gguf: &GgufFile, ctx_override: Option<usize>) -> Result<Self> {
        let arch_str = gguf
            .architecture()
            .ok_or_else(|| TandemError::invalid_input(CONTEXT, "missing 'general.architecture'"))?;
        let arch = ModelArch::from_gguf_arch(arch_str)?;
        check_rope_scaling(gguf, arch_str)?;

        let dims = read_dims(gguf, arch_str)?;
        check_unused_keys(gguf, arch_str, dims.head_dim)?;

        let model_context_length = gguf
            .get_arch_metadata("context_length")
            .and_then(GgufValue::as_usize)
            .filter(|&v| v > 0)
            .unwrap_or(DEFAULT_CONTEXT_CAP);

        let max_context_length = match ctx_override {
            Some(0) => {
                return Err(TandemError::invalid_input(CONTEXT, "--ctx must be greater than 0"));
            }
            Some(c) => c.min(model_context_length),
            None => model_context_length.min(DEFAULT_CONTEXT_CAP),
        };

        let rope_theta = read_positive_f32(gguf, "rope.freq_base", 10_000.0)?;
        let rms_eps = read_positive_f32(gguf, "attention.layer_norm_rms_epsilon", 1e-6)?;

        let bos_token_id =
            gguf.get_metadata("tokenizer.ggml.bos_token_id").and_then(GgufValue::as_u32);
        let eos_token_id =
            gguf.get_metadata("tokenizer.ggml.eos_token_id").and_then(GgufValue::as_u32);
        let add_bos_token = gguf
            .get_metadata("tokenizer.ggml.add_bos_token")
            .and_then(GgufValue::as_bool)
            .unwrap_or(matches!(arch, ModelArch::Llama) && bos_token_id.is_some());

        let model_name = gguf
            .get_metadata("general.name")
            .and_then(GgufValue::as_str)
            .unwrap_or(arch_str)
            .to_string();

        Ok(Self {
            arch,
            model_name,
            num_layers: dims.num_layers,
            hidden_dim: dims.hidden_dim,
            ffn_dim: dims.ffn_dim,
            num_heads: dims.num_heads,
            num_kv_heads: dims.num_kv_heads,
            head_dim: dims.head_dim,
            vocab_size: dims.vocab_size,
            model_context_length,
            max_context_length,
            rope_theta,
            rms_eps,
            bos_token_id,
            eos_token_id,
            add_bos_token,
            tie_word_embeddings: gguf.tensor("output.weight").is_none(),
        })
    }

    pub fn q_dim(&self) -> usize {
        self.num_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }

    pub fn kv_config(&self) -> KvConfig {
        self.kv_config_for(KvDType::F16)
    }

    pub fn kv_config_for(&self, kv_dtype: KvDType) -> KvConfig {
        KvConfig {
            num_layers: self.num_layers,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            dtype: kv_dtype.as_dtype(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::test_builder::GgufBuilder;

    /// Smallest metadata set `ModelConfig::from_gguf` accepts, for architecture `llama`.
    fn minimal_llama() -> GgufBuilder {
        GgufBuilder::new(3)
            .kv("general.architecture", GgufValue::String("llama".into()))
            .kv("llama.block_count", GgufValue::U32(2))
            .kv("llama.embedding_length", GgufValue::U32(64))
            .kv("llama.feed_forward_length", GgufValue::U32(128))
            .kv("llama.attention.head_count", GgufValue::U32(4))
            .kv("llama.attention.head_count_kv", GgufValue::U32(2))
            .kv("llama.vocab_size", GgufValue::U32(32))
    }

    fn parse(builder: GgufBuilder) -> Result<ModelConfig> {
        let raw = builder.build();
        let gguf = GgufFile::from_bytes(&raw).expect("test GGUF must parse");
        ModelConfig::from_gguf(&gguf, None)
    }

    #[test]
    fn accepts_a_model_without_rope_scaling() {
        let config = parse(minimal_llama()).expect("plain model must load");
        assert_eq!(config.num_layers, 2);
        assert_eq!(config.head_dim, 16);
    }

    #[test]
    fn accepts_scaling_type_none_and_a_factor_of_one() {
        parse(minimal_llama().kv("llama.rope.scaling.type", GgufValue::String("none".into())))
            .expect("scaling type none must load");
        parse(
            minimal_llama()
                .kv("llama.rope.scaling.type", GgufValue::String("linear".into()))
                .kv("llama.rope.scaling.factor", GgufValue::F32(1.0)),
        )
        .expect("a factor of 1 is the identity and must load");
    }

    #[test]
    fn rejects_rope_scaling_metadata_naming_the_key() {
        let err = parse(
            minimal_llama()
                .kv("llama.rope.scaling.type", GgufValue::String("linear".into()))
                .kv("llama.rope.scaling.factor", GgufValue::F32(8.0)),
        )
        .expect_err("a scaling factor of 8 must be rejected");
        assert!(err.to_string().contains("llama.rope.scaling.factor"), "{err}");

        let err = parse(
            minimal_llama().kv("llama.rope.scaling.type", GgufValue::String("yarn".into())),
        )
        .expect_err("yarn without a unit factor must be rejected");
        assert!(err.to_string().contains("rope.scaling.type"), "{err}");

        let err = parse(minimal_llama().kv("llama.rope.scale_linear", GgufValue::F32(4.0)))
            .expect_err("the legacy linear scale key must be rejected");
        assert!(err.to_string().contains("rope.scale_linear"), "{err}");
    }

    #[test]
    fn rejects_metadata_that_changes_the_result_and_is_not_implemented() {
        for (key, value) in [
            ("llama.attention.value_length", GgufValue::U32(32)),
            ("llama.rope.dimension_count", GgufValue::U32(8)),
            ("llama.attention.scale", GgufValue::F32(0.5)),
            ("llama.embedding_scale", GgufValue::F32(12.0)),
            ("llama.residual_scale", GgufValue::F32(0.25)),
            ("llama.logit_scale", GgufValue::F32(8.0)),
        ] {
            let err = parse(minimal_llama().kv(key, value)).expect_err(key);
            assert!(err.to_string().contains(key), "{err}");
        }
    }

    #[test]
    fn accepts_the_same_metadata_when_it_changes_nothing() {
        let config = parse(
            minimal_llama()
                .kv("llama.attention.value_length", GgufValue::U32(16))
                .kv("llama.rope.dimension_count", GgufValue::U32(16))
                .kv("llama.embedding_scale", GgufValue::F32(1.0))
                .kv("llama.residual_scale", GgufValue::F32(1.0))
                .kv("llama.logit_scale", GgufValue::F32(1.0)),
        )
        .expect("values equal to what the engine computes must load");
        assert_eq!(config.head_dim, 16);
    }

    #[test]
    fn rejects_a_rope_frequency_tensor_naming_the_tensor() {
        let err = parse(minimal_llama().tensor(
            "rope_freqs.weight",
            vec![32],
            0,
            vec![0u8; 32 * 4],
        ))
        .expect_err("rope_freqs.weight must be rejected");
        assert!(err.to_string().contains("rope_freqs.weight"), "{err}");
    }

    #[test]
    fn rejects_a_head_count_whose_product_would_wrap() {
        let err = parse(
            GgufBuilder::new(3)
                .kv("general.architecture", GgufValue::String("llama".into()))
                .kv("llama.block_count", GgufValue::U32(1))
                .kv("llama.embedding_length", GgufValue::U32(32))
                .kv("llama.feed_forward_length", GgufValue::U32(64))
                .kv("llama.attention.head_count", GgufValue::U64(384_307_168_202_282_326))
                .kv("llama.attention.head_count_kv", GgufValue::U32(2))
                .kv("llama.attention.key_length", GgufValue::U32(48))
                .kv("llama.vocab_size", GgufValue::U32(8)),
        )
        .expect_err("a wrapping head count must be rejected");
        assert!(err.to_string().contains("num_heads"), "{err}");
    }
}
