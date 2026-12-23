use crate::error::{Result, TandemError};
use crate::gguf::{GgufFile, GgufValue};
use crate::model::ModelConfig;
use crate::model::scratch::MAX_LOGIT_ROWS;
use crate::ops::AttentionOps;
use crate::ops::dflash::SELECTOR_TOP_K;
use crate::tensor::DType;

const CONTEXT: &str = "DflashConfig::from_gguf";
const ARCH: &str = "dflash";
const CONV_SIDES: usize = 2;
const COLUMN_MULTIPLE: usize = 256;
const UNSUPPORTED_KEYS: [&str; 9] = [
    "embedding_scale",
    "attention.scale",
    "attention.value_scale",
    "logit_scale",
    "final_logit_softcapping",
    "attention.sliding_window",
    "attention.kv_lora_rank",
    "hyper_connection_count",
    "rope.scaling.type",
];
const SHARED_TENSORS: [&str; 6] = [
    "fc.weight",
    "enc.output_norm.weight",
    "output_norm.weight",
    "selector_hidden.weight",
    "selector_predecessor.weight",
    "selector_successor.weight",
];
const F32_TENSOR_ENDINGS: [&str; 2] = ["norm.weight", "conv_base"];
const LAYER_TENSORS: [&str; 15] = [
    "attn_norm.weight",
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_q_norm.weight",
    "attn_k_norm.weight",
    "attn_output.weight",
    "attn_conv_proj.weight",
    "attn_conv_base",
    "ffn_norm.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_down.weight",
    "ffn_conv_proj.weight",
    "ffn_conv_base",
];

#[derive(Debug, Clone, PartialEq)]
pub struct DflashConfig {
    pub num_layers: usize,
    pub hidden_dim: usize,
    pub ffn_dim: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub block_size: usize,
    pub conv_taps: usize,
    pub conv_group: usize,
    pub selector_rank: usize,
    pub target_layers: Vec<usize>,
    pub mask_token: u32,
}

fn invalid(reason: String) -> TandemError {
    TandemError::invalid_input(CONTEXT, reason)
}

fn size(gguf: &GgufFile, suffix: &str) -> Result<usize> {
    gguf.get_arch_metadata(suffix)
        .and_then(GgufValue::as_usize)
        .filter(|&value| value > 0)
        .ok_or_else(|| invalid(format!("missing or zero key '{ARCH}.{suffix}'")))
}

fn positive(gguf: &GgufFile, suffix: &str) -> Result<f32> {
    gguf.get_arch_metadata(suffix)
        .and_then(GgufValue::as_f32)
        .filter(|value| value.is_finite() && *value > 0.0)
        .ok_or_else(|| invalid(format!("missing or invalid key '{ARCH}.{suffix}'")))
}

fn target_layers(gguf: &GgufFile) -> Result<Vec<usize>> {
    let layers = gguf
        .get_arch_metadata("target_layers")
        .and_then(GgufValue::as_array)
        .and_then(|values| values.iter().map(GgufValue::as_usize).collect::<Option<Vec<_>>>())
        .ok_or_else(|| invalid(format!("missing or invalid key '{ARCH}.target_layers'")))?;
    match layers.is_empty() || layers.windows(2).any(|pair| pair[0] >= pair[1]) {
        true => Err(invalid(format!("target_layers {layers:?} must be increasing and not empty"))),
        false => Ok(layers),
    }
}

impl DflashConfig {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let arch = gguf.architecture().unwrap_or("unknown");
        if arch != ARCH {
            return Err(invalid(format!("'{arch}' is not a DFlash2 draft model")));
        }
        if let Some(key) = UNSUPPORTED_KEYS.iter().find(|key| gguf.get_arch_metadata(key).is_some()) {
            return Err(invalid(format!("key '{ARCH}.{key}' is not supported")));
        }
        let hidden_dim = size(gguf, "embedding_length")?;
        let config = Self {
            num_layers: size(gguf, "block_count")?,
            hidden_dim,
            ffn_dim: size(gguf, "feed_forward_length")?,
            num_heads: size(gguf, "attention.head_count")?,
            num_kv_heads: size(gguf, "attention.head_count_kv")?,
            head_dim: size(gguf, "attention.key_length")?,
            vocab_size: gguf
                .get_metadata("tokenizer.ggml.tokens")
                .and_then(GgufValue::as_array)
                .map(<[_]>::len)
                .ok_or_else(|| invalid("missing key 'tokenizer.ggml.tokens'".to_string()))?,
            rope_theta: positive(gguf, "rope.freq_base")?,
            rms_eps: positive(gguf, "attention.layer_norm_rms_epsilon")?,
            block_size: size(gguf, "block_size")?,
            conv_taps: size(gguf, "conv_kernel_size")?,
            conv_group: size(gguf, "conv_group_size")?,
            selector_rank: size(gguf, "selector_rank")?,
            target_layers: target_layers(gguf)?,
            mask_token: gguf
                .get_metadata("tokenizer.ggml.mask_token_id")
                .and_then(GgufValue::as_u32)
                .ok_or_else(|| invalid("missing key 'tokenizer.ggml.mask_token_id'".to_string()))?,
        };
        config.check_ranges(size(gguf, "selector_top_k")?)?;
        config.check_tensors(gguf)?;
        Ok(config)
    }

    pub fn q_dim(&self) -> usize {
        self.num_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }

    pub fn conv_dim(&self) -> usize {
        CONV_SIDES * self.conv_taps * self.hidden_dim / self.conv_group
    }

    pub fn feature_dim(&self) -> usize {
        self.target_layers.len() * self.hidden_dim
    }

    pub fn draft_steps(&self) -> usize {
        self.block_size - 1
    }

    fn check_ranges(&self, top_k: usize) -> Result<()> {
        if top_k != SELECTOR_TOP_K {
            return Err(invalid(format!("selector_top_k is {top_k}, expected {SELECTOR_TOP_K}")));
        }
        if !(2..=MAX_LOGIT_ROWS).contains(&self.block_size) {
            return Err(invalid(format!("block_size {} is outside 2..={MAX_LOGIT_ROWS}", self.block_size)));
        }
        if self.hidden_dim % self.conv_group != 0 || self.hidden_dim % COLUMN_MULTIPLE != 0 {
            return Err(invalid(format!(
                "embedding_length {} must be a multiple of {COLUMN_MULTIPLE} and of conv_group_size {}",
                self.hidden_dim, self.conv_group
            )));
        }
        if self.mask_token as usize >= self.vocab_size {
            return Err(invalid(format!("mask token {} is outside the vocabulary", self.mask_token)));
        }
        Ok(())
    }

    fn expected_dims(&self, tensor: &str) -> Vec<usize> {
        let hidden = self.hidden_dim;
        match tensor {
            "fc.weight" => vec![self.feature_dim(), hidden],
            "selector_hidden.weight" => vec![hidden, self.selector_rank],
            "selector_predecessor.weight" | "selector_successor.weight" => vec![self.selector_rank, self.vocab_size],
            "attn_q.weight" => vec![hidden, self.q_dim()],
            "attn_k.weight" | "attn_v.weight" => vec![hidden, self.kv_dim()],
            "attn_output.weight" => vec![self.q_dim(), hidden],
            "attn_q_norm.weight" | "attn_k_norm.weight" => vec![self.head_dim],
            "ffn_gate.weight" | "ffn_up.weight" => vec![hidden, self.ffn_dim],
            "ffn_down.weight" => vec![self.ffn_dim, hidden],
            "attn_conv_proj.weight" | "ffn_conv_proj.weight" => vec![hidden, self.conv_dim()],
            "attn_conv_base" | "ffn_conv_base" => vec![hidden, self.conv_taps, CONV_SIDES],
            _ => vec![hidden],
        }
    }

    fn check_tensors(&self, gguf: &GgufFile) -> Result<()> {
        let expected = self.num_layers.checked_mul(LAYER_TENSORS.len()).and_then(|n| n.checked_add(SHARED_TENSORS.len()));
        if expected != Some(gguf.tensors.len()) {
            return Err(invalid(format!(
                "the file has {} tensors, which does not match {ARCH}.block_count {}",
                gguf.tensors.len(),
                self.num_layers
            )));
        }
        let shared = SHARED_TENSORS.iter().map(|name| (name.to_string(), *name));
        let layered = (0..self.num_layers)
            .flat_map(|layer| LAYER_TENSORS.iter().map(move |name| (format!("blk.{layer}.{name}"), *name)));
        for (name, kind) in shared.chain(layered) {
            let info = gguf.tensor(&name).ok_or_else(|| invalid(format!("missing tensor '{name}'")))?;
            let dims = self.expected_dims(kind);
            if !info.dims.iter().map(|&dim| dim as usize).eq(dims.iter().copied()) {
                return Err(invalid(format!("tensor '{name}' has shape {:?}, expected {dims:?}", info.dims)));
            }
            if F32_TENSOR_ENDINGS.iter().any(|ending| kind.ends_with(ending)) && info.dtype != Some(DType::F32) {
                return Err(invalid(format!("tensor '{name}' has type {}, but it must be F32", info.type_name())));
            }
        }
        Ok(())
    }

    pub fn check_target(&self, target: &ModelConfig) -> Result<()> {
        let pairs = [
            ("embedding_length", self.hidden_dim, target.hidden_dim),
            ("attention.head_count", self.num_heads, target.num_heads),
            ("attention.head_count_kv", self.num_kv_heads, target.num_kv_heads),
            ("attention.key_length", self.head_dim, target.head_dim),
            ("vocabulary size", self.vocab_size, target.vocab_size),
        ];
        if let Some((name, ours, theirs)) = pairs.into_iter().find(|(_, ours, theirs)| ours != theirs) {
            return Err(invalid(format!(
                "this draft model was trained for another model: {name} is {ours}, but '{}' has {theirs}",
                target.model_name
            )));
        }
        let last_layer = self.target_layers.last().copied().unwrap_or(0);
        if last_layer >= target.num_layers || self.ffn_dim > target.ffn_dim {
            return Err(invalid(format!(
                "this draft model reads layer {last_layer} and has feed_forward_length {}, but '{}' has {} layers and {}",
                self.ffn_dim, target.model_name, target.num_layers, target.ffn_dim
            )));
        }
        match AttentionOps::supports_tiles(self.head_dim) {
            true => Ok(()),
            false => Err(invalid(format!("head_dim {} is not supported", self.head_dim))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::test_builder::GgufBuilder;

    const F32_TYPE: u32 = 0;
    const F16_TYPE: u32 = 1;
    const LAYERS: usize = 2;

    fn small_config() -> DflashConfig {
        DflashConfig {
            num_layers: LAYERS,
            hidden_dim: 256,
            ffn_dim: 32,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 32,
            vocab_size: 8,
            rope_theta: 10_000.0,
            rms_eps: 1e-6,
            block_size: 4,
            conv_taps: 2,
            conv_group: 64,
            selector_rank: 4,
            target_layers: vec![1, 3],
            mask_token: 7,
        }
    }

    fn parse(block_count: u32, f16_tensor: Option<&str>) -> Result<DflashConfig> {
        let config = small_config();
        let number = |value: usize| GgufValue::U32(value as u32);
        let words = (0..config.vocab_size).map(|i| GgufValue::String(format!("t{i}"))).collect();
        let metadata = [
            ("general.architecture", GgufValue::String(ARCH.into())),
            ("dflash.block_count", GgufValue::U32(block_count)),
            ("dflash.embedding_length", number(config.hidden_dim)),
            ("dflash.feed_forward_length", number(config.ffn_dim)),
            ("dflash.attention.head_count", number(config.num_heads)),
            ("dflash.attention.head_count_kv", number(config.num_kv_heads)),
            ("dflash.attention.key_length", number(config.head_dim)),
            ("dflash.rope.freq_base", GgufValue::F32(config.rope_theta)),
            ("dflash.attention.layer_norm_rms_epsilon", GgufValue::F32(config.rms_eps)),
            ("dflash.block_size", number(config.block_size)),
            ("dflash.conv_kernel_size", number(config.conv_taps)),
            ("dflash.conv_group_size", number(config.conv_group)),
            ("dflash.selector_rank", number(config.selector_rank)),
            ("dflash.selector_top_k", number(SELECTOR_TOP_K)),
            ("dflash.target_layers", GgufValue::Array(config.target_layers.iter().map(|&l| number(l)).collect())),
            ("tokenizer.ggml.tokens", GgufValue::Array(words)),
            ("tokenizer.ggml.mask_token_id", GgufValue::U32(config.mask_token)),
        ];
        let builder = metadata.into_iter().fold(GgufBuilder::new(3), |file, (key, value)| file.kv(key, value));
        let layered = (0..LAYERS).flat_map(|layer| LAYER_TENSORS.map(|kind| (format!("blk.{layer}.{kind}"), kind)));
        let names = SHARED_TENSORS.map(|kind| (kind.to_string(), kind)).into_iter().chain(layered);
        let builder = names.fold(builder, |file, (name, kind)| {
            let dims = config.expected_dims(kind);
            let elements: usize = dims.iter().product();
            let (dtype, width) = if f16_tensor == Some(&name) { (F16_TYPE, 2) } else { (F32_TYPE, 4) };
            file.tensor(&name, dims.iter().map(|&dim| dim as u64).collect(), dtype, vec![0; elements * width])
        });
        DflashConfig::from_gguf(&GgufFile::from_bytes(&builder.build()).expect("test GGUF"))
    }

    #[test]
    fn a_complete_draft_model_is_accepted() {
        assert_eq!(parse(LAYERS as u32, None).expect("complete file"), small_config());
    }

    #[test]
    fn a_block_count_that_does_not_match_the_file_is_rejected_before_it_is_used() {
        for block_count in [1, 3, 4_000_000_000] {
            let message = parse(block_count, None).expect_err("wrong block count").to_string();
            assert!(message.contains("36 tensors") && message.contains(&block_count.to_string()), "{message}");
        }
    }

    #[test]
    fn norms_and_convolution_bases_must_be_f32() {
        for name in ["output_norm.weight", "enc.output_norm.weight", "blk.0.attn_q_norm.weight", "blk.1.ffn_norm.weight", "blk.0.attn_conv_base", "blk.1.ffn_conv_base"] {
            let message = parse(LAYERS as u32, Some(name)).expect_err(name).to_string();
            assert!(message.contains(name) && message.contains("F32"), "{message}");
        }
        assert!(parse(LAYERS as u32, Some("fc.weight")).is_ok());
    }
}
