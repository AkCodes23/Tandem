//! Load-time check that every tensor has the shape the kernels assume.
//!
//! Kernels take their loop bounds from tensor shapes, while buffers are sized from
//! `ModelConfig`. A file whose tensors disagree with its metadata would write past a buffer.

use crate::error::{Result, TandemError};
use crate::gguf::GgufFile;
use crate::model::ModelConfig;
use crate::tensor::DType;

const CONTEXT: &str = "validate_tensor_shapes";

/// Checks `[rows, cols]` for matrices and `[len]` for vectors. GGUF stores the fastest-varying
/// dimension first, so a matrix appears in the file as `[cols, rows]`.
fn check(gguf: &GgufFile, name: &str, expected: &[usize], required: bool) -> Result<()> {
    let Some(info) = gguf.tensor(name) else {
        if required {
            return Err(TandemError::invalid_input(
                CONTEXT,
                format!("missing required tensor '{name}'"),
            ));
        }
        return Ok(());
    };
    let significant = info.dims.iter().rposition(|&d| d != 1).map_or(1, |last| last + 1);
    let actual = info.dims[..significant.max(expected.len()).min(info.dims.len())].iter().rev();
    if actual.clone().copied().eq(expected.iter().map(|&d| d as u64)) {
        return Ok(());
    }
    Err(TandemError::invalid_input(
        CONTEXT,
        format!(
            "tensor '{name}' has shape {:?}, but the model metadata requires {expected:?}",
            actual.collect::<Vec<_>>()
        ),
    ))
}

fn check_f32(gguf: &GgufFile, name: &str, expected: &[usize], required: bool) -> Result<()> {
    check(gguf, name, expected, required)?;
    match gguf.tensor(name) {
        Some(info) if info.dtype != Some(DType::F32) => Err(TandemError::invalid_input(
            CONTEXT,
            format!("tensor '{name}' has type {:?}, but norms and biases must be F32", info.dtype),
        )),
        _ => Ok(()),
    }
}

pub fn validate_tensor_shapes(gguf: &GgufFile, config: &ModelConfig) -> Result<()> {
    let hidden = config.hidden_dim;
    let (q_dim, kv_dim) = (config.q_dim(), config.kv_dim());

    check(gguf, "token_embd.weight", &[config.vocab_size, hidden], true)?;
    check(gguf, "output.weight", &[config.vocab_size, hidden], false)?;
    check_f32(gguf, "output_norm.weight", &[hidden], true)?;

    let matrices = [
        ("attn_q", [q_dim, hidden]),
        ("attn_k", [kv_dim, hidden]),
        ("attn_v", [kv_dim, hidden]),
        ("attn_output", [hidden, q_dim]),
        ("ffn_gate", [config.ffn_dim, hidden]),
        ("ffn_up", [config.ffn_dim, hidden]),
        ("ffn_down", [hidden, config.ffn_dim]),
    ];
    let vectors = [
        ("attn_norm.weight", hidden, true),
        ("ffn_norm.weight", hidden, true),
        ("attn_q.bias", q_dim, false),
        ("attn_k.bias", kv_dim, false),
        ("attn_v.bias", kv_dim, false),
        ("attn_q_norm.weight", config.head_dim, false),
        ("attn_k_norm.weight", config.head_dim, false),
    ];
    for layer in 0..config.num_layers {
        for (name, shape) in &matrices {
            check(gguf, &format!("blk.{layer}.{name}.weight"), shape, true)?;
        }
        for &(name, len, required) in &vectors {
            check_f32(gguf, &format!("blk.{layer}.{name}"), &[len], required)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GgufValue;
    use crate::gguf::test_builder::GgufBuilder;

    // Every dimension differs, so a transposed or swapped matrix cannot slip through.
    const LAYERS: usize = 1;
    const HIDDEN: usize = 24;
    const FFN: usize = 48;
    const HEADS: usize = 4;
    const KV_HEADS: usize = 2;
    const HEAD_DIM: usize = 8;
    const VOCAB: usize = 12;
    const F32_TYPE: u32 = 0;
    const F16_TYPE: u32 = 1;

    fn q_dim() -> usize {
        HEADS * HEAD_DIM
    }

    fn kv_dim() -> usize {
        KV_HEADS * HEAD_DIM
    }

    /// A GGUF whose every tensor matches the metadata. `override_dims` replaces one tensor's shape.
    fn build(override_dims: Option<(&str, Vec<u64>)>, drop: Option<&str>) -> Vec<u8> {
        build_typed(override_dims, drop, None)
    }

    fn build_typed(
        override_dims: Option<(&str, Vec<u64>)>,
        drop: Option<&str>,
        f16_tensor: Option<&str>,
    ) -> Vec<u8> {
        let mut builder = GgufBuilder::new(3)
            .kv("general.architecture", GgufValue::String("llama".into()))
            .kv("llama.block_count", GgufValue::U32(LAYERS as u32))
            .kv("llama.embedding_length", GgufValue::U32(HIDDEN as u32))
            .kv("llama.feed_forward_length", GgufValue::U32(FFN as u32))
            .kv("llama.attention.head_count", GgufValue::U32(HEADS as u32))
            .kv("llama.attention.head_count_kv", GgufValue::U32(KV_HEADS as u32))
            .kv("llama.attention.key_length", GgufValue::U32(HEAD_DIM as u32))
            .kv("llama.vocab_size", GgufValue::U32(VOCAB as u32));

        // GGUF stores the fastest-varying dimension first, so a [rows, cols] matrix is [cols, rows].
        let mut tensors: Vec<(String, Vec<u64>)> = vec![
            ("token_embd.weight".into(), vec![HIDDEN as u64, VOCAB as u64]),
            ("output.weight".into(), vec![HIDDEN as u64, VOCAB as u64]),
            ("output_norm.weight".into(), vec![HIDDEN as u64]),
        ];
        for layer in 0..LAYERS {
            for (name, dims) in [
                ("attn_q.weight", vec![HIDDEN as u64, q_dim() as u64]),
                ("attn_k.weight", vec![HIDDEN as u64, kv_dim() as u64]),
                ("attn_v.weight", vec![HIDDEN as u64, kv_dim() as u64]),
                ("attn_output.weight", vec![q_dim() as u64, HIDDEN as u64]),
                ("ffn_gate.weight", vec![HIDDEN as u64, FFN as u64]),
                ("ffn_up.weight", vec![HIDDEN as u64, FFN as u64]),
                ("ffn_down.weight", vec![FFN as u64, HIDDEN as u64]),
                ("attn_norm.weight", vec![HIDDEN as u64]),
                ("ffn_norm.weight", vec![HIDDEN as u64]),
                ("attn_q.bias", vec![q_dim() as u64]),
            ] {
                tensors.push((format!("blk.{layer}.{name}"), dims));
            }
        }

        for (name, mut dims) in tensors {
            if drop == Some(name.as_str()) {
                continue;
            }
            if let Some((target, replacement)) = &override_dims
                && *target == name
            {
                dims = replacement.clone();
            }
            let elems: u64 = dims.iter().product();
            let (type_id, width) = match f16_tensor == Some(name.as_str()) {
                true => (F16_TYPE, 2),
                false => (F32_TYPE, 4),
            };
            builder = builder.tensor(&name, dims, type_id, vec![0u8; elems as usize * width]);
        }
        builder.build()
    }

    fn validate(raw: &[u8]) -> Result<()> {
        let gguf = GgufFile::from_bytes(raw).expect("test GGUF must parse");
        let config = ModelConfig::from_gguf(&gguf, None).expect("test metadata must parse");
        validate_tensor_shapes(&gguf, &config)
    }

    #[test]
    fn accepts_a_file_whose_tensors_match_the_metadata() {
        validate(&build(None, None)).expect("a consistent file must validate");
    }

    #[test]
    fn rejects_a_matrix_stored_the_wrong_way_round() {
        let err = validate(&build(
            Some(("blk.0.attn_q.weight", vec![q_dim() as u64, HIDDEN as u64])),
            None,
        ))
        .expect_err("a transposed attn_q must be rejected");
        assert!(err.to_string().contains("blk.0.attn_q.weight"), "{err}");
    }

    #[test]
    fn rejects_a_matrix_whose_rows_do_not_match_the_metadata() {
        let err = validate(&build(
            Some(("blk.0.ffn_down.weight", vec![(FFN + 8) as u64, HIDDEN as u64])),
            None,
        ))
        .expect_err("a wrong ffn_down row count must be rejected");
        assert!(err.to_string().contains("blk.0.ffn_down.weight"), "{err}");
    }

    #[test]
    fn rejects_an_optional_bias_of_the_wrong_length() {
        let err = validate(&build(Some(("blk.0.attn_q.bias", vec![kv_dim() as u64])), None))
            .expect_err("a q bias sized for k must be rejected");
        assert!(err.to_string().contains("blk.0.attn_q.bias"), "{err}");
    }

    #[test]
    fn rejects_a_missing_required_tensor_but_allows_a_missing_optional_one() {
        let err = validate(&build(None, Some("blk.0.ffn_gate.weight")))
            .expect_err("a missing ffn_gate must be rejected");
        assert!(err.to_string().contains("missing required tensor"), "{err}");

        validate(&build(None, Some("blk.0.attn_q.bias"))).expect("the q bias is optional");
    }

    #[test]
    fn rejects_norms_and_biases_that_are_not_f32() {
        for name in ["output_norm.weight", "blk.0.attn_norm.weight", "blk.0.attn_q.bias"] {
            let err = validate(&build_typed(None, None, Some(name)))
                .expect_err("an F16 vector must be rejected");
            assert!(err.to_string().contains(name), "{err}");
        }
        validate(&build_typed(None, None, Some("blk.0.attn_q.weight")))
            .expect("a matrix may be F16");
    }
}
