use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufReader, Cursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::error::{Result, TandemError};
use crate::tensor::DType;

pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";
pub const GGUF_VERSION_MIN: u32 = 2;
pub const GGUF_VERSION_MAX: u32 = 3;
pub const DEFAULT_ALIGNMENT: u64 = 32;
pub const MAX_ALIGNMENT: u64 = 1024 * 1024;
pub const MAX_METADATA_KV_COUNT: u64 = 1_000_000;
pub const MAX_TENSOR_COUNT: u64 = 1_000_000;
pub const MAX_STRING_LEN: u64 = 64 * 1024 * 1024;
pub const MAX_ARRAY_LEN: u64 = 10_000_000;
pub const MAX_ARRAY_NESTING_DEPTH: usize = 8;
/// Upper bound on the host memory the parsed metadata may take.
///
/// A `GgufValue` costs about 32 bytes, so a byte array expands roughly 32-fold from the file.
/// Without this bound a modest malformed file could ask for many gigabytes.
pub const MAX_METADATA_MEMORY_BYTES: u64 = 512 * 1024 * 1024;
pub const MAX_TENSOR_DIMS: u32 = 4;
pub const DEFAULT_CHUNK_BYTES: usize = 32 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(u64::from(v)),
            Self::U16(v) => Some(u64::from(v)),
            Self::U32(v) => Some(u64::from(v)),
            Self::U64(v) => Some(v),
            Self::I8(v) if v >= 0 => Some(v as u64),
            Self::I16(v) if v >= 0 => Some(v as u64),
            Self::I32(v) if v >= 0 => Some(v as u64),
            Self::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::I8(v) => Some(i64::from(v)),
            Self::I16(v) => Some(i64::from(v)),
            Self::I32(v) => Some(i64::from(v)),
            Self::I64(v) => Some(v),
            Self::U8(v) => Some(i64::from(v)),
            Self::U16(v) => Some(i64::from(v)),
            Self::U32(v) => Some(i64::from(v)),
            Self::U64(v) => i64::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_u32(&self) -> Option<u32> {
        self.as_u64().and_then(|v| u32::try_from(v).ok())
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().and_then(|v| usize::try_from(v).ok())
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::F32(v) => Some(f64::from(v)),
            Self::F64(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            Self::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    pub fn as_string_array(&self) -> Option<Vec<&str>> {
        let items = self.as_array()?;
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            out.push(item.as_str()?);
        }
        Some(out)
    }

    pub fn as_f32_array(&self) -> Option<Vec<f32>> {
        let items = self.as_array()?;
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            out.push(item.as_f32()?);
        }
        Some(out)
    }

    pub fn as_i32_array(&self) -> Option<Vec<i32>> {
        let items = self.as_array()?;
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            let v = item.as_i64()?;
            out.push(i32::try_from(v).ok()?);
        }
        Some(out)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgmlTypeSpec {
    pub id: u32,
    pub name: &'static str,
    pub block_elements: u64,
    pub block_bytes: u64,
}

pub fn ggml_type_spec(type_id: u32) -> Option<GgmlTypeSpec> {
    let (name, block_elements, block_bytes) = match type_id {
        0 => ("F32", 1, 4),
        1 => ("F16", 1, 2),
        2 => ("Q4_0", 32, 18),
        3 => ("Q4_1", 32, 20),
        6 => ("Q5_0", 32, 22),
        7 => ("Q5_1", 32, 24),
        8 => ("Q8_0", 32, 34),
        9 => ("Q8_1", 32, 36),
        10 => ("Q2_K", 256, 84),
        11 => ("Q3_K", 256, 110),
        12 => ("Q4_K", 256, 144),
        13 => ("Q5_K", 256, 176),
        14 => ("Q6_K", 256, 210),
        15 => ("Q8_K", 256, 292),
        16 => ("IQ2_XXS", 256, 66),
        17 => ("IQ2_XS", 256, 74),
        18 => ("IQ3_XXS", 256, 98),
        19 => ("IQ1_S", 256, 50),
        20 => ("IQ4_NL", 32, 18),
        21 => ("IQ3_S", 256, 110),
        22 => ("IQ2_S", 256, 82),
        23 => ("IQ4_XS", 256, 136),
        24 => ("I8", 1, 1),
        25 => ("I16", 1, 2),
        26 => ("I32", 1, 4),
        27 => ("I64", 1, 8),
        28 => ("F64", 1, 8),
        29 => ("IQ1_M", 256, 56),
        30 => ("BF16", 1, 2),
        34 => ("TQ1_0", 256, 54),
        35 => ("TQ2_0", 256, 66),
        39 => ("MXFP4", 32, 17),
        _ => return None,
    };
    Some(GgmlTypeSpec {
        id: type_id,
        name,
        block_elements,
        block_bytes,
    })
}

pub fn ggml_type_name(type_id: u32) -> String {
    match ggml_type_spec(type_id) {
        Some(spec) => spec.name.to_string(),
        None => format!("UNKNOWN({type_id})"),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type_id: u32,
    pub dtype: Option<DType>,
    pub offset: u64,
    pub byte_len: usize,
}

impl GgufTensorInfo {
    pub fn element_count(&self) -> Result<u64> {
        checked_element_count(&self.dims)
    }

    pub fn type_name(&self) -> String {
        ggml_type_name(self.ggml_type_id)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorTypeStats {
    pub ggml_type_id: u32,
    pub count: usize,
    pub total_bytes: u64,
    pub supported: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GgufModelSummary {
    pub architecture: String,
    pub model_name: Option<String>,
    pub file_type: Option<u64>,
    pub gguf_version: u32,
    pub alignment: u64,
    pub data_offset: u64,
    pub file_len: u64,
    pub metadata_count: usize,
    pub tensor_count: usize,
    pub num_layers: Option<u64>,
    pub hidden_dim: Option<u64>,
    pub intermediate_dim: Option<u64>,
    pub num_heads: Option<u64>,
    pub num_kv_heads: Option<u64>,
    pub head_dim: Option<u64>,
    pub vocab_size: Option<u64>,
    pub context_length: Option<u64>,
    pub rope_theta: Option<f64>,
    pub rms_eps: Option<f64>,
    pub attn_logit_softcap: Option<f64>,
    pub final_logit_softcap: Option<f64>,
    pub sliding_window: Option<u64>,
    pub tokenizer_model: Option<String>,
    pub has_chat_template: bool,
    pub tensor_type_histogram: BTreeMap<String, TensorTypeStats>,
    pub unsupported_types: Vec<String>,
    pub total_weight_bytes: u64,
}

impl GgufModelSummary {
    pub fn format_report(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "GGUF v{} inspection summary", self.gguf_version);
        let _ = writeln!(out, "  architecture      : {}", self.architecture);
        if let Some(name) = &self.model_name {
            let _ = writeln!(out, "  model_name        : {name}");
        }
        let _ = writeln!(
            out,
            "  file_size         : {} bytes (data_offset={}, alignment={})",
            self.file_len, self.data_offset, self.alignment
        );
        let _ = writeln!(
            out,
            "  counts            : {} tensors, {} metadata keys",
            self.tensor_count, self.metadata_count
        );
        let _ = writeln!(
            out,
            "  dims              : layers={:?}, hidden={:?}, ffn={:?}, heads={:?}, kv_heads={:?}, head_dim={:?}",
            self.num_layers,
            self.hidden_dim,
            self.intermediate_dim,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim
        );
        let _ = writeln!(
            out,
            "  vocab / context   : vocab={:?}, context={:?}, rope_theta={:?}, rms_eps={:?}",
            self.vocab_size, self.context_length, self.rope_theta, self.rms_eps
        );
        if self.attn_logit_softcap.is_some()
            || self.final_logit_softcap.is_some()
            || self.sliding_window.is_some()
        {
            let _ = writeln!(
                out,
                "  attention_extras  : attn_softcap={:?}, final_softcap={:?}, sliding_window={:?}",
                self.attn_logit_softcap, self.final_logit_softcap, self.sliding_window
            );
        }
        let _ = writeln!(
            out,
            "  tokenizer         : model={:?}, chat_template={}",
            self.tokenizer_model, self.has_chat_template
        );
        let _ = writeln!(
            out,
            "  total_weight_bytes: {} ({:.2} MiB)",
            self.total_weight_bytes,
            self.total_weight_bytes as f64 / (1024.0 * 1024.0)
        );
        let _ = writeln!(out, "  tensor_types:");
        for (name, stats) in &self.tensor_type_histogram {
            let status = if stats.supported {
                "supported"
            } else {
                "UNSUPPORTED"
            };
            let _ = writeln!(
                out,
                "    {name:<10} (id={:>2}): {:>4} tensors, {:>12} bytes [{status}]",
                stats.ggml_type_id, stats.count, stats.total_bytes
            );
        }
        out
    }
}

#[derive(Debug, Clone)]
pub struct GgufFile {
    pub version: u32,
    pub alignment: u64,
    pub data_offset: u64,
    pub file_len: u64,
    pub metadata: BTreeMap<String, GgufValue>,
    pub tensors: Vec<GgufTensorInfo>,
    tensor_index: HashMap<String, usize>,
}

impl GgufFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        let file = File::open(path_ref).map_err(|e| {
            TandemError::win32_io(
                "File::open",
                path_ref.display().to_string(),
                0,
                e.raw_os_error().unwrap_or(0) as u32,
                e.to_string(),
            )
        })?;
        let file_len = file
            .metadata()
            .map_err(|e| {
                TandemError::win32_io(
                    "File::metadata",
                    path_ref.display().to_string(),
                    0,
                    e.raw_os_error().unwrap_or(0) as u32,
                    e.to_string(),
                )
            })?
            .len();
        let mut reader = BufReader::with_capacity(64 * 1024, file);
        Self::from_reader(&mut reader, file_len)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut cursor = Cursor::new(bytes);
        Self::from_reader(&mut cursor, bytes.len() as u64)
    }

    /// Parses with an explicit cap on the memory the metadata may take. Tests use a small cap.
    pub fn from_bytes_with_metadata_cap(bytes: &[u8], metadata_cap: u64) -> Result<Self> {
        let mut cursor = Cursor::new(bytes);
        Self::from_reader_with_metadata_cap(&mut cursor, bytes.len() as u64, metadata_cap)
    }

    pub fn from_reader<R: Read>(reader: &mut R, file_len: u64) -> Result<Self> {
        Self::from_reader_with_metadata_cap(reader, file_len, MAX_METADATA_MEMORY_BYTES)
    }

    pub fn from_reader_with_metadata_cap<R: Read>(
        reader: &mut R,
        file_len: u64,
        metadata_cap: u64,
    ) -> Result<Self> {
        let mut r = CountingReader::new(reader, file_len, metadata_cap);

        let magic = r.read_exact_array::<4>("gguf.magic")?;
        if magic != GGUF_MAGIC {
            return Err(TandemError::invalid_input(
                "gguf.magic",
                format!("expected magic {:?}, got {:?}", GGUF_MAGIC, magic),
            ));
        }

        let version = r.read_u32("gguf.version")?;
        if !(GGUF_VERSION_MIN..=GGUF_VERSION_MAX).contains(&version) {
            return Err(TandemError::invalid_input(
                "gguf.version",
                format!(
                    "unsupported GGUF version {version} (supported: {GGUF_VERSION_MIN}..={GGUF_VERSION_MAX})"
                ),
            ));
        }

        let tensor_count = r.read_u64("gguf.tensor_count")?;
        if tensor_count > MAX_TENSOR_COUNT {
            return Err(TandemError::invalid_input(
                "gguf.tensor_count",
                format!(
                    "tensor_count {tensor_count} exceeds safety cap {MAX_TENSOR_COUNT}"
                ),
            ));
        }

        let metadata_kv_count = r.read_u64("gguf.metadata_kv_count")?;
        if metadata_kv_count > MAX_METADATA_KV_COUNT {
            return Err(TandemError::invalid_input(
                "gguf.metadata_kv_count",
                format!(
                    "metadata_kv_count {metadata_kv_count} exceeds safety cap {MAX_METADATA_KV_COUNT}"
                ),
            ));
        }

        let mut metadata = BTreeMap::new();
        for kv_idx in 0..metadata_kv_count {
            let key = r.read_string("gguf.metadata_key")?;
            if key.is_empty() {
                return Err(TandemError::invalid_input(
                    "gguf.metadata_key",
                    format!("empty metadata key at index {kv_idx}"),
                ));
            }
            let value_type = r.read_u32("gguf.metadata_value_type")?;
            let value = r.read_value(value_type, 0)?;
            if metadata.insert(key.clone(), value).is_some() {
                return Err(TandemError::invalid_input(
                    "gguf.metadata_key",
                    format!("duplicate metadata key '{key}'"),
                ));
            }
        }

        let alignment = parse_alignment(&metadata)?;

        let tensor_count_usize = usize::try_from(tensor_count).map_err(|_| {
            TandemError::invalid_input("gguf.tensor_count", "tensor_count exceeds usize")
        })?;
        let mut tensors = Vec::with_capacity(tensor_count_usize.min(4096));
        let mut tensor_index = HashMap::with_capacity(tensor_count_usize.min(4096));

        for idx in 0..tensor_count_usize {
            let name = r.read_string("gguf.tensor.name")?;
            if name.is_empty() {
                return Err(TandemError::invalid_input(
                    "gguf.tensor.name",
                    format!("empty tensor name at index {idx}"),
                ));
            }
            if tensor_index.contains_key(&name) {
                return Err(TandemError::invalid_input(
                    "gguf.tensor.name",
                    format!("duplicate tensor name '{name}'"),
                ));
            }

            let n_dims = r.read_u32("gguf.tensor.n_dims")?;
            if n_dims == 0 || n_dims > MAX_TENSOR_DIMS {
                return Err(TandemError::invalid_input(
                    "gguf.tensor.n_dims",
                    format!(
                        "tensor '{name}' has invalid n_dims={n_dims} (expected 1..={MAX_TENSOR_DIMS})"
                    ),
                ));
            }

            let mut dims = Vec::with_capacity(n_dims as usize);
            for dim_idx in 0..n_dims {
                let d = r.read_u64("gguf.tensor.dim")?;
                if d == 0 {
                    return Err(TandemError::invalid_input(
                        "gguf.tensor.dim",
                        format!("tensor '{name}' has zero dimension at axis {dim_idx}"),
                    ));
                }
                dims.push(d);
            }

            let ggml_type_id = r.read_u32("gguf.tensor.type")?;
            let offset = r.read_u64("gguf.tensor.offset")?;

            let spec = ggml_type_spec(ggml_type_id).ok_or_else(|| {
                TandemError::invalid_input(
                    "gguf.tensor.type",
                    format!("tensor '{name}' has unknown GGML type id {ggml_type_id}"),
                )
            })?;

            let byte_len = compute_tensor_byte_len(&name, &dims, spec)?;
            let dtype = DType::from_ggml_type_id(ggml_type_id);

            tensor_index.insert(name.clone(), idx);
            tensors.push(GgufTensorInfo {
                name,
                dims,
                ggml_type_id,
                dtype,
                offset,
                byte_len,
            });
        }

        let header_end = r.bytes_read();
        let data_offset = align_up_u64(header_end, alignment).ok_or_else(|| {
            TandemError::invalid_input(
                "gguf.alignment",
                format!(
                    "data_offset overflow aligning header_end={header_end} to alignment={alignment}"
                ),
            )
        })?;

        if data_offset > file_len {
            return Err(TandemError::invalid_input(
                "gguf.data_offset",
                format!(
                    "aligned data_offset {data_offset} exceeds file length {file_len}"
                ),
            ));
        }

        for tensor in &tensors {
            if tensor.offset % alignment != 0 {
                return Err(TandemError::invalid_input(
                    "gguf.tensor.offset",
                    format!(
                        "tensor '{}' offset {} is not aligned to {} bytes",
                        tensor.name, tensor.offset, alignment
                    ),
                ));
            }
            let abs_start = data_offset.checked_add(tensor.offset).ok_or_else(|| {
                TandemError::invalid_input(
                    "gguf.tensor.offset",
                    format!(
                        "tensor '{}' data_offset ({data_offset}) + offset ({}) overflows u64",
                        tensor.name, tensor.offset
                    ),
                )
            })?;
            let abs_end = abs_start
                .checked_add(tensor.byte_len as u64)
                .ok_or_else(|| {
                    TandemError::invalid_input(
                        "gguf.tensor.bounds",
                        format!(
                            "tensor '{}' abs_start ({abs_start}) + byte_len ({}) overflows u64",
                            tensor.name, tensor.byte_len
                        ),
                    )
                })?;
            if abs_end > file_len {
                return Err(TandemError::invalid_input(
                    "gguf.tensor.bounds",
                    format!(
                        "tensor '{}' spans [{abs_start}..{abs_end}) which exceeds file_len {file_len}",
                        tensor.name
                    ),
                ));
            }
        }

        Ok(Self {
            version,
            alignment,
            data_offset,
            file_len,
            metadata,
            tensors,
            tensor_index,
        })
    }

    pub fn get_metadata(&self, key: &str) -> Option<&GgufValue> {
        self.metadata.get(key)
    }

    pub fn architecture(&self) -> Option<&str> {
        self.get_metadata("general.architecture")?.as_str()
    }

    pub fn get_arch_metadata(&self, suffix: &str) -> Option<&GgufValue> {
        let arch = self.architecture()?;
        let full_key = format!("{arch}.{suffix}");
        self.metadata.get(&full_key)
    }

    pub fn tensor(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.tensor_index.get(name).map(|&idx| &self.tensors[idx])
    }

    pub fn validate_supported_tensors(&self) -> Result<()> {
        let mut unsupported: BTreeMap<String, (usize, String)> = BTreeMap::new();
        for tensor in &self.tensors {
            if tensor.dtype.is_none() {
                let type_name = tensor.type_name();
                let entry = unsupported
                    .entry(type_name)
                    .or_insert_with(|| (0, tensor.name.clone()));
                entry.0 += 1;
            }
        }
        if unsupported.is_empty() {
            return Ok(());
        }
        let details: Vec<String> = unsupported
            .into_iter()
            .map(|(ty, (count, sample))| format!("{ty} ({count} tensors, e.g. '{sample}')"))
            .collect();
        Err(TandemError::invalid_input(
            "gguf.validate_supported_tensors",
            format!("unsupported GGML tensor type(s): {}", details.join(", ")),
        ))
    }

    pub fn validate_required_arch_keys(&self) -> Result<()> {
        let arch = self.architecture().ok_or_else(|| {
            TandemError::invalid_input(
                "gguf.metadata",
                "missing required key 'general.architecture'",
            )
        })?;
        for suffix in [
            "block_count",
            "embedding_length",
            "attention.head_count",
            "attention.head_count_kv",
        ] {
            let key = format!("{arch}.{suffix}");
            if self
                .metadata
                .get(&key)
                .and_then(GgufValue::as_u64)
                .filter(|&v| v > 0)
                .is_none()
            {
                return Err(TandemError::invalid_input(
                    "gguf.metadata",
                    format!("missing or zero required architecture key '{key}'"),
                ));
            }
        }
        Ok(())
    }

    pub fn summarize(&self) -> GgufModelSummary {
        let architecture = self
            .architecture()
            .unwrap_or("<missing>")
            .to_string();
        let model_name = self
            .get_metadata("general.name")
            .and_then(GgufValue::as_str)
            .map(ToOwned::to_owned);
        let file_type = self
            .get_metadata("general.file_type")
            .and_then(GgufValue::as_u64);

        let num_layers = self
            .get_arch_metadata("block_count")
            .and_then(GgufValue::as_u64);
        let hidden_dim = self
            .get_arch_metadata("embedding_length")
            .and_then(GgufValue::as_u64);
        let intermediate_dim = self
            .get_arch_metadata("feed_forward_length")
            .and_then(GgufValue::as_u64);
        let num_heads = self
            .get_arch_metadata("attention.head_count")
            .and_then(GgufValue::as_u64);
        let num_kv_heads = self
            .get_arch_metadata("attention.head_count_kv")
            .and_then(GgufValue::as_u64);
        let head_dim = self
            .get_arch_metadata("attention.key_length")
            .and_then(GgufValue::as_u64)
            .or_else(|| match (hidden_dim, num_heads) {
                (Some(h), Some(n)) if n > 0 && h % n == 0 => Some(h / n),
                _ => None,
            });
        let vocab_size = self
            .get_arch_metadata("vocab_size")
            .and_then(GgufValue::as_u64)
            .or_else(|| {
                self.get_metadata("tokenizer.ggml.tokens")
                    .and_then(GgufValue::as_array)
                    .map(|arr| arr.len() as u64)
            });
        let context_length = self
            .get_arch_metadata("context_length")
            .and_then(GgufValue::as_u64);
        let rope_theta = self
            .get_arch_metadata("rope.freq_base")
            .and_then(GgufValue::as_f64);
        let rms_eps = self
            .get_arch_metadata("attention.layer_norm_rms_epsilon")
            .and_then(GgufValue::as_f64);
        let attn_logit_softcap = self
            .get_arch_metadata("attn_logit_softcapping")
            .and_then(GgufValue::as_f64);
        let final_logit_softcap = self
            .get_arch_metadata("final_logit_softcapping")
            .and_then(GgufValue::as_f64);
        let sliding_window = self
            .get_arch_metadata("attention.sliding_window")
            .and_then(GgufValue::as_u64);
        let tokenizer_model = self
            .get_metadata("tokenizer.ggml.model")
            .and_then(GgufValue::as_str)
            .map(ToOwned::to_owned);
        let has_chat_template = self
            .get_metadata("tokenizer.chat_template")
            .and_then(GgufValue::as_str)
            .is_some_and(|s| !s.is_empty());

        let mut histogram: BTreeMap<String, TensorTypeStats> = BTreeMap::new();
        let mut total_weight_bytes: u64 = 0;

        for tensor in &self.tensors {
            let type_name = tensor.type_name();
            let entry = histogram.entry(type_name).or_insert(TensorTypeStats {
                ggml_type_id: tensor.ggml_type_id,
                count: 0,
                total_bytes: 0,
                supported: tensor.dtype.is_some(),
            });
            entry.count += 1;
            entry.total_bytes = entry.total_bytes.saturating_add(tensor.byte_len as u64);
            total_weight_bytes = total_weight_bytes.saturating_add(tensor.byte_len as u64);
        }

        let unsupported_types = histogram
            .iter()
            .filter(|(_, stats)| !stats.supported)
            .map(|(name, _)| name.clone())
            .collect();

        GgufModelSummary {
            architecture,
            model_name,
            file_type,
            gguf_version: self.version,
            alignment: self.alignment,
            data_offset: self.data_offset,
            file_len: self.file_len,
            metadata_count: self.metadata.len(),
            tensor_count: self.tensors.len(),
            num_layers,
            hidden_dim,
            intermediate_dim,
            num_heads,
            num_kv_heads,
            head_dim,
            vocab_size,
            context_length,
            rope_theta,
            rms_eps,
            attn_logit_softcap,
            final_logit_softcap,
            sliding_window,
            tokenizer_model,
            has_chat_template,
            tensor_type_histogram: histogram,
            unsupported_types,
            total_weight_bytes,
        }
    }
}

pub fn inspect_gguf(path: impl AsRef<Path>) -> Result<(GgufFile, GgufModelSummary)> {
    let gguf = GgufFile::open(path)?;
    let summary = gguf.summarize();
    Ok((gguf, summary))
}

pub struct ChunkedWeightReader<R = File> {
    reader: R,
    source_label: String,
    data_offset: u64,
    file_len: u64,
    max_chunk_bytes: usize,
}

impl ChunkedWeightReader<File> {
    pub fn open(
        path: impl AsRef<Path>,
        gguf: &GgufFile,
        max_chunk_bytes: usize,
    ) -> Result<Self> {
        let path_buf: PathBuf = path.as_ref().to_path_buf();
        let file = File::open(&path_buf).map_err(|e| {
            TandemError::win32_io(
                "File::open",
                path_buf.display().to_string(),
                0,
                e.raw_os_error().unwrap_or(0) as u32,
                e.to_string(),
            )
        })?;
        Self::from_reader(
            file,
            path_buf.display().to_string(),
            gguf.data_offset,
            gguf.file_len,
            max_chunk_bytes,
        )
    }

    pub fn open_default(path: impl AsRef<Path>, gguf: &GgufFile) -> Result<Self> {
        Self::open(path, gguf, DEFAULT_CHUNK_BYTES)
    }
}

impl<R: Read + Seek> ChunkedWeightReader<R> {
    pub fn from_reader(
        reader: R,
        source_label: impl Into<String>,
        data_offset: u64,
        file_len: u64,
        max_chunk_bytes: usize,
    ) -> Result<Self> {
        if max_chunk_bytes == 0 {
            return Err(TandemError::invalid_input(
                "ChunkedWeightReader::from_reader",
                "max_chunk_bytes must be greater than 0",
            ));
        }
        if data_offset > file_len {
            return Err(TandemError::invalid_input(
                "ChunkedWeightReader::from_reader",
                format!("data_offset {data_offset} exceeds file_len {file_len}"),
            ));
        }
        Ok(Self {
            reader,
            source_label: source_label.into(),
            data_offset,
            file_len,
            max_chunk_bytes,
        })
    }

    pub fn max_chunk_bytes(&self) -> usize {
        self.max_chunk_bytes
    }

    pub fn read_tensor_chunk(
        &mut self,
        tensor: &GgufTensorInfo,
        tensor_byte_offset: usize,
        dst: &mut [u8],
    ) -> Result<usize> {
        if dst.is_empty() {
            return Ok(0);
        }
        if dst.len() > self.max_chunk_bytes {
            return Err(TandemError::invalid_input(
                "ChunkedWeightReader::read_tensor_chunk",
                format!(
                    "destination slice ({} bytes) exceeds max_chunk_bytes ({} bytes)",
                    dst.len(),
                    self.max_chunk_bytes
                ),
            ));
        }
        if tensor_byte_offset > tensor.byte_len {
            return Err(TandemError::invalid_input(
                "ChunkedWeightReader::read_tensor_chunk",
                format!(
                    "offset {tensor_byte_offset} exceeds tensor '{}' length {}",
                    tensor.name, tensor.byte_len
                ),
            ));
        }
        let remaining = tensor.byte_len - tensor_byte_offset;
        if remaining == 0 {
            return Ok(0);
        }
        let to_read = remaining.min(dst.len());
        let abs_offset = self
            .data_offset
            .checked_add(tensor.offset)
            .and_then(|v| v.checked_add(tensor_byte_offset as u64))
            .ok_or_else(|| {
                TandemError::invalid_input(
                    "ChunkedWeightReader::read_tensor_chunk",
                    format!("absolute offset overflow for tensor '{}'", tensor.name),
                )
            })?;
        let abs_end = abs_offset.checked_add(to_read as u64).ok_or_else(|| {
            TandemError::invalid_input(
                "ChunkedWeightReader::read_tensor_chunk",
                format!("absolute end overflow for tensor '{}'", tensor.name),
            )
        })?;
        if abs_end > self.file_len {
            return Err(TandemError::invalid_input(
                "ChunkedWeightReader::read_tensor_chunk",
                format!(
                    "read [{abs_offset}..{abs_end}) exceeds file_len {} for tensor '{}'",
                    self.file_len, tensor.name
                ),
            ));
        }

        self.reader.seek(SeekFrom::Start(abs_offset)).map_err(|e| {
            TandemError::win32_io(
                "Seek",
                self.source_label.clone(),
                abs_offset,
                e.raw_os_error().unwrap_or(0) as u32,
                e.to_string(),
            )
        })?;
        self.reader.read_exact(&mut dst[..to_read]).map_err(|e| {
            TandemError::win32_io(
                "ReadExact",
                self.source_label.clone(),
                abs_offset,
                e.raw_os_error().unwrap_or(0) as u32,
                e.to_string(),
            )
        })?;

        Ok(to_read)
    }

    pub fn stream_tensor<F>(
        &mut self,
        tensor: &GgufTensorInfo,
        staging_buf: &mut [u8],
        mut on_chunk: F,
    ) -> Result<u64>
    where
        F: FnMut(usize, &[u8]) -> Result<()>,
    {
        if staging_buf.is_empty() {
            return Err(TandemError::invalid_input(
                "ChunkedWeightReader::stream_tensor",
                "staging_buf must be non-empty",
            ));
        }
        let step = staging_buf.len().min(self.max_chunk_bytes);
        let mut offset = 0usize;
        while offset < tensor.byte_len {
            let to_read = (tensor.byte_len - offset).min(step);
            let n = self.read_tensor_chunk(tensor, offset, &mut staging_buf[..to_read])?;
            if n == 0 {
                break;
            }
            on_chunk(offset, &staging_buf[..n])?;
            offset += n;
        }
        Ok(offset as u64)
    }
}

fn parse_alignment(metadata: &BTreeMap<String, GgufValue>) -> Result<u64> {
    let Some(val) = metadata.get("general.alignment") else {
        return Ok(DEFAULT_ALIGNMENT);
    };
    let alignment = val.as_u64().ok_or_else(|| {
        TandemError::invalid_input(
            "gguf.alignment",
            "general.alignment must be a non-negative integer",
        )
    })?;
    if alignment == 0 || !alignment.is_power_of_two() || alignment > MAX_ALIGNMENT {
        return Err(TandemError::invalid_input(
            "gguf.alignment",
            format!(
                "invalid general.alignment={alignment} (must be a power of two in 1..={MAX_ALIGNMENT})"
            ),
        ));
    }
    Ok(alignment)
}

fn align_up_u64(value: u64, alignment: u64) -> Option<u64> {
    debug_assert!(alignment.is_power_of_two());
    let mask = alignment - 1;
    value.checked_add(mask).map(|v| v & !mask)
}

fn checked_element_count(dims: &[u64]) -> Result<u64> {
    let mut elems = 1u64;
    for &d in dims {
        elems = elems.checked_mul(d).ok_or_else(|| {
            TandemError::invalid_input(
                "gguf.tensor.dims",
                format!("element count overflow for dims {dims:?}"),
            )
        })?;
    }
    Ok(elems)
}

fn compute_tensor_byte_len(name: &str, dims: &[u64], spec: GgmlTypeSpec) -> Result<usize> {
    let inner_dim = dims[0];
    if inner_dim % spec.block_elements != 0 {
        return Err(TandemError::invalid_input(
            "gguf.tensor.dims",
            format!(
                "tensor '{name}' inner dim {inner_dim} is not divisible by {} block size {}",
                spec.name, spec.block_elements
            ),
        ));
    }
    let blocks_per_row = inner_dim / spec.block_elements;
    let row_bytes = blocks_per_row.checked_mul(spec.block_bytes).ok_or_else(|| {
        TandemError::invalid_input(
            "gguf.tensor.byte_len",
            format!("row byte size overflow for tensor '{name}'"),
        )
    })?;
    let mut total_rows = 1u64;
    for &d in &dims[1..] {
        total_rows = total_rows.checked_mul(d).ok_or_else(|| {
            TandemError::invalid_input(
                "gguf.tensor.byte_len",
                format!("row count overflow for tensor '{name}' dims {dims:?}"),
            )
        })?;
    }
    let total_bytes = row_bytes.checked_mul(total_rows).ok_or_else(|| {
        TandemError::invalid_input(
            "gguf.tensor.byte_len",
            format!("total byte size overflow for tensor '{name}' dims {dims:?}"),
        )
    })?;
    usize::try_from(total_bytes).map_err(|_| {
        TandemError::invalid_input(
            "gguf.tensor.byte_len",
            format!("tensor '{name}' byte length {total_bytes} exceeds usize"),
        )
    })
}

struct CountingReader<'a, R: Read> {
    inner: &'a mut R,
    bytes_read: u64,
    file_len: u64,
    metadata_bytes: u64,
    metadata_cap: u64,
}

/// Host bytes one parsed `GgufValue` occupies, not counting a string's own buffer.
const VALUE_MEMORY_BYTES: u64 = std::mem::size_of::<GgufValue>() as u64;

impl<'a, R: Read> CountingReader<'a, R> {
    fn new(inner: &'a mut R, file_len: u64, metadata_cap: u64) -> Self {
        Self {
            inner,
            bytes_read: 0,
            file_len,
            metadata_bytes: 0,
            metadata_cap,
        }
    }

    /// Accounts for memory a parsed value is about to take, and refuses to go past the cap.
    ///
    /// Charging before each element keeps the running total in step with what is allocated, so
    /// a long array is cut off early instead of being built in full.
    fn charge(&mut self, bytes: u64, context: &'static str) -> Result<()> {
        self.metadata_bytes = self.metadata_bytes.saturating_add(bytes);
        if self.metadata_bytes > self.metadata_cap {
            return Err(TandemError::invalid_input(
                context,
                format!(
                    "parsed metadata needs more than {} bytes of memory, the supported maximum",
                    self.metadata_cap
                ),
            ));
        }
        Ok(())
    }

    fn bytes_read(&self) -> u64 {
        self.bytes_read
    }

    fn remaining(&self) -> u64 {
        self.file_len.saturating_sub(self.bytes_read)
    }

    fn read_exact_bytes(&mut self, buf: &mut [u8], context: &'static str) -> Result<()> {
        if (buf.len() as u64) > self.remaining() {
            return Err(TandemError::invalid_input(
                context,
                format!(
                    "unexpected EOF: need {} bytes at offset {}, only {} bytes remain",
                    buf.len(),
                    self.bytes_read,
                    self.remaining()
                ),
            ));
        }
        self.inner.read_exact(buf).map_err(|e| {
            TandemError::invalid_input(
                context,
                format!("read failed at offset {}: {e}", self.bytes_read),
            )
        })?;
        self.bytes_read += buf.len() as u64;
        Ok(())
    }

    fn read_exact_array<const N: usize>(&mut self, context: &'static str) -> Result<[u8; N]> {
        let mut buf = [0u8; N];
        self.read_exact_bytes(&mut buf, context)?;
        Ok(buf)
    }

    fn read_u8(&mut self, context: &'static str) -> Result<u8> {
        Ok(self.read_exact_array::<1>(context)?[0])
    }

    fn read_i8(&mut self, context: &'static str) -> Result<i8> {
        Ok(i8::from_le_bytes(self.read_exact_array::<1>(context)?))
    }

    fn read_u16(&mut self, context: &'static str) -> Result<u16> {
        Ok(u16::from_le_bytes(self.read_exact_array::<2>(context)?))
    }

    fn read_i16(&mut self, context: &'static str) -> Result<i16> {
        Ok(i16::from_le_bytes(self.read_exact_array::<2>(context)?))
    }

    fn read_u32(&mut self, context: &'static str) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_exact_array::<4>(context)?))
    }

    fn read_i32(&mut self, context: &'static str) -> Result<i32> {
        Ok(i32::from_le_bytes(self.read_exact_array::<4>(context)?))
    }

    fn read_u64(&mut self, context: &'static str) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_exact_array::<8>(context)?))
    }

    fn read_i64(&mut self, context: &'static str) -> Result<i64> {
        Ok(i64::from_le_bytes(self.read_exact_array::<8>(context)?))
    }

    fn read_f32(&mut self, context: &'static str) -> Result<f32> {
        Ok(f32::from_le_bytes(self.read_exact_array::<4>(context)?))
    }

    fn read_f64(&mut self, context: &'static str) -> Result<f64> {
        Ok(f64::from_le_bytes(self.read_exact_array::<8>(context)?))
    }

    fn read_string(&mut self, context: &'static str) -> Result<String> {
        let len = self.read_u64(context)?;
        if len > MAX_STRING_LEN {
            return Err(TandemError::invalid_input(
                context,
                format!("string length {len} exceeds safety cap {MAX_STRING_LEN}"),
            ));
        }
        if len > self.remaining() {
            return Err(TandemError::invalid_input(
                context,
                format!(
                    "string length {len} exceeds remaining file bytes {}",
                    self.remaining()
                ),
            ));
        }
        let len_usize = usize::try_from(len)
            .map_err(|_| TandemError::invalid_input(context, "string length exceeds usize"))?;
        self.charge(len, context)?;
        let mut buf = vec![0u8; len_usize];
        self.read_exact_bytes(&mut buf, context)?;
        String::from_utf8(buf).map_err(|e| {
            TandemError::invalid_input(context, format!("invalid UTF-8 in GGUF string: {e}"))
        })
    }

    fn read_value(&mut self, value_type: u32, depth: usize) -> Result<GgufValue> {
        self.charge(VALUE_MEMORY_BYTES, "gguf.value")?;
        match value_type {
            0 => Ok(GgufValue::U8(self.read_u8("gguf.value.u8")?)),
            1 => Ok(GgufValue::I8(self.read_i8("gguf.value.i8")?)),
            2 => Ok(GgufValue::U16(self.read_u16("gguf.value.u16")?)),
            3 => Ok(GgufValue::I16(self.read_i16("gguf.value.i16")?)),
            4 => Ok(GgufValue::U32(self.read_u32("gguf.value.u32")?)),
            5 => Ok(GgufValue::I32(self.read_i32("gguf.value.i32")?)),
            6 => Ok(GgufValue::F32(self.read_f32("gguf.value.f32")?)),
            7 => {
                let b = self.read_u8("gguf.value.bool")?;
                match b {
                    0 => Ok(GgufValue::Bool(false)),
                    1 => Ok(GgufValue::Bool(true)),
                    _ => Err(TandemError::invalid_input(
                        "gguf.value.bool",
                        format!("invalid boolean byte {b} (expected 0 or 1)"),
                    )),
                }
            }
            8 => Ok(GgufValue::String(self.read_string("gguf.value.string")?)),
            9 => {
                if depth >= MAX_ARRAY_NESTING_DEPTH {
                    return Err(TandemError::invalid_input(
                        "gguf.value.array",
                        format!("array nesting exceeds limit {MAX_ARRAY_NESTING_DEPTH}"),
                    ));
                }
                let elem_type = self.read_u32("gguf.value.array.elem_type")?;
                let min_elem_bytes = min_value_byte_size(elem_type).ok_or_else(|| {
                    TandemError::invalid_input(
                        "gguf.value.array.elem_type",
                        format!("invalid array element type tag {elem_type}"),
                    )
                })?;
                let len = self.read_u64("gguf.value.array.len")?;
                if len > MAX_ARRAY_LEN {
                    return Err(TandemError::invalid_input(
                        "gguf.value.array.len",
                        format!("array length {len} exceeds safety cap {MAX_ARRAY_LEN}"),
                    ));
                }
                let min_total = len.checked_mul(min_elem_bytes).ok_or_else(|| {
                    TandemError::invalid_input(
                        "gguf.value.array.len",
                        "array byte size check overflowed",
                    )
                })?;
                if min_total > self.remaining() {
                    return Err(TandemError::invalid_input(
                        "gguf.value.array.len",
                        format!(
                            "array of {len} elements requires at least {min_total} bytes, only {} remain",
                            self.remaining()
                        ),
                    ));
                }
                let len_usize = usize::try_from(len).map_err(|_| {
                    TandemError::invalid_input("gguf.value.array.len", "array len exceeds usize")
                })?;
                let mut items = Vec::with_capacity(len_usize.min(4096));
                for _ in 0..len_usize {
                    items.push(self.read_value(elem_type, depth + 1)?);
                }
                Ok(GgufValue::Array(items))
            }
            10 => Ok(GgufValue::U64(self.read_u64("gguf.value.u64")?)),
            11 => Ok(GgufValue::I64(self.read_i64("gguf.value.i64")?)),
            12 => Ok(GgufValue::F64(self.read_f64("gguf.value.f64")?)),
            _ => Err(TandemError::invalid_input(
                "gguf.value",
                format!("unknown GGUF value type tag {value_type}"),
            )),
        }
    }
}

fn min_value_byte_size(value_type: u32) -> Option<u64> {
    match value_type {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4 | 5 | 6 => Some(4),
        8 | 10 | 11 | 12 => Some(8),
        9 => Some(12),
        _ => None,
    }
}

#[cfg(test)]
pub(crate) mod test_builder {
    use super::*;

    /// Assembles a GGUF image in memory so tests can build files with exact shapes.
    pub(crate) struct GgufBuilder {
        version: u32,
        kvs: Vec<(String, GgufValue)>,
        tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
        alignment: u64,
    }

    impl GgufBuilder {
        pub(crate) fn new(version: u32) -> Self {
            Self {
                version,
                kvs: Vec::new(),
                tensors: Vec::new(),
                alignment: DEFAULT_ALIGNMENT,
            }
        }

        pub(crate) fn kv(mut self, key: &str, value: GgufValue) -> Self {
            if key == "general.alignment"
                && let Some(a) = value.as_u64()
                && a.is_power_of_two()
            {
                self.alignment = a;
            }
            self.kvs.push((key.to_string(), value));
            self
        }

        pub(crate) fn tensor(mut self, name: &str, dims: Vec<u64>, ggml_type_id: u32, data: Vec<u8>) -> Self {
            self.tensors.push((name.to_string(), dims, ggml_type_id, data));
            self
        }

        pub(crate) fn build(self) -> Vec<u8> {
            let mut buf = Vec::new();
            buf.extend_from_slice(&GGUF_MAGIC);
            buf.extend_from_slice(&self.version.to_le_bytes());
            buf.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
            buf.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());

            for (k, v) in &self.kvs {
                write_str(&mut buf, k);
                write_val(&mut buf, v);
            }

            let mut cur_offset = 0u64;
            let mut offsets = Vec::with_capacity(self.tensors.len());
            for (name, dims, ty, data) in &self.tensors {
                write_str(&mut buf, name);
                buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for &d in dims {
                    buf.extend_from_slice(&d.to_le_bytes());
                }
                buf.extend_from_slice(&ty.to_le_bytes());
                buf.extend_from_slice(&cur_offset.to_le_bytes());
                offsets.push(cur_offset);
                let next = cur_offset + data.len() as u64;
                cur_offset = align_up_u64(next, self.alignment).unwrap();
            }

            let data_start = align_up_u64(buf.len() as u64, self.alignment).unwrap() as usize;
            buf.resize(data_start, 0);

            for ((_, _, _, data), off) in self.tensors.into_iter().zip(offsets) {
                let start = data_start + off as usize;
                let end = start + data.len();
                if buf.len() < end {
                    buf.resize(end, 0);
                }
                buf[start..end].copy_from_slice(&data);
            }
            buf
        }
    }

    pub(crate) fn write_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn value_tag(v: &GgufValue) -> u32 {
        match v {
            GgufValue::U8(_) => 0,
            GgufValue::I8(_) => 1,
            GgufValue::U16(_) => 2,
            GgufValue::I16(_) => 3,
            GgufValue::U32(_) => 4,
            GgufValue::I32(_) => 5,
            GgufValue::F32(_) => 6,
            GgufValue::Bool(_) => 7,
            GgufValue::String(_) => 8,
            GgufValue::Array(_) => 9,
            GgufValue::U64(_) => 10,
            GgufValue::I64(_) => 11,
            GgufValue::F64(_) => 12,
        }
    }

    fn write_val_payload(buf: &mut Vec<u8>, v: &GgufValue) {
        match v {
            GgufValue::U8(x) => buf.push(*x),
            GgufValue::I8(x) => buf.extend_from_slice(&x.to_le_bytes()),
            GgufValue::U16(x) => buf.extend_from_slice(&x.to_le_bytes()),
            GgufValue::I16(x) => buf.extend_from_slice(&x.to_le_bytes()),
            GgufValue::U32(x) => buf.extend_from_slice(&x.to_le_bytes()),
            GgufValue::I32(x) => buf.extend_from_slice(&x.to_le_bytes()),
            GgufValue::F32(x) => buf.extend_from_slice(&x.to_le_bytes()),
            GgufValue::Bool(x) => buf.push(u8::from(*x)),
            GgufValue::String(s) => write_str(buf, s),
            GgufValue::Array(items) => {
                let elem_tag = items.first().map(value_tag).unwrap_or(4);
                buf.extend_from_slice(&elem_tag.to_le_bytes());
                buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
                for item in items {
                    write_val_payload(buf, item);
                }
            }
            GgufValue::U64(x) => buf.extend_from_slice(&x.to_le_bytes()),
            GgufValue::I64(x) => buf.extend_from_slice(&x.to_le_bytes()),
            GgufValue::F64(x) => buf.extend_from_slice(&x.to_le_bytes()),
        }
    }

    fn write_val(buf: &mut Vec<u8>, v: &GgufValue) {
        buf.extend_from_slice(&value_tag(v).to_le_bytes());
        write_val_payload(buf, v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::test_builder::{GgufBuilder, write_str};

    #[test]
    fn parses_valid_gguf_v3_all_value_types_and_summary() {
        let q4k_bytes = vec![0xABu8; 144 * 2]; // [256, 2] Q4_K -> 288 bytes
        let f16_bytes = vec![0x3Cu8; 32 * 2]; // [32] F16 -> 64 bytes
        let raw = GgufBuilder::new(3)
            .kv("general.architecture", GgufValue::String("gemma4".into()))
            .kv("general.name", GgufValue::String("Gemma-4-E2B-it".into()))
            .kv("general.alignment", GgufValue::U32(64))
            .kv("gemma4.block_count", GgufValue::U32(18))
            .kv("gemma4.embedding_length", GgufValue::U32(2048))
            .kv("gemma4.feed_forward_length", GgufValue::U32(8192))
            .kv("gemma4.attention.head_count", GgufValue::U32(8))
            .kv("gemma4.attention.head_count_kv", GgufValue::U32(4))
            .kv("gemma4.attention.key_length", GgufValue::U32(256))
            .kv("gemma4.context_length", GgufValue::U32(8192))
            .kv("gemma4.rope.freq_base", GgufValue::F32(1_000_000.0))
            .kv("gemma4.attention.layer_norm_rms_epsilon", GgufValue::F32(1e-6))
            .kv("gemma4.attn_logit_softcapping", GgufValue::F32(50.0))
            .kv("test.u8", GgufValue::U8(7))
            .kv("test.i8", GgufValue::I8(-5))
            .kv("test.u16", GgufValue::U16(500))
            .kv("test.i16", GgufValue::I16(-500))
            .kv("test.i32", GgufValue::I32(-42))
            .kv("test.u64", GgufValue::U64(1_000_000_000_000))
            .kv("test.i64", GgufValue::I64(-1_000_000_000_000))
            .kv("test.f64", GgufValue::F64(3.25))
            .kv("test.bool", GgufValue::Bool(true))
            .kv(
                "tokenizer.ggml.tokens",
                GgufValue::Array(vec![
                    GgufValue::String("<bos>".into()),
                    GgufValue::String("hello".into()),
                ]),
            )
            .kv("tokenizer.ggml.model", GgufValue::String("llama".into()))
            .tensor("blk.0.attn_q.weight", vec![256, 2], 12, q4k_bytes.clone())
            .tensor("blk.0.attn_norm.weight", vec![32], 1, f16_bytes.clone())
            .build();

        let gguf = GgufFile::from_bytes(&raw).expect("valid GGUF v3 should parse");
        assert_eq!(gguf.version, 3);
        assert_eq!(gguf.alignment, 64);
        assert_eq!(gguf.data_offset % 64, 0);
        assert_eq!(gguf.tensors.len(), 2);
        assert_eq!(gguf.tensor("blk.0.attn_q.weight").unwrap().dtype, Some(DType::Q4K));
        assert_eq!(gguf.tensor("blk.0.attn_q.weight").unwrap().byte_len, 288);
        assert_eq!(gguf.tensor("blk.0.attn_norm.weight").unwrap().dtype, Some(DType::F16));
        assert_eq!(gguf.tensor("blk.0.attn_norm.weight").unwrap().byte_len, 64);
        gguf.validate_required_arch_keys().unwrap();
        gguf.validate_supported_tensors().unwrap();

        let summary = gguf.summarize();
        assert_eq!(summary.architecture, "gemma4");
        assert_eq!(summary.num_layers, Some(18));
        assert_eq!(summary.head_dim, Some(256));
        assert_eq!(summary.vocab_size, Some(2));
        assert_eq!(summary.attn_logit_softcap, Some(50.0));
        assert_eq!(summary.total_weight_bytes, 352);
        assert!(summary.unsupported_types.is_empty());
        assert_eq!(summary.tensor_type_histogram["Q4_K"].count, 1);
        assert_eq!(summary.tensor_type_histogram["F16"].count, 1);
        assert!(summary.format_report().contains("gemma4"));
    }

    #[test]
    fn inspects_unsupported_iq4_xs_and_rejects_on_load_validation() {
        let iq4_xs_bytes = vec![0x11u8; 136]; // [256] IQ4_XS -> 136 bytes
        let raw = GgufBuilder::new(3)
            .kv("general.architecture", GgufValue::String("gemma4".into()))
            .tensor("blk.0.ffn_down.weight", vec![256], 23, iq4_xs_bytes)
            .build();

        let gguf = GgufFile::from_bytes(&raw).expect("inspection must succeed on IQ4_XS");
        let t = gguf.tensor("blk.0.ffn_down.weight").unwrap();
        assert_eq!(t.ggml_type_id, 23);
        assert_eq!(t.dtype, None);
        assert_eq!(t.byte_len, 136);

        let summary = gguf.summarize();
        assert_eq!(summary.unsupported_types, vec!["IQ4_XS".to_string()]);
        assert_eq!(summary.tensor_type_histogram["IQ4_XS"].supported, false);

        let err = gguf.validate_supported_tensors().unwrap_err();
        assert!(err.to_string().contains("IQ4_XS"));
    }

    #[test]
    fn rejects_corrupt_magic_version_and_unbounded_counts() {
        let mut bad_magic = vec![0u8; 32];
        bad_magic[0..4].copy_from_slice(b"NOPE");
        assert!(GgufFile::from_bytes(&bad_magic).is_err());

        let mut bad_version = Vec::new();
        bad_version.extend_from_slice(&GGUF_MAGIC);
        bad_version.extend_from_slice(&1u32.to_le_bytes());
        bad_version.extend_from_slice(&0u64.to_le_bytes());
        bad_version.extend_from_slice(&0u64.to_le_bytes());
        assert!(GgufFile::from_bytes(&bad_version).is_err());

        let mut huge_kv = Vec::new();
        huge_kv.extend_from_slice(&GGUF_MAGIC);
        huge_kv.extend_from_slice(&3u32.to_le_bytes());
        huge_kv.extend_from_slice(&0u64.to_le_bytes());
        huge_kv.extend_from_slice(&(MAX_METADATA_KV_COUNT + 1).to_le_bytes());
        assert!(GgufFile::from_bytes(&huge_kv).is_err());

        let mut huge_tensors = Vec::new();
        huge_tensors.extend_from_slice(&GGUF_MAGIC);
        huge_tensors.extend_from_slice(&3u32.to_le_bytes());
        huge_tensors.extend_from_slice(&(MAX_TENSOR_COUNT + 1).to_le_bytes());
        huge_tensors.extend_from_slice(&0u64.to_le_bytes());
        assert!(GgufFile::from_bytes(&huge_tensors).is_err());
    }

    #[test]
    fn rejects_bad_alignment_truncated_tensor_and_dim_overflow() {
        let bad_align = GgufBuilder::new(3)
            .kv("general.alignment", GgufValue::U32(48))
            .build();
        assert!(GgufFile::from_bytes(&bad_align).is_err());

        let mut truncated = GgufBuilder::new(3)
            .tensor("w", vec![32], 0, vec![0u8; 128])
            .build();
        truncated.pop();
        assert!(GgufFile::from_bytes(&truncated).is_err());

        let bad_q4k_dim = GgufBuilder::new(3)
            .tensor("w", vec![100], 12, vec![0u8; 144])
            .build();
        assert!(GgufFile::from_bytes(&bad_q4k_dim).is_err());

        let overflow_dims = GgufBuilder::new(3)
            .tensor("w", vec![u64::MAX / 2, 16], 0, vec![])
            .build();
        assert!(GgufFile::from_bytes(&overflow_dims).is_err());

        let dup_kv = GgufBuilder::new(3)
            .kv("general.architecture", GgufValue::String("llama".into()))
            .kv("general.architecture", GgufValue::String("qwen2".into()))
            .build();
        assert!(GgufFile::from_bytes(&dup_kv).is_err());

        let dup_tensor = GgufBuilder::new(3)
            .tensor("w", vec![32], 0, vec![0u8; 128])
            .tensor("w", vec![32], 0, vec![0u8; 128])
            .build();
        assert!(GgufFile::from_bytes(&dup_tensor).is_err());

        // Corrupt bool byte (2 instead of 0/1) must be rejected.
        let mut bad_bool = Vec::new();
        bad_bool.extend_from_slice(&GGUF_MAGIC);
        bad_bool.extend_from_slice(&3u32.to_le_bytes());
        bad_bool.extend_from_slice(&0u64.to_le_bytes());
        bad_bool.extend_from_slice(&1u64.to_le_bytes());
        write_str(&mut bad_bool, "flag");
        bad_bool.extend_from_slice(&7u32.to_le_bytes()); // Bool tag
        bad_bool.push(2u8); // invalid bool byte
        assert!(GgufFile::from_bytes(&bad_bool).is_err());
    }

    #[test]
    fn chunked_weight_reader_streams_in_bounded_chunks() {
        let payload: Vec<u8> = (0..1024usize).map(|i| (i * 13 % 251) as u8).collect();
        let raw = GgufBuilder::new(3)
            .tensor("weights", vec![256], 0, payload.clone()) // 256 * 4 = 1024 bytes
            .build();
        let gguf = GgufFile::from_bytes(&raw).unwrap();
        let tensor = gguf.tensor("weights").unwrap().clone();

        let cursor = Cursor::new(raw);
        let mut reader = ChunkedWeightReader::from_reader(
            cursor,
            "in-memory",
            gguf.data_offset,
            gguf.file_len,
            128,
        )
        .unwrap();

        let mut oversize = vec![0u8; 256];
        assert!(reader.read_tensor_chunk(&tensor, 0, &mut oversize).is_err());

        let mut staging = vec![0u8; 128];
        let mut reconstructed = Vec::new();
        let mut chunk_count = 0usize;
        let total = reader
            .stream_tensor(&tensor, &mut staging, |off, chunk| {
                assert_eq!(off, reconstructed.len());
                assert!(chunk.len() <= 128);
                reconstructed.extend_from_slice(chunk);
                chunk_count += 1;
                Ok(())
            })
            .unwrap();

        assert_eq!(total, 1024);
        assert_eq!(chunk_count, 8);
        assert_eq!(reconstructed, payload);
    }

    #[test]
    fn a_huge_array_is_refused_instead_of_allocating_32_bytes_an_element() {
        // 40,000 one-byte elements parse into about 1.2 MB of GgufValue, 32x the file bytes.
        let big: Vec<GgufValue> = (0..40_000u32).map(|i| GgufValue::U8(i as u8)).collect();
        let raw = GgufBuilder::new(3)
            .kv("general.architecture", GgufValue::String("llama".into()))
            .kv("test.blob", GgufValue::Array(big))
            .build();

        // The default cap is far above this, so the file parses.
        let gguf = GgufFile::from_bytes(&raw).expect("40k elements fit the default cap");
        assert_eq!(gguf.get_metadata("test.blob").unwrap().as_array().unwrap().len(), 40_000);

        // Under a 64 KiB cap the same file is refused, and the error says why.
        let err = GgufFile::from_bytes_with_metadata_cap(&raw, 64 * 1024)
            .expect_err("a 64 KiB metadata cap must refuse a 1.2 MB array");
        assert!(err.to_string().contains("bytes of memory"), "{err}");
    }

    #[test]
    fn the_metadata_cap_counts_string_bytes_as_well_as_value_slots() {
        let raw = GgufBuilder::new(3)
            .kv("general.architecture", GgufValue::String("llama".into()))
            .kv("test.text", GgufValue::String("x".repeat(100_000)))
            .build();

        GgufFile::from_bytes(&raw).expect("a 100 KB string fits the default cap");
        let err = GgufFile::from_bytes_with_metadata_cap(&raw, 8 * 1024)
            .expect_err("an 8 KiB cap must refuse a 100 KB string");
        assert!(err.to_string().contains("bytes of memory"), "{err}");
    }
}
