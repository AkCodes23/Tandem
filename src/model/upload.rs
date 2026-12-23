use std::path::{Path, PathBuf};

use crate::cuda::CudaContext;
use crate::error::{Result, TandemError};
use crate::gguf::{GgufFile, GgufTensorInfo};
use crate::io::FileSpan;
use crate::memory::VramArena;
use crate::model::weight_copy::{Destination, LOAD_SLOT_BYTES, WeightCopy, copy_weights};
use crate::ops::packed::GROUP_OUTS;
use crate::ops::{PackedOps, PackedWeight, packed_weight_bytes};
use crate::tensor::{DType, TensorView};

const CONTEXT: &str = "WeightUploader";

#[derive(Debug, Clone, Copy)]
pub enum MatrixWeight {
    Dense(TensorView),
    Packed(PackedWeight),
}

#[derive(Debug, Clone)]
pub struct StackedWeight {
    pub parts: Vec<StackedPart>,
    pub out_dim: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct StackedPart {
    pub first_out: usize,
    pub weight: MatrixWeight,
}

impl StackedWeight {
    pub fn weights(&self) -> impl Iterator<Item = &MatrixWeight> + Clone {
        self.parts.iter().map(|part| &part.weight)
    }
}

type PackedDims = (DType, usize, usize);

pub(super) fn is_packed(dtype: DType) -> bool {
    matches!(dtype, DType::Q4K | DType::Q5_0 | DType::Q6K | DType::Q8_0)
}

pub(super) fn joins(above: Option<PackedDims>, below: Option<PackedDims>) -> bool {
    match (above, below) {
        (Some((dtype, out_dim, in_dim)), Some((next_dtype, _, next_in_dim))) => {
            dtype == next_dtype && in_dim == next_in_dim && out_dim % GROUP_OUTS == 0
        }
        _ => false,
    }
}

pub(super) fn gpu_tensor_bytes(info: &GgufTensorInfo) -> Result<usize> {
    match packed_dims(info)? {
        Some((dtype, out_dim, in_dim)) => packed_weight_bytes(dtype, out_dim, in_dim),
        None => Ok(info.byte_len),
    }
}

fn packed_dims(info: &GgufTensorInfo) -> Result<Option<PackedDims>> {
    let (Some(dtype), &[in_dim, out_dim]) = (info.dtype, info.dims.as_slice()) else {
        return Ok(None);
    };
    if !is_packed(dtype) {
        return Ok(None);
    }
    let narrow = |dim: u64| {
        usize::try_from(dim)
            .map_err(|_| TandemError::invalid_input(CONTEXT, format!("'{}' is too large", info.name)))
    };
    Ok(Some((dtype, narrow(out_dim)?, narrow(in_dim)?)))
}

pub(super) fn open_model(ctx: &CudaContext, path: &Path) -> Result<(GgufFile, PackedOps)> {
    std::thread::scope(|scope| {
        let gguf = scope.spawn(|| GgufFile::open(path));
        let packer = PackedOps::new(ctx);
        let gguf = gguf.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))?;
        Ok((gguf, packer?))
    })
}

pub(super) struct WeightUploader<'a> {
    ctx: &'a CudaContext,
    packer: PackedOps,
    gguf: &'a GgufFile,
    arena: &'a mut VramArena,
    path: PathBuf,
    pinned_bytes: usize,
    copies: Vec<WeightCopy>,
}

impl<'a> WeightUploader<'a> {
    pub fn new(
        ctx: &'a CudaContext,
        packer: PackedOps,
        gguf: &'a GgufFile,
        arena: &'a mut VramArena,
        path: &Path,
        pinned_bytes: usize,
    ) -> Self {
        Self { ctx, packer, gguf, arena, path: path.to_path_buf(), pinned_bytes, copies: Vec::new() }
    }

    pub fn finish_during<T: Send>(self, other_work: impl FnOnce() -> Result<T> + Send) -> Result<(u64, T)> {
        std::thread::scope(|scope| {
            let other = scope.spawn(other_work);
            let loaded =
                copy_weights(self.ctx, &self.packer, self.arena, &self.path, self.copies, self.pinned_bytes)?;
            let other = other.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))?;
            Ok((loaded, other))
        })
    }

    pub fn vector(&mut self, name: &str) -> Result<TensorView> {
        let info = self.info(name)?;
        self.dense(info, &info.dims)
    }

    pub fn optional_vector(&mut self, name: &str) -> Result<Option<TensorView>> {
        self.gguf.tensor(name).is_some().then(|| self.vector(name)).transpose()
    }

    pub fn matrix(&mut self, name: &str) -> Result<MatrixWeight> {
        let info = self.info(name)?;
        match packed_dims(info)? {
            Some(_) => self.packed(&[info]).map(MatrixWeight::Packed),
            None => {
                let row_major: Vec<u64> = info.dims.iter().rev().copied().collect();
                self.dense(info, &row_major).map(MatrixWeight::Dense)
            }
        }
    }

    pub fn stack(&mut self, names: &[String]) -> Result<StackedWeight> {
        let infos = names.iter().map(|name| self.info(name)).collect::<Result<Vec<_>>>()?;
        let mut parts = Vec::new();
        let mut out_dim = 0usize;
        for run in infos.chunk_by(|a, b| joins(packed_dims(a).ok().flatten(), packed_dims(b).ok().flatten())) {
            let weight = match run {
                [only] => self.matrix(&only.name)?,
                run => MatrixWeight::Packed(self.packed(run)?),
            };
            parts.push(StackedPart { first_out: out_dim, weight });
            out_dim += run.iter().map(|info| info.dims[1] as usize).sum::<usize>();
        }
        Ok(StackedWeight { parts, out_dim })
    }

    pub fn optional_vector_stack(&mut self, names: &[String]) -> Result<Option<TensorView>> {
        let infos: Vec<&GgufTensorInfo> = names.iter().filter_map(|name| self.gguf.tensor(name)).collect();
        if infos.is_empty() {
            return Ok(None);
        }
        if infos.len() != names.len() || infos.iter().any(|info| info.dtype != Some(DType::F32)) {
            return Err(TandemError::invalid_input(
                CONTEXT,
                format!("expected all or none of {names:?}, each stored as F32"),
            ));
        }
        let slice = self.arena.alloc_weights(infos.iter().map(|info| info.byte_len).sum())?;
        let mut offset = slice.byte_offset;
        for info in &infos {
            self.stage_all(info, offset)?;
            offset += info.byte_len;
        }
        let values = infos.iter().map(|info| info.dims[0]).sum();
        TensorView::contiguous(
            slice.ptr.as_raw(),
            DType::F32,
            self.arena.device(),
            &[values],
            slice.byte_offset,
            self.arena.total_bytes(),
        )
        .map(Some)
    }

    fn info(&self, name: &str) -> Result<&'a GgufTensorInfo> {
        self.gguf.tensor(name).ok_or_else(|| {
            TandemError::invalid_input(CONTEXT, format!("missing required tensor '{name}'"))
        })
    }

    fn dense(&mut self, info: &GgufTensorInfo, dims: &[u64]) -> Result<TensorView> {
        let dtype = info.dtype.ok_or_else(|| {
            TandemError::invalid_input(
                CONTEXT,
                format!("tensor '{}' has unsupported dtype {}", info.name, info.type_name()),
            )
        })?;
        let slice = self.arena.alloc_weights(info.byte_len)?;
        self.stage_all(info, slice.byte_offset)?;
        TensorView::contiguous(
            slice.ptr.as_raw(),
            dtype,
            self.arena.device(),
            dims,
            slice.byte_offset,
            self.arena.total_bytes(),
        )
    }

    fn stage_all(&mut self, info: &GgufTensorInfo, arena_offset: usize) -> Result<()> {
        let step = LOAD_SLOT_BYTES;
        for offset in (0..info.byte_len).step_by(step) {
            let len = step.min(info.byte_len - offset);
            self.stage(info, offset, len, Destination::Arena(arena_offset + offset))?;
        }
        Ok(())
    }

    fn packed(&mut self, stack: &[&GgufTensorInfo]) -> Result<PackedWeight> {
        let dims = stack
            .iter()
            .map(|info| {
                packed_dims(info)?.ok_or_else(|| {
                    TandemError::invalid_input(CONTEXT, format!("'{}' cannot be packed", info.name))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let (dtype, _, in_dim) = dims[0];
        let out_dim = dims.iter().map(|&(_, out_dim, _)| out_dim).sum();
        let slice = self.arena.alloc_weights(packed_weight_bytes(dtype, out_dim, in_dim)?)?;
        let mut offset = 0usize;
        for (info, &(dtype, out_dim, in_dim)) in stack.iter().zip(&dims) {
            let weight = PackedWeight::new(slice.ptr.byte_add(offset), dtype, out_dim, in_dim)?;
            self.pack_into(&weight, info, out_dim)?;
            offset += packed_weight_bytes(dtype, out_dim, in_dim)?;
        }
        PackedWeight::new(slice.ptr, dtype, out_dim, in_dim)
    }

    fn pack_into(&mut self, weight: &PackedWeight, info: &GgufTensorInfo, out_dim: usize) -> Result<()> {
        let row_bytes = info.byte_len / out_dim;
        let staged_bytes = LOAD_SLOT_BYTES.min(self.arena.scratch_region().byte_len);
        let rows_per_chunk = staged_bytes / row_bytes / GROUP_OUTS * GROUP_OUTS;
        if rows_per_chunk == 0 {
            return Err(TandemError::invalid_input(
                CONTEXT,
                format!("{GROUP_OUTS} rows of '{}' do not fit {staged_bytes} staging bytes", info.name),
            ));
        }
        for first_row in (0..out_dim).step_by(rows_per_chunk) {
            let rows = rows_per_chunk.min(out_dim - first_row);
            let destination = Destination::Packed { weight: *weight, first_row, rows };
            self.stage(info, first_row * row_bytes, rows * row_bytes, destination)?;
        }
        Ok(())
    }

    fn stage(&mut self, info: &GgufTensorInfo, offset: usize, len: usize, destination: Destination) -> Result<()> {
        let start = self.gguf.data_offset.checked_add(info.offset).and_then(|at| at.checked_add(offset as u64));
        let start = start.ok_or_else(|| {
            TandemError::invalid_input(CONTEXT, format!("file offset of '{}' overflows", info.name))
        })?;
        self.copies.push(WeightCopy { span: FileSpan { offset: start, len }, destination });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::DeviceOrdinal;
    use crate::gguf::test_builder::GgufBuilder;
    use crate::memory::{
        DEFAULT_ENGINE_VRAM_CEILING_BYTES, DEFAULT_WDDM_RESERVE_BYTES, GPU_ALIGNMENT_BYTES, VramBudget, align_up,
    };

    const PINNED_BYTES: usize = 32 * 1024 * 1024;

    struct Sample {
        name: &'static str,
        dims: &'static [u64],
        type_id: u32,
        bytes: usize,
    }

    const SAMPLES: [Sample; 9] = [
        Sample { name: "down", dims: &[4096, 5001], type_id: 12, bytes: 5001 * 16 * 144 },
        Sample { name: "norm", dims: &[2048], type_id: 0, bytes: 8192 },
        Sample { name: "q", dims: &[2048, 2048], type_id: 12, bytes: 2048 * 8 * 144 },
        Sample { name: "k", dims: &[2048, 256], type_id: 12, bytes: 256 * 8 * 144 },
        Sample { name: "v", dims: &[2048, 256], type_id: 14, bytes: 256 * 8 * 210 },
        Sample { name: "q.bias", dims: &[2048], type_id: 0, bytes: 8192 },
        Sample { name: "k.bias", dims: &[256], type_id: 0, bytes: 1024 },
        Sample { name: "embd", dims: &[1024, 9000], type_id: 1, bytes: 9000 * 2048 },
        Sample { name: "out", dims: &[2048, 3000], type_id: 8, bytes: 3000 * 64 * 34 },
    ];

    struct ModelFile {
        path: PathBuf,
        image: Vec<u8>,
        gguf: GgufFile,
    }

    impl ModelFile {
        fn write(name: &str) -> Self {
            let mut state = 0x1234_5678_9ABC_DEF1u64;
            let mut noise = |len: usize| -> Vec<u8> {
                let next = || {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    state.to_le_bytes()
                };
                std::iter::repeat_with(next).flatten().take(len).collect()
            };
            let builder = SAMPLES.iter().fold(GgufBuilder::new(3), |builder, sample| {
                builder.tensor(sample.name, sample.dims.to_vec(), sample.type_id, noise(sample.bytes))
            });
            let image = builder.build();
            let path = std::env::temp_dir().join(format!("tandem_upload_{name}_{}.gguf", std::process::id()));
            std::fs::write(&path, &image).expect("write the model file");
            let gguf = GgufFile::from_bytes(&image).expect("parse the model file");
            Self { path, image, gguf }
        }

        fn bytes(&self, name: &str) -> &[u8] {
            let info = self.gguf.tensor(name).expect("tensor");
            let start = (self.gguf.data_offset + info.offset) as usize;
            &self.image[start..start + info.byte_len]
        }
    }

    impl Drop for ModelFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    fn arena_for(ctx: &CudaContext, file: &ModelFile) -> VramArena {
        let sizes = file.gguf.tensors.iter().map(|info| {
            align_up(gpu_tensor_bytes(info).expect("tensor bytes"), GPU_ALIGNMENT_BYTES).expect("aligned size")
        });
        let weights = sizes.sum::<usize>() + SAMPLES.len() * GPU_ALIGNMENT_BYTES;
        let budget = VramBudget::query(ctx, DEFAULT_ENGINE_VRAM_CEILING_BYTES, DEFAULT_WDDM_RESERVE_BYTES);
        VramArena::new(ctx, &budget.expect("budget"), weights, 0, LOAD_SLOT_BYTES).expect("arena")
    }

    fn read_back(ctx: &CudaContext, arena: &VramArena, address: u64, len: usize) -> Vec<u8> {
        let mut bytes = vec![0u8; len];
        let offset = (address - arena.base_ptr().as_raw()) as usize;
        arena.copy_to_host_at(ctx, offset, &mut bytes).expect("read back");
        bytes
    }

    fn packed_in_one_call(ctx: &CudaContext, file: &ModelFile, names: &[&str]) -> Vec<u8> {
        let (packer, stream) = (PackedOps::new(ctx).expect("packer"), ctx.create_stream().expect("stream"));
        let pack = |name: &&str| {
            let info = file.gguf.tensor(name).expect("tensor");
            let (dtype, out_dim, in_dim) = packed_dims(info).expect("dims").expect("packed type");
            let mut source = ctx.alloc(info.byte_len).expect("source");
            source.copy_from_host(file.bytes(name)).expect("upload");
            let target = ctx.alloc(gpu_tensor_bytes(info).expect("bytes")).expect("target");
            let weight = PackedWeight::new(target.ptr(), dtype, out_dim, in_dim).expect("weight");
            packer.pack_rows(&stream, source.ptr(), &weight, 0, out_dim).expect("pack");
            stream.synchronize().expect("synchronize");
            let mut bytes = vec![0u8; target.len_bytes()];
            target.copy_to_host(&mut bytes).expect("read back");
            bytes
        };
        names.iter().flat_map(pack).collect()
    }

    #[test]
    fn uploaded_weights_equal_the_file_bytes_and_a_single_pack_call() {
        let _gpu_guard = crate::cuda::lock_gpu_for_tests();
        let ctx = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context must initialize");
        let file = ModelFile::write("identical");
        let mut arena = arena_for(&ctx, &file);
        let packer = PackedOps::new(&ctx).expect("packing kernels");
        let mut uploader = WeightUploader::new(&ctx, packer, &file.gguf, &mut arena, &file.path, PINNED_BYTES);

        for name in ["out", "down"] {
            assert!(matches!(uploader.matrix(name).expect(name), MatrixWeight::Packed(_)));
        }
        let stack = uploader.stack(&["q", "k", "v"].map(String::from)).expect("stack");
        let norm = uploader.vector("norm").expect("norm");
        let bias = uploader.optional_vector_stack(&["q.bias", "k.bias"].map(String::from)).expect("bias");
        let MatrixWeight::Dense(embd) = uploader.matrix("embd").expect("embd") else {
            panic!("expected a dense weight");
        };
        let (loaded, other) = uploader.finish_during(|| Ok(7)).expect("finish");

        assert_eq!(other, 7);
        assert_eq!(loaded, SAMPLES.iter().map(|sample| sample.bytes as u64).sum::<u64>());
        assert_eq!(stack.parts.len(), 2, "q and k share a type and v does not");
        let packed_regions = [vec!["out"], vec!["down"], vec!["q", "k"], vec!["v"]];
        let mut address = arena.base_ptr().as_raw();
        for names in packed_regions {
            let expected = packed_in_one_call(&ctx, &file, &names);
            assert!(read_back(&ctx, &arena, address, expected.len()) == expected, "{names:?} differs");
            address += align_up(expected.len(), GPU_ALIGNMENT_BYTES).expect("aligned size") as u64;
        }
        assert_eq!(norm.ptr, address, "packed weights fill the arena in request order");
        let bias = bias.expect("bias tensors exist");
        for (view, names) in [(norm, vec!["norm"]), (bias, vec!["q.bias", "k.bias"]), (embd, vec!["embd"])] {
            let expected: Vec<u8> = names.iter().flat_map(|name| file.bytes(name).to_vec()).collect();
            assert!(read_back(&ctx, &arena, view.ptr, expected.len()) == expected, "{names:?} differs");
        }
    }

    #[test]
    fn a_model_file_cut_short_fails_to_load() {
        let _gpu_guard = crate::cuda::lock_gpu_for_tests();
        let ctx = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context must initialize");
        let file = ModelFile::write("short");
        std::fs::write(&file.path, &file.image[..file.image.len() - 100_000]).expect("cut the file");
        let mut arena = arena_for(&ctx, &file);
        let packer = PackedOps::new(&ctx).expect("packing kernels");
        let mut uploader = WeightUploader::new(&ctx, packer, &file.gguf, &mut arena, &file.path, PINNED_BYTES);
        for name in ["down", "out", "embd"] {
            uploader.matrix(name).expect("plan the copy");
        }

        assert!(uploader.finish_during(|| Ok(())).is_err());
    }
}
