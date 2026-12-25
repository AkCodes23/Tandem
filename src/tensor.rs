use std::fmt;

use crate::cuda::DevicePtr;
use crate::error::{Result, TandemError};

pub const GPU_ALIGNMENT_BYTES: usize = 256;
pub const MAX_TENSOR_RANK: usize = 4;

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    F32 = 0,
    F16 = 1,
    BF16 = 2,
    Q4_0 = 3,
    Q8_0 = 4,
    Q8_1 = 5,
    Q2K = 6,
    Q3K = 7,
    Q4K = 8,
    Q6K = 9,
    Q5_0 = 10,
}

impl DType {
    pub const fn block_elements(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q5_0 | Self::Q8_0 | Self::Q8_1 => 32,
            Self::Q2K | Self::Q3K | Self::Q4K | Self::Q6K => 256,
        }
    }

    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => 18,
            Self::Q5_0 => 22,
            Self::Q8_0 => 34,
            Self::Q8_1 => 36,
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::Q4K => 144,
            Self::Q6K => 210,
        }
    }

    pub const fn is_quantized(self) -> bool {
        self.block_elements() > 1
    }

    pub const fn ggml_type_id(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q5_0 => 6,
            Self::Q8_0 => 8,
            Self::Q8_1 => 9,
            Self::Q2K => 10,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q6K => 14,
            Self::BF16 => 30,
        }
    }

    pub fn from_ggml_type_id(id: u32) -> Option<Self> {
        match id {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q4_0),
            6 => Some(Self::Q5_0),
            8 => Some(Self::Q8_0),
            9 => Some(Self::Q8_1),
            10 => Some(Self::Q2K),
            11 => Some(Self::Q3K),
            12 => Some(Self::Q4K),
            14 => Some(Self::Q6K),
            30 => Some(Self::BF16),
            _ => None,
        }
    }

    pub fn byte_size_for_elements(self, num_elements: usize) -> Result<usize> {
        let block_elems = self.block_elements();
        if !num_elements.is_multiple_of(block_elems) {
            return Err(TandemError::invalid_input(
                "DType::byte_size_for_elements",
                format!(
                    "element count {num_elements} is not a multiple of {self} block size {block_elems}"
                ),
            ));
        }
        let num_blocks = num_elements / block_elems;
        num_blocks.checked_mul(self.block_bytes()).ok_or_else(|| {
            TandemError::invalid_input(
                "DType::byte_size_for_elements",
                format!("byte size overflow for {num_elements} elements of {self}"),
            )
        })
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::Q4_0 => "Q4_0",
            Self::Q5_0 => "Q5_0",
            Self::Q8_0 => "Q8_0",
            Self::Q8_1 => "Q8_1",
            Self::Q2K => "Q2_K",
            Self::Q3K => "Q3_K",
            Self::Q4K => "Q4_K",
            Self::Q6K => "Q6_K",
        };
        f.write_str(name)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Device {
    Cpu,
    Cuda(u32),
}

impl Device {
    pub const fn is_cpu(self) -> bool {
        matches!(self, Self::Cpu)
    }

    pub const fn is_cuda(self) -> bool {
        matches!(self, Self::Cuda(_))
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cpu => f.write_str("cpu"),
            Self::Cuda(ordinal) => write!(f, "cuda:{ordinal}"),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TensorView {
    pub ptr: u64,
    pub dtype: DType,
    pub device: Device,
    pub rank: u8,
    pub shape: [u64; 4],
    pub strides: [u64; 4],
    pub byte_offset: usize,
    pub byte_len: usize,
    pub alignment: usize,
}

impl TensorView {
    /// Creates a validated row-major contiguous `TensorView`.
    ///
    /// `ptr` is the effective address of element 0 (for an allocation sub-slice,
    /// `base_ptr + byte_offset`), while `byte_offset` records its offset inside the
    /// owning allocation of size `alloc_capacity`.
    pub fn contiguous(
        ptr: u64,
        dtype: DType,
        device: Device,
        dims: &[u64],
        byte_offset: usize,
        alloc_capacity: usize,
    ) -> Result<Self> {
        if ptr == 0 {
            return Err(TandemError::invalid_input(
                "TensorView::contiguous",
                "tensor pointer cannot be null",
            ));
        }
        if dims.is_empty() || dims.len() > MAX_TENSOR_RANK {
            return Err(TandemError::invalid_input(
                "TensorView::contiguous",
                format!("tensor rank must be in 1..={MAX_TENSOR_RANK}, got {}", dims.len()),
            ));
        }

        let rank = dims.len();
        let mut shape = [0u64; MAX_TENSOR_RANK];
        let mut total_u64: u64 = 1;
        for (idx, &dim) in dims.iter().enumerate() {
            if dim == 0 {
                return Err(TandemError::invalid_input(
                    "TensorView::contiguous",
                    format!("dimension {idx} must be greater than 0"),
                ));
            }
            total_u64 = total_u64.checked_mul(dim).ok_or_else(|| {
                TandemError::invalid_input(
                    "TensorView::contiguous",
                    format!("element count overflow for shape {dims:?}"),
                )
            })?;
            shape[idx] = dim;
        }

        let num_elements = usize::try_from(total_u64).map_err(|_| {
            TandemError::invalid_input(
                "TensorView::contiguous",
                format!("element count {total_u64} exceeds usize::MAX"),
            )
        })?;
        let byte_len = dtype.byte_size_for_elements(num_elements)?;

        let end_offset = byte_offset.checked_add(byte_len).ok_or_else(|| {
            TandemError::invalid_input(
                "TensorView::contiguous",
                format!("byte_offset ({byte_offset}) + byte_len ({byte_len}) overflowed"),
            )
        })?;
        if end_offset > alloc_capacity {
            return Err(TandemError::invalid_input(
                "TensorView::contiguous",
                format!(
                    "tensor range [{byte_offset}, {end_offset}) exceeds allocation capacity {alloc_capacity}"
                ),
            ));
        }

        let alignment = match device {
            Device::Cuda(_) => {
                if ptr % (GPU_ALIGNMENT_BYTES as u64) != 0 {
                    return Err(TandemError::invalid_input(
                        "TensorView::contiguous",
                        format!(
                            "CUDA tensor pointer 0x{ptr:x} is not {GPU_ALIGNMENT_BYTES}-byte aligned"
                        ),
                    ));
                }
                if !byte_offset.is_multiple_of(GPU_ALIGNMENT_BYTES) {
                    return Err(TandemError::invalid_input(
                        "TensorView::contiguous",
                        format!(
                            "CUDA tensor byte_offset {byte_offset} is not {GPU_ALIGNMENT_BYTES}-byte aligned"
                        ),
                    ));
                }
                GPU_ALIGNMENT_BYTES
            }
            Device::Cpu => 1usize << (ptr.trailing_zeros().min(8)),
        };

        let mut strides = [0u64; MAX_TENSOR_RANK];
        let mut running_stride: u64 = 1;
        for idx in (0..rank).rev() {
            strides[idx] = running_stride;
            running_stride = running_stride.checked_mul(shape[idx]).ok_or_else(|| {
                TandemError::invalid_input(
                    "TensorView::contiguous",
                    format!("stride overflow for shape {dims:?}"),
                )
            })?;
        }

        Ok(Self {
            ptr,
            dtype,
            device,
            rank: rank as u8,
            shape,
            strides,
            byte_offset,
            byte_len,
            alignment,
        })
    }

    pub fn dims(&self) -> &[u64] {
        let len = (self.rank as usize).min(MAX_TENSOR_RANK);
        &self.shape[..len]
    }

    pub fn num_elements(&self) -> Result<usize> {
        let rank = self.rank as usize;
        if rank == 0 || rank > MAX_TENSOR_RANK {
            return Err(TandemError::invalid_input(
                "TensorView::num_elements",
                format!("invalid tensor rank {rank}"),
            ));
        }
        let mut total: u64 = 1;
        for idx in 0..rank {
            let dim = self.shape[idx];
            if dim == 0 {
                return Err(TandemError::invalid_input(
                    "TensorView::num_elements",
                    format!("dimension {idx} cannot be 0"),
                ));
            }
            total = total.checked_mul(dim).ok_or_else(|| {
                TandemError::invalid_input("TensorView::num_elements", "element count overflow")
            })?;
        }
        usize::try_from(total).map_err(|_| {
            TandemError::invalid_input(
                "TensorView::num_elements",
                format!("element count {total} exceeds usize::MAX"),
            )
        })
    }

    pub fn device_ptr(&self) -> Result<DevicePtr> {
        match self.device {
            Device::Cuda(_) => {
                if self.ptr == 0 {
                    return Err(TandemError::invalid_input(
                        "TensorView::device_ptr",
                        "CUDA tensor view has null device pointer",
                    ));
                }
                Ok(DevicePtr(self.ptr))
            }
            Device::Cpu => Err(TandemError::invalid_input(
                "TensorView::device_ptr",
                "cannot obtain a CUDA DevicePtr from a CPU TensorView",
            )),
        }
    }

    /// Creates a sub-view starting `add_bytes` past `self.ptr` with shape `new_dims`.
    ///
    /// Enforces that `add_bytes + new_byte_len <= self.byte_len` and preserves
    /// 256-byte GPU alignment when `self.device` is `Device::Cuda(_)`.
    pub fn slice_offset(&self, add_bytes: usize, new_dims: &[u64]) -> Result<Self> {
        let add_u64 = u64::try_from(add_bytes).map_err(|_| {
            TandemError::invalid_input("TensorView::slice_offset", "add_bytes exceeds u64::MAX")
        })?;
        let new_ptr = self.ptr.checked_add(add_u64).ok_or_else(|| {
            TandemError::invalid_input("TensorView::slice_offset", "pointer offset overflow")
        })?;
        let new_byte_offset = self.byte_offset.checked_add(add_bytes).ok_or_else(|| {
            TandemError::invalid_input("TensorView::slice_offset", "byte_offset overflow")
        })?;
        let parent_end = self.byte_offset.checked_add(self.byte_len).ok_or_else(|| {
            TandemError::invalid_input("TensorView::slice_offset", "parent range overflow")
        })?;

        let view = Self::contiguous(
            new_ptr,
            self.dtype,
            self.device,
            new_dims,
            new_byte_offset,
            parent_end,
        )?;
        let rel_end = add_bytes.checked_add(view.byte_len).ok_or_else(|| {
            TandemError::invalid_input("TensorView::slice_offset", "slice byte range overflow")
        })?;
        if rel_end > self.byte_len {
            return Err(TandemError::invalid_input(
                "TensorView::slice_offset",
                format!(
                    "slice [{add_bytes}, {rel_end}) exceeds parent tensor length {}",
                    self.byte_len
                ),
            ));
        }
        Ok(view)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dtype_block_sizes_and_ggml_roundtrip_match_spec() {
        let expected: &[(DType, u32, usize, usize)] = &[
            (DType::F32, 0, 1, 4),
            (DType::F16, 1, 1, 2),
            (DType::BF16, 30, 1, 2),
            (DType::Q4_0, 2, 32, 18),
            (DType::Q5_0, 6, 32, 22),
            (DType::Q8_0, 8, 32, 34),
            (DType::Q8_1, 9, 32, 36),
            (DType::Q2K, 10, 256, 84),
            (DType::Q3K, 11, 256, 110),
            (DType::Q4K, 12, 256, 144),
            (DType::Q6K, 14, 256, 210),
        ];

        for &(dtype, ggml_id, block_elems, block_bytes) in expected {
            assert_eq!(dtype.block_elements(), block_elems);
            assert_eq!(dtype.block_bytes(), block_bytes);
            assert_eq!(dtype.ggml_type_id(), ggml_id);
            assert_eq!(DType::from_ggml_type_id(ggml_id), Some(dtype));
            assert_eq!(
                dtype.byte_size_for_elements(block_elems * 4).unwrap(),
                block_bytes * 4
            );
        }

        assert_eq!(DType::from_ggml_type_id(999), None);
        assert_eq!(DType::from_ggml_type_id(3), None);
    }

    #[test]
    fn dtype_rejects_non_multiple_and_overflow() {
        assert!(matches!(
            DType::Q4K.byte_size_for_elements(255),
            Err(TandemError::InvalidInput { .. })
        ));
        assert!(matches!(
            DType::Q8_0.byte_size_for_elements(33),
            Err(TandemError::InvalidInput { .. })
        ));
        assert!(matches!(
            DType::F32.byte_size_for_elements(usize::MAX),
            Err(TandemError::InvalidInput { .. })
        ));
    }

    #[test]
    fn contiguous_validates_rank_dims_bounds_and_gpu_alignment() {
        // Valid 3D CUDA tensor on 256-byte boundary.
        let view = TensorView::contiguous(
            0x1000_0200,
            DType::F16,
            Device::Cuda(0),
            &[2, 16, 128],
            512,
            512 + 2 * 16 * 128 * 2,
        )
        .expect("valid contiguous CUDA tensor must succeed");
        assert_eq!(view.rank, 3);
        assert_eq!(view.shape, [2, 16, 128, 0]);
        assert_eq!(view.strides, [2048, 128, 1, 0]);
        assert_eq!(view.byte_len, 8192);
        assert_eq!(view.alignment, 256);
        assert_eq!(view.num_elements().unwrap(), 4096);
        assert_eq!(view.device_ptr().unwrap(), DevicePtr(0x1000_0200));

        // Reject rank 0 and rank 5.
        assert!(matches!(
            TensorView::contiguous(0x1000, DType::F32, Device::Cuda(0), &[], 0, 1024),
            Err(TandemError::InvalidInput { .. })
        ));
        assert!(matches!(
            TensorView::contiguous(
                0x1000,
                DType::F32,
                Device::Cuda(0),
                &[1, 2, 3, 4, 5],
                0,
                4096
            ),
            Err(TandemError::InvalidInput { .. })
        ));

        // Reject zero dimension and null pointer.
        assert!(matches!(
            TensorView::contiguous(0x1000, DType::F32, Device::Cuda(0), &[4, 0], 0, 1024),
            Err(TandemError::InvalidInput { .. })
        ));
        assert!(matches!(
            TensorView::contiguous(0, DType::F32, Device::Cuda(0), &[4], 0, 1024),
            Err(TandemError::InvalidInput { .. })
        ));

        // Reject unaligned CUDA pointer and unaligned CUDA byte_offset.
        assert!(matches!(
            TensorView::contiguous(0x1004, DType::F32, Device::Cuda(0), &[64], 0, 1024),
            Err(TandemError::InvalidInput { .. })
        ));
        assert!(matches!(
            TensorView::contiguous(0x1000, DType::F32, Device::Cuda(0), &[64], 128, 1024),
            Err(TandemError::InvalidInput { .. })
        ));

        // Reject out-of-capacity and dimension overflow.
        assert!(matches!(
            TensorView::contiguous(0x1000, DType::F32, Device::Cuda(0), &[64], 256, 511),
            Err(TandemError::InvalidInput { .. })
        ));
        assert!(matches!(
            TensorView::contiguous(
                0x1000,
                DType::F32,
                Device::Cpu,
                &[u64::MAX, 2],
                0,
                usize::MAX
            ),
            Err(TandemError::InvalidInput { .. })
        ));
    }

    #[test]
    fn cpu_tensor_rejects_device_ptr_and_allows_unaligned_host_offset() {
        let view = TensorView::contiguous(0x1008, DType::F32, Device::Cpu, &[8], 8, 64)
            .expect("CPU tensor does not require 256-byte GPU alignment");
        assert_eq!(view.alignment, 8);
        assert!(matches!(
            view.device_ptr(),
            Err(TandemError::InvalidInput { .. })
        ));
    }

    #[test]
    fn slice_offset_preserves_bounds_and_alignment() {
        let base = TensorView::contiguous(
            0x2000_0000,
            DType::F32,
            Device::Cuda(0),
            &[4, 64],
            0,
            4 * 64 * 4,
        )
        .unwrap();

        let sub = base
            .slice_offset(256, &[2, 64])
            .expect("256-byte aligned in-bounds slice must succeed");
        assert_eq!(sub.ptr, 0x2000_0100);
        assert_eq!(sub.byte_offset, 256);
        assert_eq!(sub.byte_len, 512);
        assert_eq!(sub.device_ptr().unwrap(), DevicePtr(0x2000_0100));

        // Out-of-bounds slice fails.
        assert!(matches!(
            base.slice_offset(768, &[2, 64]),
            Err(TandemError::InvalidInput { .. })
        ));

        // Misaligned CUDA slice fails.
        assert!(matches!(
            base.slice_offset(128, &[64]),
            Err(TandemError::InvalidInput { .. })
        ));
    }
}
