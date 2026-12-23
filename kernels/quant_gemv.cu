#include "common.cuh"

// Self-contained IEEE-754 half helpers (NVRTC-safe, no system headers).

TANDEM_DEVICE_INLINE float f16_to_f32(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

TANDEM_DEVICE_INLINE unsigned short f32_to_f16(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

TANDEM_DEVICE_INLINE float tandem_warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

// Exact GGML binary block layouts verified against ggml-common.h.

struct __align__(2) block_q5_0 {
    unsigned short d_f16;
    unsigned char qh[4];
    unsigned char qs[16];
};

static_assert(sizeof(block_q5_0) == 22, "block_q5_0 must be 22 bytes");

// Fused decode GEMV kernels: y[out_dim] = W[out_dim, in_dim] * x[in_dim].
// Each warp computes one output row with zero shared memory and zero block barriers.

extern "C" __global__ void gemv_f16_f32(
    const unsigned short* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    unsigned int out_dim,
    unsigned int in_dim
) {
    const unsigned int warps_per_block = blockDim.x >> 5u;
    const unsigned int warp_id = threadIdx.x >> 5u;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int row = blockIdx.x * warps_per_block + warp_id;
    if (row >= out_dim) {
        return;
    }

    const unsigned short* w_row =
        w + static_cast<unsigned long long>(row) * static_cast<unsigned long long>(in_dim);
    float acc = 0.0f;
    for (unsigned int col = lane; col < in_dim; col += 32u) {
        acc += f16_to_f32(w_row[col]) * x[col];
    }

    acc = tandem_warp_reduce_sum(acc);
    if (lane == 0u) {
        y[row] = acc;
    }
}

extern "C" __global__ void gemm_f16_f32(
    const unsigned short* __restrict__ w,
    const float* __restrict__ x,
    unsigned int x_stride,
    float* __restrict__ y,
    unsigned int y_stride,
    unsigned int out_dim,
    unsigned int in_dim,
    unsigned int n_rows
) {
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int out = blockIdx.y * (blockDim.x >> 5u) + (threadIdx.x >> 5u);
    const unsigned int row0 = blockIdx.x * 8u;
    if (out >= out_dim) {
        return;
    }
    const unsigned short* w_row = w + static_cast<unsigned long long>(out) * in_dim;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned int col = lane; col < in_dim; col += 32u) {
        const float wv = f16_to_f32(w_row[col]);
        #pragma unroll
        for (unsigned int r = 0; r < 8u; ++r) {
            if (row0 + r < n_rows) {
                acc[r] += wv * x[static_cast<unsigned long long>(row0 + r) * x_stride + col];
            }
        }
    }
    #pragma unroll
    for (unsigned int r = 0; r < 8u; ++r) {
        float v = acc[r];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        }
        if (lane == 0u && row0 + r < n_rows) {
            y[static_cast<unsigned long long>(row0 + r) * y_stride + out] = v;
        }
    }
}

TANDEM_DEVICE_INLINE unsigned int load_u32_unaligned_bytes(const unsigned char* p) {
    return static_cast<unsigned int>(p[0])
         | (static_cast<unsigned int>(p[1]) << 8u)
         | (static_cast<unsigned int>(p[2]) << 16u)
         | (static_cast<unsigned int>(p[3]) << 24u);
}


extern "C" __global__ void dequant_q5_0_to_f16(
    const void* __restrict__ src_q5_0,
    unsigned short* __restrict__ dst_f16,
    unsigned int num_blocks
) {
    const block_q5_0* blocks = reinterpret_cast<const block_q5_0*>(src_q5_0);
    const unsigned long long total_elems = static_cast<unsigned long long>(num_blocks) * 32ull;
    const unsigned long long stride = tandem_global_stride_1d();

    for (unsigned long long elem = tandem_global_tid_1d(); elem < total_elems; elem += stride) {
        const unsigned long long b = elem >> 5ull;
        const unsigned int l = static_cast<unsigned int>(elem & 31ull);
        const block_q5_0* blk = blocks + b;
        const unsigned int qh = load_u32_unaligned_bytes(blk->qh);
        int q;
        if (l < 16u) {
            const unsigned int xh_0 = ((qh >> l) << 4u) & 0x10u;
            q = static_cast<int>((blk->qs[l] & 0x0Fu) | xh_0) - 16;
        } else {
            const unsigned int j = l - 16u;
            const unsigned int xh_1 = (qh >> (j + 12u)) & 0x10u;
            q = static_cast<int>((blk->qs[j] >> 4u) | xh_1) - 16;
        }
        dst_f16[elem] = f32_to_f16(f16_to_f32(blk->d_f16) * static_cast<float>(q));
    }
}

