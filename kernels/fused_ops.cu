#include "common.cuh"

// Hardware IEEE-754 binary16 <-> binary32 PTX conversions (NVRTC-safe, no <cuda_fp16.h>).
TANDEM_DEVICE_INLINE float fused_f16_to_f32(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

TANDEM_DEVICE_INLINE unsigned short fused_f32_to_f16(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

TANDEM_DEVICE_INLINE float fused_warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

#define FUSED_KV_BLOCK_SIZE 16u

TANDEM_DEVICE_INLINE unsigned long long fused_kv_slot_base(
    int phys_block,
    unsigned int kv_head,
    unsigned int slot,
    unsigned int num_kv_heads,
    unsigned int head_dim
) {
    return ((((static_cast<unsigned long long>(phys_block) * static_cast<unsigned long long>(num_kv_heads))
              + static_cast<unsigned long long>(kv_head))
             * static_cast<unsigned long long>(FUSED_KV_BLOCK_SIZE)
             + static_cast<unsigned long long>(slot))
            * static_cast<unsigned long long>(head_dim));
}

TANDEM_DEVICE_INLINE float fused_reduce_inv_rms(float sum_sq, unsigned int cols, float eps) {
    __shared__ float warp_sums[32];
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int warp = threadIdx.x >> 5u;
    sum_sq = fused_warp_reduce_sum(sum_sq);
    if (lane == 0u) {
        warp_sums[warp] = sum_sq;
    }
    __syncthreads();
    if (warp == 0u) {
        const float total = fused_warp_reduce_sum(lane < (blockDim.x >> 5u) ? warp_sums[lane] : 0.0f);
        if (lane == 0u) {
            warp_sums[0] = rsqrtf(total / static_cast<float>(cols) + eps);
        }
    }
    __syncthreads();
    return warp_sums[0];
}

template <bool ADD>
TANDEM_DEVICE_INLINE float fused_inverse_rms(float* row_x, const float* row_residual, unsigned int cols, float eps) {
    float sum_sq = 0.0f;
    for (unsigned int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = row_x[c];
        if (ADD) {
            v += row_residual[c];
            row_x[c] = v;
        }
        sum_sq += v * v;
    }
    return fused_reduce_inv_rms(sum_sq, cols, eps);
}

template <bool ADD>
TANDEM_DEVICE_INLINE void fused_rmsnorm_to_acts(
    float* x, const float* residual, const float* weight, void* out, unsigned int rows, unsigned int cols, float eps
) {
    const unsigned int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const unsigned long long offset = static_cast<unsigned long long>(row) * cols;
    float* row_x = x + offset;
    const unsigned int blocks = tandem_act_units(cols) * 4u;
    const unsigned int warps = blockDim.x >> 5u;
    if (blocks <= 4u * warps) {
        float vals[4];
        float weights[4];
        float sum_sq = 0.0f;
        #pragma unroll
        for (unsigned int k = 0u; k < 4u; ++k) {
            const unsigned int col = threadIdx.x + k * blockDim.x;
            if (col < cols) {
                float v = row_x[col];
                weights[k] = weight[col];
                if (ADD) {
                    v += residual[offset + col];
                    row_x[col] = v;
                }
                vals[k] = v;
                sum_sq += v * v;
            } else {
                vals[k] = 0.0f;
                weights[k] = 0.0f;
            }
        }
        const float inv_rms = fused_reduce_inv_rms(sum_sq, cols, eps);
        #pragma unroll
        for (unsigned int k = 0u; k < 4u; ++k) {
            const unsigned int b = (threadIdx.x >> 5u) + k * warps;
            if (b < blocks) {
                const unsigned int col = threadIdx.x + k * blockDim.x;
                const float value = col < cols ? vals[k] * inv_rms * weights[k] : 0.0f;
                tandem_store_act_block(out, value, row, b, cols);
            }
        }
    } else {
        const float inv_rms = fused_inverse_rms<ADD>(row_x, ADD ? residual + offset : nullptr, cols, eps);
        for (unsigned int b = threadIdx.x >> 5u; b < blocks; b += warps) {
            const unsigned int col = (b << 5u) + (threadIdx.x & 31u);
            const float value = col < cols ? row_x[col] * inv_rms * weight[col] : 0.0f;
            tandem_store_act_block(out, value, row, b, cols);
        }
    }
}

extern "C" __global__ void fused_add_rmsnorm_f32(
    float* x,
    const float* residual,
    const float* __restrict__ weight,
    float* out,
    unsigned int rows,
    unsigned int cols,
    float eps
) {
    const unsigned int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const unsigned long long offset = static_cast<unsigned long long>(row) * cols;
    float* row_x = x + offset;
    if (cols <= 4u * blockDim.x) {
        float vals[4];
        float weights[4];
        float sum_sq = 0.0f;
        #pragma unroll
        for (unsigned int k = 0u; k < 4u; ++k) {
            const unsigned int c = threadIdx.x + k * blockDim.x;
            if (c < cols) {
                float v = row_x[c] + residual[offset + c];
                row_x[c] = v;
                vals[k] = v;
                weights[k] = weight[c];
                sum_sq += v * v;
            }
        }
        const float inv_rms = fused_reduce_inv_rms(sum_sq, cols, eps);
        #pragma unroll
        for (unsigned int k = 0u; k < 4u; ++k) {
            const unsigned int c = threadIdx.x + k * blockDim.x;
            if (c < cols) {
                out[offset + c] = vals[k] * inv_rms * weights[k];
            }
        }
    } else {
        const float inv_rms = fused_inverse_rms<true>(row_x, residual + offset, cols, eps);
        for (unsigned int c = threadIdx.x; c < cols; c += blockDim.x) {
            out[offset + c] = row_x[c] * inv_rms * weight[c];
        }
    }
}

extern "C" __global__ void fused_add_rmsnorm_acts(
    float* x,
    const float* residual,
    const float* __restrict__ weight,
    void* __restrict__ out,
    unsigned int rows,
    unsigned int cols,
    float eps
) {
    fused_rmsnorm_to_acts<true>(x, residual, weight, out, rows, cols, eps);
}

extern "C" __global__ void fused_rmsnorm_acts(
    float* x,
    const float* __restrict__ weight,
    void* __restrict__ out,
    unsigned int rows,
    unsigned int cols,
    float eps
) {
    fused_rmsnorm_to_acts<false>(x, nullptr, weight, out, rows, cols, eps);
}

TANDEM_DEVICE_INLINE float fused_swiglu_at(
    const float* gate_up, unsigned int row, unsigned int col, unsigned int cols
) {
    const unsigned long long i = static_cast<unsigned long long>(row) * 2u * cols + col;
    return tandem_swiglu(gate_up[i], gate_up[i + cols]);
}

extern "C" __global__ void fused_swiglu_acts(
    const float* __restrict__ gate_up, void* __restrict__ out, unsigned int rows, unsigned int cols
) {
    const TandemActBlock at = tandem_act_block(rows, cols);
    if (at.row >= rows) {
        return;
    }
    const unsigned int col = at.block * 32u + (threadIdx.x & 31u);
    const float value = col < cols ? fused_swiglu_at(gate_up, at.row, col, cols) : 0.0f;
    tandem_store_act_block(out, value, at.row, at.block, cols);
}

extern "C" __global__ void fused_swiglu_f32(float* gate_up, unsigned int rows, unsigned int cols) {
    const unsigned int row = blockIdx.y;
    const unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows && col < cols) {
        gate_up[static_cast<unsigned long long>(row) * 2u * cols + col] = fused_swiglu_at(gate_up, row, col, cols);
    }
}

TANDEM_DEVICE_INLINE float fused_head_inverse_rms(
    const float* head, const float* bias, unsigned int head_dim, float eps
) {
    __shared__ float warp_sums[8];
    float sum_sq = 0.0f;
    for (unsigned int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        const float v = bias == nullptr ? head[i] : head[i] + bias[i];
        sum_sq += v * v;
    }
    sum_sq = fused_warp_reduce_sum(sum_sq);
    if ((threadIdx.x & 31u) == 0u) {
        warp_sums[threadIdx.x >> 5u] = sum_sq;
    }
    __syncthreads();
    float total = 0.0f;
    for (unsigned int w = 0; w < (blockDim.x >> 5u); ++w) {
        total += warp_sums[w];
    }
    return rsqrtf(total / static_cast<float>(head_dim) + eps);
}

struct HeadReader {
    const float* head;
    const float* bias;
    const float* norm;
    float inv_rms;

    TANDEM_DEVICE_INLINE float at(unsigned int i) const {
        const float v = bias == nullptr ? head[i] : head[i] + bias[i];
        return norm == nullptr ? v : v * inv_rms * norm[i];
    }
};

TANDEM_DEVICE_INLINE void fused_hadamard_rows(float* buf, unsigned int n) {
    const unsigned int group = n & (0u - n);
    const unsigned int pairs = n >> 1u;
    const unsigned int half = group >> 1u;
    for (unsigned int len = 1u; len < group; len <<= 1u) {
        __syncthreads();
        for (unsigned int t = threadIdx.x; t < pairs; t += blockDim.x) {
            const unsigned int within = t % half;
            const unsigned int i = (t / half) * group + ((within & ~(len - 1u)) << 1u) + (within & (len - 1u));
            const float a = buf[i];
            const float b = buf[i + len];
            buf[i] = a + b;
            buf[i + len] = a - b;
        }
    }
    __syncthreads();
}

TANDEM_DEVICE_INLINE void fused_spread_head(
    bool is_q, unsigned long long out, unsigned int head_dim, float* spread,
    unsigned short* q_out, void* k_out
) {
    fused_hadamard_rows(spread, head_dim);
    const float norm = rsqrtf(static_cast<float>(head_dim & (0u - head_dim)));
    for (unsigned int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        const float value = spread[i] * norm;
        if (is_q) {
            q_out[out + i] = fused_f32_to_f16(value);
        } else {
            static_cast<float*>(k_out)[out + i] = value;
        }
    }
}

template <bool CACHED>
TANDEM_DEVICE_INLINE void fused_heads(
    const float* heads, const float* bias, const float* q_norm, const float* k_norm, unsigned short* q_out,
    void* k_out, void* v_out, const int* block_tables, const unsigned int* row_table, unsigned int table_stride,
    const unsigned int* pos_ptr, unsigned int num_q_heads, unsigned int num_kv_heads, unsigned int head_dim,
    float theta, unsigned int interleaved, float eps
) {
    const unsigned int index = blockIdx.x;
    const unsigned int row = blockIdx.y;
    const bool is_q = index < num_q_heads;
    const float* row_heads =
        heads + static_cast<unsigned long long>(row) * (num_q_heads + 2u * num_kv_heads) * head_dim;
    const auto reader = [&](unsigned int position, const float* norm) {
        const unsigned int first = position * head_dim;
        HeadReader r{row_heads + first, bias == nullptr ? nullptr : bias + first, norm, 1.0f};
        if (norm != nullptr) {
            r.inv_rms = fused_head_inverse_rms(r.head, r.bias, head_dim, eps);
        }
        return r;
    };
    const HeadReader rotated = reader(index, is_q ? q_norm : k_norm);
    const HeadReader value = reader(is_q ? index : index + num_kv_heads, nullptr);

    const unsigned int pos = pos_ptr[row];
    const unsigned int kv_head = index - num_q_heads;
    unsigned long long out = (static_cast<unsigned long long>(row) * num_q_heads + index) * head_dim;
    if (!is_q) {
        out = (static_cast<unsigned long long>(row) * num_kv_heads + kv_head) * head_dim;
        if (CACHED) {
            const int block =
                tandem_row_block_table(block_tables, row_table, table_stride, row)[pos / FUSED_KV_BLOCK_SIZE];
            if (block < 0) {
                return;
            }
            out = fused_kv_slot_base(block, kv_head, pos % FUSED_KV_BLOCK_SIZE, num_kv_heads, head_dim);
        }
    }

    extern __shared__ float turned_head[];
    const unsigned int half_dim = head_dim >> 1u;
    const float inv_head_dim = 1.0f / static_cast<float>(head_dim);
    for (unsigned int i = threadIdx.x; i < half_dim; i += blockDim.x) {
        const float inv_freq = powf(theta, -static_cast<float>(2u * i) * inv_head_dim);
        float s;
        float c;
        sincosf(static_cast<float>(pos) * inv_freq, &s, &c);
        const unsigned int at[2] = {interleaved == 0u ? i : 2u * i, interleaved == 0u ? i + half_dim : 2u * i + 1u};
        const float a = rotated.at(at[0]);
        const float b = rotated.at(at[1]);
        const float turned[2] = {a * c - b * s, a * s + b * c};
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const unsigned long long to = out + at[j];
            if constexpr (CACHED) {
                if (is_q) {
                    q_out[to] = fused_f32_to_f16(turned[j]);
                } else {
                    static_cast<unsigned short*>(k_out)[to] = fused_f32_to_f16(turned[j]);
                    static_cast<unsigned short*>(v_out)[to] = fused_f32_to_f16(value.at(at[j]));
                }
            } else {
                turned_head[at[j]] = turned[j];
                if (!is_q) {
                    static_cast<float*>(v_out)[to] = value.at(at[j]);
                }
            }
        }
    }
    if constexpr (!CACHED) {
        fused_spread_head(is_q, out, head_dim, turned_head, q_out, k_out);
    }
}

#define FUSED_HEADS(NAME, CACHED)                                                                    \
    extern "C" __global__ void NAME(                                                                 \
        const float* __restrict__ heads, const float* __restrict__ bias,                             \
        const float* __restrict__ q_norm, const float* __restrict__ k_norm,                          \
        unsigned short* __restrict__ q_out, void* __restrict__ k_out, void* __restrict__ v_out,      \
        const int* __restrict__ block_tables, const unsigned int* __restrict__ row_table,            \
        unsigned int table_stride, const unsigned int* __restrict__ pos_ptr,                         \
        unsigned int num_q_heads, unsigned int num_kv_heads, unsigned int head_dim, float theta,     \
        unsigned int interleaved, float eps                                                          \
    ) {                                                                                              \
        fused_heads<CACHED>(                                                                         \
            heads, bias, q_norm, k_norm, q_out, k_out, v_out, block_tables, row_table, table_stride, \
            pos_ptr, num_q_heads, num_kv_heads, head_dim, theta, interleaved, eps);                  \
    }

FUSED_HEADS(fused_heads_to_f16_cache, true)
FUSED_HEADS(fused_heads_to_f32, false)
