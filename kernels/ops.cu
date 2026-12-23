#include "common.cuh"

// Self-contained IEEE-754 half / bfloat16 conversion helpers (NVRTC-safe, no system headers).

TANDEM_DEVICE_INLINE float f16_to_f32(unsigned short h) {
    const unsigned int sign = (static_cast<unsigned int>(h & 0x8000u)) << 16u;
    const unsigned int exp = static_cast<unsigned int>((h >> 10u) & 0x1Fu);
    unsigned int mant = static_cast<unsigned int>(h & 0x03FFu);

    unsigned int bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            unsigned int shift = 0u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1u;
                shift += 1u;
            }
            mant &= 0x03FFu;
            const unsigned int f_exp = (127u - 14u - shift) << 23u;
            bits = sign | f_exp | (mant << 13u);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        const unsigned int f_exp = (exp + (127u - 15u)) << 23u;
        bits = sign | f_exp | (mant << 13u);
    }
    return __uint_as_float(bits);
}

TANDEM_DEVICE_INLINE unsigned short f32_to_f16(float f) {
    const unsigned int bits = __float_as_uint(f);
    const unsigned int sign = (bits >> 16u) & 0x8000u;
    const unsigned int abs_bits = bits & 0x7FFFFFFFu;

    if (abs_bits > 0x7F800000u) {
        const unsigned int nan_payload = ((abs_bits >> 13u) & 0x03FFu) | 0x0200u;
        return static_cast<unsigned short>(sign | 0x7C00u | nan_payload);
    }
    if (abs_bits >= 0x47800000u) {
        return static_cast<unsigned short>(sign | 0x7C00u);
    }
    if (abs_bits < 0x38800000u) {
        if (abs_bits < 0x33000000u) {
            return static_cast<unsigned short>(sign);
        }
        const unsigned int exp_f32 = abs_bits >> 23u;
        const unsigned int mant = (abs_bits & 0x007FFFFFu) | 0x00800000u;
        const unsigned int shift = 126u - exp_f32;
        unsigned int sub = mant >> shift;
        const unsigned int rem_mask = (1u << shift) - 1u;
        const unsigned int rem = mant & rem_mask;
        const unsigned int half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (sub & 1u) != 0u)) {
            sub += 1u;
        }
        return static_cast<unsigned short>(sign | sub);
    }

    const unsigned int val = abs_bits - 0x38000000u;
    const unsigned int lsb = (val >> 13u) & 1u;
    const unsigned int rounded = (val + 0x0FFFu + lsb) >> 13u;
    return static_cast<unsigned short>(sign | rounded);
}

TANDEM_DEVICE_INLINE float bf16_to_f32(unsigned short b) {
    return __uint_as_float(static_cast<unsigned int>(b) << 16u);
}

TANDEM_DEVICE_INLINE unsigned short f32_to_bf16(float f) {
    const unsigned int bits = __float_as_uint(f);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<unsigned short>((bits >> 16u) | 0x0040u);
    }
    const unsigned int lsb = (bits >> 16u) & 1u;
    return static_cast<unsigned short>((bits + 0x7FFFu + lsb) >> 16u);
}

TANDEM_DEVICE_INLINE float tandem_warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

extern "C" __global__ void rmsnorm_f32_f16(
    const unsigned short* __restrict__ x,
    const float* __restrict__ weight,
    unsigned short* __restrict__ out,
    unsigned int rows,
    unsigned int cols,
    float eps
) {
    const unsigned int row = blockIdx.x;
    if (row >= rows || cols == 0u) {
        return;
    }

    const unsigned long long row_offset =
        static_cast<unsigned long long>(row) * static_cast<unsigned long long>(cols);
    const unsigned short* row_x = x + row_offset;
    unsigned short* row_out = out + row_offset;

    float sum_sq = 0.0f;
    for (unsigned int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = f16_to_f32(row_x[c]);
        sum_sq += v * v;
    }

    __shared__ float warp_sums[32];
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int warp_id = threadIdx.x >> 5u;
    const unsigned int num_warps = (blockDim.x + 31u) >> 5u;

    sum_sq = tandem_warp_reduce_sum(sum_sq);
    if (lane == 0u) {
        warp_sums[warp_id] = sum_sq;
    }
    __syncthreads();

    if (warp_id == 0u) {
        float block_sum = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        block_sum = tandem_warp_reduce_sum(block_sum);
        if (lane == 0u) {
            warp_sums[0] = rsqrtf(block_sum / static_cast<float>(cols) + eps);
        }
    }
    __syncthreads();

    const float inv_rms = warp_sums[0];
    for (unsigned int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = f16_to_f32(row_x[c]);
        row_out[c] = f32_to_f16(v * inv_rms * weight[c]);
    }
}

extern "C" __global__ void rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    unsigned int rows,
    unsigned int cols,
    float eps
) {
    const unsigned int row = blockIdx.x;
    if (row >= rows || cols == 0u) {
        return;
    }

    const unsigned long long row_offset =
        static_cast<unsigned long long>(row) * static_cast<unsigned long long>(cols);
    const float* row_x = x + row_offset;
    float* row_out = out + row_offset;

    float sum_sq = 0.0f;
    for (unsigned int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = row_x[c];
        sum_sq += v * v;
    }

    __shared__ float warp_sums[32];
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int warp_id = threadIdx.x >> 5u;
    const unsigned int num_warps = (blockDim.x + 31u) >> 5u;

    sum_sq = tandem_warp_reduce_sum(sum_sq);
    if (lane == 0u) {
        warp_sums[warp_id] = sum_sq;
    }
    __syncthreads();

    if (warp_id == 0u) {
        float block_sum = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        block_sum = tandem_warp_reduce_sum(block_sum);
        if (lane == 0u) {
            warp_sums[0] = rsqrtf(block_sum / static_cast<float>(cols) + eps);
        }
    }
    __syncthreads();

    const float inv_rms = warp_sums[0];
    for (unsigned int c = threadIdx.x; c < cols; c += blockDim.x) {
        row_out[c] = row_x[c] * inv_rms * weight[c];
    }
}

// Row `blockIdx.y` sits at position pos_ptr[row].
extern "C" __global__ void rope_neox_f32(
    float* __restrict__ q,
    float* __restrict__ k,
    const unsigned int* __restrict__ pos_ptr,
    unsigned int num_q_heads,
    unsigned int num_kv_heads,
    unsigned int head_dim,
    float theta,
    unsigned int interleaved
) {
    if (head_dim < 2u || (head_dim & 1u) != 0u) {
        return;
    }

    const unsigned int head_idx = blockIdx.x;
    const unsigned int token_idx = blockIdx.y;
    const unsigned int total_heads = num_q_heads + num_kv_heads;
    if (head_idx >= total_heads) {
        return;
    }

    float* base = nullptr;
    if (head_idx < num_q_heads) {
        if (q == nullptr) {
            return;
        }
        const unsigned long long offset =
            (static_cast<unsigned long long>(token_idx) * static_cast<unsigned long long>(num_q_heads)
             + static_cast<unsigned long long>(head_idx))
            * static_cast<unsigned long long>(head_dim);
        base = q + offset;
    } else {
        if (k == nullptr) {
            return;
        }
        const unsigned int kv_head = head_idx - num_q_heads;
        const unsigned long long offset =
            (static_cast<unsigned long long>(token_idx) * static_cast<unsigned long long>(num_kv_heads)
             + static_cast<unsigned long long>(kv_head))
            * static_cast<unsigned long long>(head_dim);
        base = k + offset;
    }

    const unsigned int half_dim = head_dim >> 1u;
    const float pos = static_cast<float>(pos_ptr[token_idx]);
    const float inv_head_dim = 1.0f / static_cast<float>(head_dim);

    for (unsigned int i = threadIdx.x; i < half_dim; i += blockDim.x) {
        const float inv_freq = powf(theta, -static_cast<float>(2u * i) * inv_head_dim);
        const float angle = pos * inv_freq;
        float s;
        float c;
        sincosf(angle, &s, &c);

        const unsigned int idx0 = (interleaved == 0u) ? i : (2u * i);
        const unsigned int idx1 = (interleaved == 0u) ? (i + half_dim) : (2u * i + 1u);

        const float x0 = base[idx0];
        const float x1 = base[idx1];
        base[idx0] = x0 * c - x1 * s;
        base[idx1] = x0 * s + x1 * c;
    }
}

extern "C" __global__ void swiglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    unsigned int n
) {
    const unsigned long long stride = tandem_global_stride_1d();
    for (unsigned long long i = tandem_global_tid_1d(); i < static_cast<unsigned long long>(n); i += stride) {
        const float g = gate[i];
        const float silu = g / (1.0f + expf(-g));
        out[i] = silu * up[i];
    }
}

TANDEM_DEVICE_INLINE unsigned long long greedy_key(float value, unsigned int index) {
    if (value != value) {
        return ~0ull;
    }
    const int bits = __float_as_int(value + 0.0f);
    const unsigned int order = bits < 0 ? ~static_cast<unsigned int>(bits) : static_cast<unsigned int>(bits) | 0x80000000u;
    return (static_cast<unsigned long long>(order) << 32u) | static_cast<unsigned long long>(~index);
}

TANDEM_DEVICE_INLINE unsigned long long greedy_warp_max(unsigned long long key) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const unsigned long long other = __shfl_xor_sync(0xFFFFFFFFu, key, offset);
        key = other > key ? other : key;
    }
    return key;
}

extern "C" __global__ void greedy_tokens_f32(
    const float* __restrict__ logits,
    unsigned int* __restrict__ tokens,
    unsigned int rows,
    unsigned int cols
) {
    const unsigned int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const float* row_logits = logits + static_cast<unsigned long long>(row) * cols;
    unsigned long long best = 0ull;
    for (unsigned int c = threadIdx.x; c < cols; c += blockDim.x) {
        const unsigned long long key = greedy_key(row_logits[c], c);
        best = key > best ? key : best;
    }

    __shared__ unsigned long long warp_best[32];
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int warp = threadIdx.x >> 5u;
    best = greedy_warp_max(best);
    if (lane == 0u) {
        warp_best[warp] = best;
    }
    __syncthreads();
    if (warp == 0u) {
        best = greedy_warp_max(lane < (blockDim.x >> 5u) ? warp_best[lane] : 0ull);
        if (lane == 0u) {
            tokens[row] = best == ~0ull ? 0xFFFFFFFFu : ~static_cast<unsigned int>(best);
        }
    }
}

extern "C" __global__ void softmax_rows_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned int rows,
    unsigned int cols
) {
    const unsigned int row = blockIdx.x;
    if (row >= rows || cols == 0u) {
        return;
    }

    const unsigned long long row_offset =
        static_cast<unsigned long long>(row) * static_cast<unsigned long long>(cols);
    const float* row_x = x + row_offset;
    float* row_out = out + row_offset;

    const float neg_inf = __int_as_float(static_cast<int>(0xFF800000u));
    float local_max = neg_inf;
    float local_sum = 0.0f;

    for (unsigned int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = row_x[c];
        if (v > local_max) {
            local_sum = (local_sum == 0.0f) ? 1.0f : (local_sum * expf(local_max - v) + 1.0f);
            local_max = v;
        } else if (local_max > neg_inf) {
            local_sum += expf(v - local_max);
        }
    }

    // Online warp reduction of (local_max, local_sum).
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_max = __shfl_down_sync(0xFFFFFFFFu, local_max, offset);
        const float other_sum = __shfl_down_sync(0xFFFFFFFFu, local_sum, offset);
        const float new_max = fmaxf(local_max, other_max);
        if (new_max > neg_inf) {
            const float s_a = (local_sum == 0.0f) ? 0.0f : (local_sum * expf(local_max - new_max));
            const float s_b = (other_sum == 0.0f) ? 0.0f : (other_sum * expf(other_max - new_max));
            local_sum = s_a + s_b;
            local_max = new_max;
        }
    }

    __shared__ float smem_max[32];
    __shared__ float smem_sum[32];
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int warp_id = threadIdx.x >> 5u;
    const unsigned int num_warps = (blockDim.x + 31u) >> 5u;

    if (lane == 0u) {
        smem_max[warp_id] = local_max;
        smem_sum[warp_id] = local_sum;
    }
    __syncthreads();

    if (warp_id == 0u) {
        float m = (lane < num_warps) ? smem_max[lane] : neg_inf;
        float s = (lane < num_warps) ? smem_sum[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other_m = __shfl_down_sync(0xFFFFFFFFu, m, offset);
            const float other_s = __shfl_down_sync(0xFFFFFFFFu, s, offset);
            const float new_m = fmaxf(m, other_m);
            if (new_m > neg_inf) {
                const float sa = (s == 0.0f) ? 0.0f : (s * expf(m - new_m));
                const float sb = (other_s == 0.0f) ? 0.0f : (other_s * expf(other_m - new_m));
                s = sa + sb;
                m = new_m;
            }
        }
        if (lane == 0u) {
            smem_max[0] = m;
            smem_sum[0] = (s > 0.0f) ? (1.0f / s) : 0.0f;
        }
    }
    __syncthreads();

    const float row_max = smem_max[0];
    const float inv_sum = smem_sum[0];
    for (unsigned int c = threadIdx.x; c < cols; c += blockDim.x) {
        row_out[c] = (row_max > neg_inf) ? (expf(row_x[c] - row_max) * inv_sum) : 0.0f;
    }
}

extern "C" __global__ void add_residual_f32(
    float* __restrict__ a,
    const float* __restrict__ b,
    unsigned int n
) {
    const unsigned long long stride = tandem_global_stride_1d();
    for (unsigned long long i = tandem_global_tid_1d(); i < static_cast<unsigned long long>(n); i += stride) {
        a[i] += b[i];
    }
}

// Elementwise helper kernels for transformer forward pass (CUDA-Graph-safe).

extern "C" __global__ void f32_to_f16_vec(
    const float* __restrict__ src,
    unsigned short* __restrict__ dst,
    unsigned int n
) {
    const unsigned long long stride = tandem_global_stride_1d();
    for (unsigned long long i = tandem_global_tid_1d(); i < static_cast<unsigned long long>(n); i += stride) {
        dst[i] = f32_to_f16(src[i]);
    }
}

extern "C" __global__ void f16_to_f32_vec(
    const unsigned short* __restrict__ src,
    float* __restrict__ dst,
    unsigned int n
) {
    const unsigned long long stride = tandem_global_stride_1d();
    for (unsigned long long i = tandem_global_tid_1d(); i < static_cast<unsigned long long>(n); i += stride) {
        dst[i] = f16_to_f32(src[i]);
    }
}

extern "C" __global__ void embed_lookup_f32(
    const float* __restrict__ table,
    const unsigned int* __restrict__ token_id_ptr,
    float* __restrict__ out,
    unsigned int dim,
    unsigned int vocab_size
) {
    const unsigned int token_id = token_id_ptr[blockIdx.y];
    if (token_id >= vocab_size) {
        return;
    }
    out += static_cast<unsigned long long>(blockIdx.y) * dim;
    const float* row = table + static_cast<unsigned long long>(token_id) * static_cast<unsigned long long>(dim);
    const unsigned long long stride = tandem_global_stride_1d();
    for (unsigned long long i = tandem_global_tid_1d(); i < static_cast<unsigned long long>(dim); i += stride) {
        out[i] = row[i];
    }
}

extern "C" __global__ void embed_lookup_f16(
    const unsigned short* __restrict__ table,
    const unsigned int* __restrict__ token_id_ptr,
    float* __restrict__ out,
    unsigned int dim,
    unsigned int vocab_size
) {
    const unsigned int token_id = token_id_ptr[blockIdx.y];
    if (token_id >= vocab_size) {
        return;
    }
    out += static_cast<unsigned long long>(blockIdx.y) * dim;
    const unsigned short* row = table + static_cast<unsigned long long>(token_id) * static_cast<unsigned long long>(dim);
    const unsigned long long stride = tandem_global_stride_1d();
    for (unsigned long long i = tandem_global_tid_1d(); i < static_cast<unsigned long long>(dim); i += stride) {
        out[i] = f16_to_f32(row[i]);
    }
}
