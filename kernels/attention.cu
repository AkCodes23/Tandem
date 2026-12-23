#include "common.cuh"

#define TANDEM_KV_BLOCK_SIZE 16
#define TANDEM_MAX_WARPS_PER_BLOCK 8
#define TANDEM_NO_SCORE -1e30f
#define TANDEM_WEIGHT_SCALE 32768.0f
#define TANDEM_ASYNC_WAIT() asm volatile("cp.async.wait_all;")

// Hardware IEEE-754 binary16 <-> binary32 PTX conversions (NVRTC-safe, no <cuda_fp16.h>).
TANDEM_DEVICE_INLINE float tandem_f16_to_f32(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

TANDEM_DEVICE_INLINE unsigned short tandem_f32_to_f16(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

TANDEM_DEVICE_INLINE unsigned int tandem_pack_f16(float lo, float hi) {
    return static_cast<unsigned int>(tandem_f32_to_f16(lo)) | (static_cast<unsigned int>(tandem_f32_to_f16(hi)) << 16u);
}

TANDEM_DEVICE_INLINE float tandem_f16_pair_sum(unsigned int pair) {
    return tandem_f16_to_f32(static_cast<unsigned short>(pair)) + tandem_f16_to_f32(static_cast<unsigned short>(pair >> 16));
}

TANDEM_DEVICE_INLINE unsigned int tandem_scale_bytes_f16(unsigned int bytes, unsigned int pick, unsigned int scale) {
    const unsigned int biased = __byte_perm(bytes ^ 0x80808080u, 0x64646464u, pick);
    unsigned int centred, d;
    asm("sub.f16x2 %0, %1, %2;" : "=r"(centred) : "r"(biased), "r"(0x64806480u));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(centred), "r"(scale));
    return d;
}

TANDEM_DEVICE_INLINE unsigned long long tandem_kv_slot_base(
    int phys_block,
    int kv_head,
    int slot,
    int num_kv_heads,
    int head_dim
) {
    return ((((static_cast<unsigned long long>(phys_block) * static_cast<unsigned long long>(num_kv_heads))
              + static_cast<unsigned long long>(kv_head))
             * static_cast<unsigned long long>(TANDEM_KV_BLOCK_SIZE)
             + static_cast<unsigned long long>(slot))
            * static_cast<unsigned long long>(head_dim));
}

// Writes one token's K and V heads [num_kv_heads, head_dim] into the 16-token paged KV cache.
// Reads `pos` from device pointer `pos_ptr[0]` so kernel arguments stay constant inside CUDA Graphs.
extern "C" __global__ void kv_cache_write_f16(
    const unsigned short* __restrict__ k_in,
    const unsigned short* __restrict__ v_in,
    unsigned short* __restrict__ k_cache,
    unsigned short* __restrict__ v_cache,
    const int* __restrict__ block_table,
    const int* __restrict__ pos_ptr,
    int num_kv_heads,
    int head_dim
) {
    const int pos = pos_ptr[0];
    if (pos < 0 || num_kv_heads <= 0 || head_dim <= 0) {
        return;
    }

    const int logical_block = pos / TANDEM_KV_BLOCK_SIZE;
    const int slot = pos % TANDEM_KV_BLOCK_SIZE;
    const int phys_block = block_table[logical_block];
    if (phys_block < 0) {
        return;
    }

    const unsigned long long total =
        static_cast<unsigned long long>(num_kv_heads) * static_cast<unsigned long long>(head_dim);
    const unsigned long long stride = tandem_global_stride_1d();

    for (unsigned long long idx = tandem_global_tid_1d(); idx < total; idx += stride) {
        const int kv_head = static_cast<int>(idx / static_cast<unsigned long long>(head_dim));
        const int d = static_cast<int>(idx % static_cast<unsigned long long>(head_dim));
        const unsigned long long dst =
            tandem_kv_slot_base(phys_block, kv_head, slot, num_kv_heads, head_dim)
            + static_cast<unsigned long long>(d);
        k_cache[dst] = k_in[idx];
        v_cache[dst] = v_in[idx];
    }
}

// ============================================================================
// Optional Q8_0 paged KV cache (exact GGML block_q8_0: 34 bytes per 32 elems).
// Requires head_dim % 32 == 0 and head_dim <= 256.
// ============================================================================

struct __align__(2) kv_block_q8_0 {
    unsigned short d_f16;
    signed char qs[32];
};

static_assert(sizeof(kv_block_q8_0) == 34, "kv_block_q8_0 must be 34 bytes");

TANDEM_DEVICE_INLINE float tandem_warp_reduce_max_all(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

TANDEM_DEVICE_INLINE void tandem_store_kv_q8_0_warp(
    float val,
    unsigned int lane,
    kv_block_q8_0* dst
) {
    const float amax = tandem_warp_reduce_max_all(fabsf(val));
    const float d = amax / 127.0f;
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    int q = __float2int_rn(val * id);
    if (q > 127) {
        q = 127;
    } else if (q < -127) {
        q = -127;
    }
    dst->qs[lane] = static_cast<signed char>(q);
    if (lane == 0u) {
        dst->d_f16 = tandem_f32_to_f16(d);
    }
}

TANDEM_DEVICE_INLINE unsigned long long tandem_kv_slot_q8_block_base(
    int phys_block,
    int kv_head,
    int slot,
    int num_kv_heads,
    int blocks_per_head
) {
    return ((((static_cast<unsigned long long>(phys_block) * static_cast<unsigned long long>(num_kv_heads))
              + static_cast<unsigned long long>(kv_head))
             * static_cast<unsigned long long>(TANDEM_KV_BLOCK_SIZE)
             + static_cast<unsigned long long>(slot))
            * static_cast<unsigned long long>(blocks_per_head));
}

// Quantizes each row's FP32 K and V heads [num_kv_heads, head_dim] into Q8_0 blocks inside
// the 16-token paged KV cache. Reads each row's pos from device memory (CUDA-Graph-safe).
// One warp per (kv_head, q8_block). Launch with gridDim.y = rows, blockDim.x = 128 or 256.
extern "C" __global__ void kv_cache_write_q8_0(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    const int* __restrict__ block_tables,
    const unsigned int* __restrict__ row_table,
    unsigned int table_stride,
    const int* __restrict__ pos_ptr,
    int num_kv_heads,
    int head_dim
) {
    const unsigned int row = blockIdx.y;
    const int pos = pos_ptr[row];
    if (pos < 0 || num_kv_heads <= 0 || head_dim <= 0 || (head_dim & 31) != 0) {
        return;
    }
    const int logical_block = pos / TANDEM_KV_BLOCK_SIZE;
    const int slot = pos % TANDEM_KV_BLOCK_SIZE;
    const int phys_block =
        tandem_row_block_table(block_tables, row_table, table_stride, row)[logical_block];
    if (phys_block < 0) {
        return;
    }

    const int blocks_per_head = head_dim >> 5;
    const int total_warps = num_kv_heads * blocks_per_head;
    const unsigned int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int warp_idx = static_cast<int>(global_tid >> 5u);
    const unsigned int lane = threadIdx.x & 31u;
    if (warp_idx >= total_warps) {
        return;
    }

    const int kv_head = warp_idx / blocks_per_head;
    const int blk_in_head = warp_idx % blocks_per_head;
    const unsigned long long elem_idx =
        (static_cast<unsigned long long>(row) * num_kv_heads + kv_head) * static_cast<unsigned long long>(head_dim)
        + static_cast<unsigned long long>(blk_in_head << 5)
        + static_cast<unsigned long long>(lane);
    const unsigned long long dst_blk =
        tandem_kv_slot_q8_block_base(phys_block, kv_head, slot, num_kv_heads, blocks_per_head)
        + static_cast<unsigned long long>(blk_in_head);

    kv_block_q8_0* k_dst = reinterpret_cast<kv_block_q8_0*>(k_cache) + dst_blk;
    kv_block_q8_0* v_dst = reinterpret_cast<kv_block_q8_0*>(v_cache) + dst_blk;
    tandem_store_kv_q8_0_warp(k_in[elem_idx], lane, k_dst);
    tandem_store_kv_q8_0_warp(v_in[elem_idx], lane, v_dst);
}

// ============================================================================
// Attention over the paged KV cache.
// ============================================================================

// Cache formats. `load` fetches 8 consecutive elements (`d` is a multiple of 8) of one cached head
// vector, and `unpack` converts them. Splitting the two lets a kernel issue all of a block's loads
// before it waits for the first one.
struct KvF16 {
    typedef uint4 Raw;

    TANDEM_DEVICE_INLINE static Raw load(const void* cache, unsigned long long slot, int head_dim, int d) {
        const unsigned short* p = static_cast<const unsigned short*>(cache);
        return *reinterpret_cast<const uint4*>(p + slot * head_dim + d);
    }
    // FP16 elements 2i and 2i + 1 in `words[i]`.
    TANDEM_DEVICE_INLINE static void to_f16(const Raw& r, unsigned int* words) {
        words[0] = r.x;
        words[1] = r.y;
        words[2] = r.z;
        words[3] = r.w;
    }
    TANDEM_DEVICE_INLINE static void unpack(const Raw& r, float* out) {
        const unsigned int words[4] = {r.x, r.y, r.z, r.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            out[2 * i] = tandem_f16_to_f32(static_cast<unsigned short>(words[i] & 0xFFFFu));
            out[2 * i + 1] = tandem_f16_to_f32(static_cast<unsigned short>(words[i] >> 16u));
        }
    }
    template <int RUN>
    TANDEM_DEVICE_INLINE static void words(
        const void* cache, unsigned long long base, int slot, int head_dim, int d, bool used, unsigned int (*w)[2]
    ) {
        #pragma unroll
        for (int i = 0; i < RUN; i += 8) {
            to_f16(used && d + i < head_dim ? load(cache, base + slot, head_dim, d + i) : Raw(), w[i / 4]);
        }
    }
    template <int RUN>
    struct SharedCopy {
        TANDEM_DEVICE_INLINE void begin(
            const void* cache, unsigned long long base, int slot, int head_dim, int d, bool used, unsigned int* to
        ) {
            #pragma unroll
            for (int i = 0; i < RUN; i += 8) {
                if (used && d + i < head_dim) {
                    const unsigned short* from = static_cast<const unsigned short*>(cache) + (base + slot) * head_dim + d + i;
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                        "r"(static_cast<unsigned int>(__cvta_generic_to_shared(to + i / 2))), "l"(from));
                } else {
                    *reinterpret_cast<uint4*>(to + i / 2) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        TANDEM_DEVICE_INLINE void finish(unsigned int*) const { TANDEM_ASYNC_WAIT(); }
    };
};

struct KvQ8_0 {
    struct Raw {
        unsigned short scale;
        unsigned short pairs[4];
    };

    TANDEM_DEVICE_INLINE static Raw load(const void* cache, unsigned long long slot, int head_dim, int d) {
        const kv_block_q8_0* block = static_cast<const kv_block_q8_0*>(cache) + slot * (head_dim >> 5) + (d >> 5);
        const unsigned short* q = reinterpret_cast<const unsigned short*>(block->qs + (d & 31));
        Raw r;
        r.scale = block->d_f16;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            r.pairs[i] = q[i];
        }
        return r;
    }
    TANDEM_DEVICE_INLINE static void unpack(const Raw& r, float* out) {
        const float scale = tandem_f16_to_f32(r.scale);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const short pair = static_cast<short>(r.pairs[i]);
            out[2 * i] = scale * static_cast<float>(static_cast<signed char>(pair & 0xFF));
            out[2 * i + 1] = scale * static_cast<float>(pair >> 8);
        }
    }
    template <int RUN>
    struct Run {
        unsigned int raw[RUN / 4 + 1];
        unsigned int scale;
        unsigned int shift;
        unsigned int mask;

        TANDEM_DEVICE_INLINE void load(
            const void* cache, unsigned long long base, int slot, int head_dim, int d, bool used
        ) {
            mask = used ? 0xffffffffu : 0u;
            d &= mask;
            const kv_block_q8_0* block =
                static_cast<const kv_block_q8_0*>(cache) + (base + (slot & mask)) * (head_dim >> 5) + (d >> 5);
            scale = block->d_f16 * 0x00010001u;
            const unsigned long long at = reinterpret_cast<unsigned long long>(block->qs + (d & 31));
            shift = static_cast<unsigned int>(at & 2ull) * 8u;
            const unsigned int* aligned = reinterpret_cast<const unsigned int*>(at & ~3ull);
            #pragma unroll
            for (int i = 0; i < RUN / 4; ++i) {
                raw[i] = aligned[i];
            }
            raw[RUN / 4] = *reinterpret_cast<const unsigned short*>(at + RUN - 2);
        }
        TANDEM_DEVICE_INLINE uint2 four(int i) const {
            const unsigned int bytes = __funnelshift_r(raw[i], raw[i + 1], shift);
            return make_uint2(
                mask & tandem_scale_bytes_f16(bytes, 0x4140u, scale), mask & tandem_scale_bytes_f16(bytes, 0x4342u, scale));
        }
    };
    template <int RUN>
    TANDEM_DEVICE_INLINE static void words(
        const void* cache, unsigned long long base, int slot, int head_dim, int d, bool used, unsigned int (*w)[2]
    ) {
        Run<RUN> run;
        run.load(cache, base, slot, head_dim, d, used);
        #pragma unroll
        for (int i = 0; i < RUN / 4; ++i) {
            const uint2 four = run.four(i);
            w[i][0] = four.x;
            w[i][1] = four.y;
        }
    }
    template <int RUN>
    struct SharedCopy {
        Run<RUN> run;

        TANDEM_DEVICE_INLINE void begin(
            const void* cache, unsigned long long base, int slot, int head_dim, int d, bool used, unsigned int*
        ) {
            run.load(cache, base, slot, head_dim, d, used);
        }
        TANDEM_DEVICE_INLINE void finish(unsigned int* to) const {
            #pragma unroll
            for (int i = 0; i < RUN / 4; ++i) {
                *reinterpret_cast<uint2*>(to + i * 2) = run.four(i);
            }
        }
    };
};

// Sums `acc` over the 16 slots of a warp and scatters the result. Each step swaps half of what is
// left with a partner, so a lane ends with N / 16 elements starting at the returned index.
template <int N>
TANDEM_DEVICE_INLINE int tandem_reduce_scatter_slots(float (&acc)[N], int lane) {
    int first = 0;
    #pragma unroll
    for (int step = 1; step <= 4; ++step) {
        const int n = N >> step;
        const bool upper = ((lane >> step) & 1) != 0;
        #pragma unroll
        for (int j = 0; j < N / 2; ++j) {
            if (j < n) {
                const float send = upper ? acc[j] : acc[j + n];
                const float keep = upper ? acc[j + n] : acc[j];
                acc[j] = keep + __shfl_xor_sync(0xffffffffu, send, 1 << step);
            }
        }
        first += upper ? n : 0;
    }
    return first;
}

// Attention of one query row and head per CTA. A warp takes one 16-slot KV block at a time: lanes
// 2s and 2s+1 own slot s and split its head vector. Every lane runs its own online softmax, and
// the lanes and warps merge once at the end.
template <class Kv, int MAX_DIM>
TANDEM_DEVICE_INLINE void tandem_attend_row(
    const unsigned short* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const int* __restrict__ block_table,
    unsigned short* __restrict__ out,
    int kv_len,
    int kv_head,
    int num_kv_heads,
    int head_dim,
    float scale,
    float softcap
) {
    constexpr int HALF = MAX_DIM / 2;
    constexpr int CHUNKS = HALF / 8;
    __shared__ float s_q[MAX_DIM];
    __shared__ float s_out[TANDEM_MAX_WARPS_PER_BLOCK][MAX_DIM];
    __shared__ float s_max[TANDEM_MAX_WARPS_PER_BLOCK];
    __shared__ float s_sum[TANDEM_MAX_WARPS_PER_BLOCK];

    const int tid = static_cast<int>(threadIdx.x);
    const int threads = static_cast<int>(blockDim.x);
    const int warps = threads >> 5;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slot = lane >> 1;
    const int d0 = (lane & 1) * (head_dim >> 1);
    const int chunks = head_dim >> 4;

    for (int d = tid; d < head_dim; d += threads) {
        s_q[d] = tandem_f16_to_f32(q[d]);
    }
    __syncthreads();

    float acc[HALF];
    #pragma unroll
    for (int j = 0; j < HALF; ++j) {
        acc[j] = 0.0f;
    }
    float m = __int_as_float(0xff800000);  // -infinity
    float l = 0.0f;

    const int num_blocks = (kv_len + TANDEM_KV_BLOCK_SIZE - 1) / TANDEM_KV_BLOCK_SIZE;
    for (int block = warp; block < num_blocks; block += warps) {
        const unsigned long long cached_slot =
            (static_cast<unsigned long long>(block_table[block]) * num_kv_heads + kv_head) * TANDEM_KV_BLOCK_SIZE
            + slot;
        const bool valid = block * TANDEM_KV_BLOCK_SIZE + slot < kv_len;

        typename Kv::Raw k_raw[CHUNKS], v_raw[CHUNKS];
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            if (valid && c < chunks) {
                k_raw[c] = Kv::load(k_cache, cached_slot, head_dim, d0 + c * 8);
                v_raw[c] = Kv::load(v_cache, cached_slot, head_dim, d0 + c * 8);
            }
        }
        float dot = 0.0f;
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            if (valid && c < chunks) {
                float k[8];
                Kv::unpack(k_raw[c], k);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dot += s_q[d0 + c * 8 + i] * k[i];
                }
            }
        }
        float score = (dot + __shfl_xor_sync(0xffffffffu, dot, 1)) * scale;
        if (!valid) {
            continue;
        }
        if (softcap > 0.0f) {
            score = softcap * tanhf(score / softcap);
        }

        const float m_new = fmaxf(m, score);
        const float alpha = expf(m - m_new);
        const float p = expf(score - m_new);
        m = m_new;
        l = l * alpha + p;
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            if (c < chunks) {
                float v[8];
                Kv::unpack(v_raw[c], v);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[c * 8 + i] = acc[c * 8 + i] * alpha + p * v[i];
                }
            }
        }
    }

    // Rescale every lane to the row's maximum. A lane that saw no slot has m = -inf and weight 0.
    const float warp_max = tandem_warp_reduce_max_all(m);
    if (lane == 0) {
        s_max[warp] = warp_max;
    }
    __syncthreads();
    float row_max = s_max[0];
    for (int w = 1; w < warps; ++w) {
        row_max = fmaxf(row_max, s_max[w]);
    }
    const float weight = expf(m - row_max);
    float sum = l * weight;
    #pragma unroll
    for (int offset = 2; offset <= 16; offset <<= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    }
    #pragma unroll
    for (int j = 0; j < HALF; ++j) {
        acc[j] *= weight;
    }
    const int first = tandem_reduce_scatter_slots(acc, lane);
    if (lane == 0) {
        s_sum[warp] = sum;
    }
    #pragma unroll
    for (int j = 0; j < HALF / 16; ++j) {
        if (first + j < (head_dim >> 1)) {
            s_out[warp][d0 + first + j] = acc[j];
        }
    }
    __syncthreads();

    float row_sum = 0.0f;
    for (int w = 0; w < warps; ++w) {
        row_sum += s_sum[w];
    }
    const float inv_sum = 1.0f / row_sum;
    for (int d = tid; d < head_dim; d += threads) {
        float value = 0.0f;
        for (int w = 0; w < warps; ++w) {
            value += s_out[w][d];
        }
        out[d] = tandem_f32_to_f16(value * inv_sum);
    }
}

// Launch with gridDim = (num_q_heads, rows, 1) and blockDim.x a multiple of 32 up to 256. Row r
// attends to the first seq_len_ptr[r] >= 1 positions of its block table. Rows of one sequence are
// causal as long as all their K/V slots are written before this kernel runs. head_dim must be a
// multiple of 16 (32 for Q8_0) and at most MAX_DIM.
#define TANDEM_PAGED_GQA_ROW(NAME, KV, MAX_DIM)                                                      \
    extern "C" __global__ void NAME(                                                                 \
        const unsigned short* __restrict__ q,                                                        \
        const void* __restrict__ k_cache,                                                            \
        const void* __restrict__ v_cache,                                                            \
        const int* __restrict__ block_tables,                                                        \
        const unsigned int* __restrict__ row_table,                                                  \
        unsigned int table_stride,                                                                   \
        const int* __restrict__ seq_len_ptr,                                                         \
        unsigned short* __restrict__ out,                                                            \
        int num_q_heads,                                                                             \
        int num_kv_heads,                                                                            \
        int head_dim,                                                                                \
        float scale,                                                                                 \
        float softcap                                                                                \
    ) {                                                                                              \
        const int q_head = static_cast<int>(blockIdx.x);                                             \
        const unsigned int row = blockIdx.y;                                                         \
        const unsigned long long offset =                                                            \
            (static_cast<unsigned long long>(row) * num_q_heads + q_head) * head_dim;                \
        tandem_attend_row<KV, MAX_DIM>(                                                              \
            q + offset, k_cache, v_cache,                                                            \
            tandem_row_block_table(block_tables, row_table, table_stride, row), out + offset,        \
            seq_len_ptr[row], (q_head * num_kv_heads) / num_q_heads, num_kv_heads, head_dim, scale,  \
            softcap);                                                                                \
    }

TANDEM_PAGED_GQA_ROW(paged_gqa_row_f16_d64, KvF16, 64)
TANDEM_PAGED_GQA_ROW(paged_gqa_row_f16_d128, KvF16, 128)
TANDEM_PAGED_GQA_ROW(paged_gqa_row_f16_d256, KvF16, 256)
TANDEM_PAGED_GQA_ROW(paged_gqa_row_q8_0_d64, KvQ8_0, 64)
TANDEM_PAGED_GQA_ROW(paged_gqa_row_q8_0_d128, KvQ8_0, 128)
TANDEM_PAGED_GQA_ROW(paged_gqa_row_q8_0_d256, KvQ8_0, 256)

// ============================================================================
// Attention for many rows of one sequence, on Tensor Cores.
// ============================================================================

// Up to 64 rows that share a block table. Mirrors `AttentionTile` in src/ops/gpu.rs.
struct AttentionTile {
    unsigned int first_row;
    unsigned int rows;
    unsigned int table;
    unsigned int max_len;  // longest seq_len of its rows
};

// c[16 x 8] += a[16 x 16] * b[16 x 8]. Fragments follow the PTX ISA tables for mma.m16n8k16: with
// group = lane / 4 and quad = lane % 4, a lane holds A rows {group, group + 8} at columns
// 2 * quad + {0, 1, 8, 9}, B column `group` at the same rows, and C rows {group, group + 8} at
// columns 2 * quad + {0, 1}.
TANDEM_DEVICE_INLINE void tandem_mma_f16_k16(float* c, const unsigned int* a, unsigned int b0, unsigned int b1) {
    float d[4];
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
    c[0] = d[0];
    c[1] = d[1];
    c[2] = d[2];
    c[3] = d[3];
}

TANDEM_DEVICE_INLINE float tandem_quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

TANDEM_DEVICE_INLINE float tandem_quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}

template <int CHUNKS>
struct TileRows {
    int len[2];
    float m[2];
    float l[2];
    float acc[CHUNKS][4];

    TANDEM_DEVICE_INLINE void clear() {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            m[r] = TANDEM_NO_SCORE;
            l[r] = 0.0f;
        }
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[c][i] = 0.0f;
            }
        }
    }

    TANDEM_DEVICE_INLINE void rescale(float first, float second) {
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            acc[c][0] *= first;
            acc[c][1] *= first;
            acc[c][2] *= second;
            acc[c][3] *= second;
        }
    }

    template <int BLOCKS>
    TANDEM_DEVICE_INLINE void weigh(
        const float (&scores)[BLOCKS * 2][4], int start, float scale, float largest_weight, unsigned int (&p)[BLOCKS][4]
    ) {
        const int quad = static_cast<int>(threadIdx.x & 3u);
        float alpha[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float s[BLOCKS * 4];
            float top = TANDEM_NO_SCORE;
            #pragma unroll
            for (int i = 0; i < BLOCKS * 4; ++i) {
                const int slot = start + (i >> 1) * 8 + quad * 2 + (i & 1);
                s[i] = slot < len[r] ? scores[i >> 1][r * 2 + (i & 1)] * scale : __int_as_float(0xff800000);
                top = fmaxf(top, s[i]);
            }
            const float m_new = fmaxf(m[r], tandem_quad_max(top));
            alpha[r] = expf(m[r] - m_new);
            m[r] = m_new;
            float sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < BLOCKS * 4; i += 2) {
                const unsigned int pair = tandem_pack_f16(
                    expf(s[i] - m_new) * largest_weight, expf(s[i + 1] - m_new) * largest_weight);
                p[i >> 2][r + (i & 2)] = pair;
                sum += tandem_f16_pair_sum(pair);
            }
            l[r] = l[r] * alpha[r] + tandem_quad_sum(sum);
        }
        if (__any_sync(0xffffffffu, alpha[0] != 1.0f || alpha[1] != 1.0f)) {
            rescale(alpha[0], alpha[1]);
        }
    }
};

TANDEM_DEVICE_INLINE void tandem_mma_f16_sum16(unsigned int* c, const unsigned int* a, unsigned int b0, unsigned int b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

TANDEM_DEVICE_INLINE void tandem_add_f16_pairs(float* sums, const unsigned int* pairs) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        sums[i] += tandem_f16_to_f32(static_cast<unsigned short>(pairs[i >> 1] >> ((i & 1) * 16)));
    }
}

template <int DIM>
TANDEM_DEVICE_INLINE void tandem_query_fragment(
    unsigned int (&frag)[DIM / 16][4], int r, const unsigned short* q, int first_dim, int stride, int head_dim
) {
    #pragma unroll
    for (int c = 0; c < DIM / 16; ++c) {
        const int d = first_dim + c * stride;
        const bool used = q != nullptr && d < head_dim;
        frag[c][r] = used ? *reinterpret_cast<const unsigned int*>(q + d) : 0u;
        frag[c][r + 2] = used ? *reinterpret_cast<const unsigned int*>(q + d + 2) : 0u;
    }
}

#define TANDEM_TILE_THREADS 128
#define TANDEM_TILE_SLOTS 32
#define TANDEM_TILE_BLOCKS (TANDEM_TILE_SLOTS / TANDEM_KV_BLOCK_SIZE)
#define TANDEM_TILE_CHUNKS_PER_SUM 2
#define TANDEM_TILE_LARGEST_WEIGHT (1.0f / TANDEM_TILE_SLOTS)
#define TANDEM_TILE_QUERY_SCALE 0.015625f
#define TANDEM_TILE_QUERY_SCALE_F16X2 0x24002400u

template <int DIM>
struct TileShared {
    unsigned int words[TANDEM_TILE_SLOTS][DIM / 2 + 4];
};

struct TileCache {
    const int* block_table;
    int max_len;
    int kv_head;
    int num_kv_heads;
    int head_dim;
};

template <class Kv, int DIM>
struct TileFill {
    static constexpr int RUN = TANDEM_TILE_SLOTS * DIM / TANDEM_TILE_THREADS;
    typename Kv::template SharedCopy<RUN> copy;

    TANDEM_DEVICE_INLINE static int slot() { return static_cast<int>(threadIdx.x) * RUN / DIM; }
    TANDEM_DEVICE_INLINE static int dim() { return static_cast<int>(threadIdx.x) * RUN % DIM; }
    TANDEM_DEVICE_INLINE static unsigned int* target(TileShared<DIM>& shared) {
        return &shared.words[slot()][dim() / 2];
    }
    TANDEM_DEVICE_INLINE static int phys_block(const TileCache& cache, int start) {
        const int at = start + slot();
        return at < cache.max_len ? cache.block_table[at / TANDEM_KV_BLOCK_SIZE] : 0;
    }
    TANDEM_DEVICE_INLINE void begin(
        const void* values, const TileCache& cache, int phys, int start, TileShared<DIM>& shared
    ) {
        // A slot past the last row may hold anything, and even weight 0 times NaN is NaN.
        const bool used = start + slot() < cache.max_len && dim() < cache.head_dim;
        const unsigned long long base =
            (static_cast<unsigned long long>(phys) * cache.num_kv_heads + cache.kv_head) * TANDEM_KV_BLOCK_SIZE;
        copy.begin(
            values, base, slot() % TANDEM_KV_BLOCK_SIZE, cache.head_dim, dim(), used, target(shared));
    }
    TANDEM_DEVICE_INLINE void finish(TileShared<DIM>& shared) const { copy.finish(target(shared)); }
};

template <int DIM>
TANDEM_DEVICE_INLINE void tandem_tile_score(
    const unsigned int (&q)[DIM / 16][4], const TileShared<DIM>& keys, float (&scores)[TANDEM_TILE_BLOCKS * 2][4]
) {
    const int group = static_cast<int>((threadIdx.x & 31u) >> 2);
    const int quad = static_cast<int>(threadIdx.x & 3u);
    #pragma unroll
    for (int b = 0; b < TANDEM_TILE_BLOCKS * 2; ++b) {
        const unsigned int* k_row = keys.words[b * 8 + group] + quad * 2;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            scores[b][i] = 0.0f;
        }
        #pragma unroll
        for (int first = 0; first < DIM / 16; first += TANDEM_TILE_CHUNKS_PER_SUM) {
            unsigned int sum[2] = {0u, 0u};
            #pragma unroll
            for (int c = first; c < first + TANDEM_TILE_CHUNKS_PER_SUM; ++c) {
                const uint2 k = *reinterpret_cast<const uint2*>(k_row + c * 8);
                tandem_mma_f16_sum16(sum, q[c], k.x, k.y);
            }
            tandem_add_f16_pairs(scores[b], sum);
        }
    }
}

template <int DIM>
TANDEM_DEVICE_INLINE void tandem_tile_gather(
    const unsigned int (&p)[TANDEM_TILE_BLOCKS][4], const TileShared<DIM>& values, float (&acc)[DIM / 8][4]
) {
    const int group = static_cast<int>((threadIdx.x & 31u) >> 2);
    const int quad = static_cast<int>(threadIdx.x & 3u);
    #pragma unroll
    for (int t = 0; t < DIM / 32; ++t) {
        unsigned int sums[4][2] = {};
        #pragma unroll
        for (int b = 0; b < TANDEM_TILE_BLOCKS; ++b) {
            unsigned int v[4][2];
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int slot = b * TANDEM_KV_BLOCK_SIZE + quad * 2 + (s & 1) + (s >> 1) * 8;
                const uint2 four = *reinterpret_cast<const uint2*>(&values.words[slot][t * 16 + group * 2]);
                v[s][0] = four.x;
                v[s][1] = four.y;
            }
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                const unsigned int pick = (d & 1) ? 0x7632u : 0x5410u;
                tandem_mma_f16_sum16(
                    sums[d], p[b], __byte_perm(v[0][d >> 1], v[1][d >> 1], pick),
                    __byte_perm(v[2][d >> 1], v[3][d >> 1], pick));
            }
        }
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            tandem_add_f16_pairs(acc[t * 4 + d], sums[d]);
        }
    }
}

template <class Kv, int DIM>
TANDEM_DEVICE_INLINE void tandem_tile_attend_slots(
    TileRows<DIM / 8>& rows, const unsigned int (&q)[DIM / 16][4], const void* k_cache, const void* v_cache,
    const TileCache& cache, float scale
) {
    typedef TileFill<Kv, DIM> Fill;
    __shared__ __align__(16) TileShared<DIM> s_k;
    __shared__ __align__(16) TileShared<DIM> s_v;
    Fill keys, values;
    int phys = Fill::phys_block(cache, 0);
    int phys_next = Fill::phys_block(cache, TANDEM_TILE_SLOTS);
    keys.begin(k_cache, cache, phys, 0, s_k);
    for (int start = 0; start < cache.max_len; start += TANDEM_TILE_SLOTS) {
        const int phys_ahead = Fill::phys_block(cache, start + 2 * TANDEM_TILE_SLOTS);
        keys.finish(s_k);
        __syncthreads();
        values.begin(v_cache, cache, phys, start, s_v);
        float scores[TANDEM_TILE_BLOCKS * 2][4];
        tandem_tile_score<DIM>(q, s_k, scores);
        unsigned int p[TANDEM_TILE_BLOCKS][4];
        rows.template weigh<TANDEM_TILE_BLOCKS>(scores, start, scale / TANDEM_TILE_QUERY_SCALE, TANDEM_TILE_LARGEST_WEIGHT, p);
        values.finish(s_v);
        __syncthreads();
        phys = phys_next;
        phys_next = phys_ahead;
        keys.begin(k_cache, cache, phys, start + TANDEM_TILE_SLOTS, s_k);
        tandem_tile_gather<DIM>(p, s_v, rows.acc);
    }
    TANDEM_ASYNC_WAIT();
}

// Attention of one tile and one head per CTA of 4 warps with 16 rows each. The CTA loads each KV
// block into shared memory once and every warp folds it into its own rows.
template <class Kv, int DIM>
TANDEM_DEVICE_INLINE void tandem_attend_tile(
    const unsigned short* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const int* __restrict__ seq_len,
    unsigned short* __restrict__ out,
    int tile_rows,
    int row_stride,
    const TileCache& cache,
    float scale
) {
    const int quad = static_cast<int>(threadIdx.x & 3u);
    const int first = static_cast<int>(threadIdx.x >> 5) * 16 + static_cast<int>((threadIdx.x & 31u) >> 2);
    TileRows<DIM / 8> rows;
    rows.clear();
    unsigned int q_frag[DIM / 16][4];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = first + r * 8;
        const bool present = row < tile_rows;
        rows.len[r] = present ? seq_len[row] : 1;
        tandem_query_fragment<DIM>(
            q_frag, r, present ? q + static_cast<unsigned long long>(row) * row_stride : nullptr, quad * 4, 16, cache.head_dim);
    }
    #pragma unroll
    for (int i = 0; i < DIM / 4; ++i) {
        unsigned int& pair = q_frag[i >> 2][i & 3];
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(pair) : "r"(pair), "r"(TANDEM_TILE_QUERY_SCALE_F16X2));
    }
    tandem_tile_attend_slots<Kv, DIM>(rows, q_frag, k_cache, v_cache, cache, scale);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = first + (i >> 1) * 8;
        const float inv_sum = 1.0f / rows.l[i >> 1];
        #pragma unroll
        for (int c = 0; c < DIM / 8; c += 2) {
            const int d = (c >> 2) * 32 + (quad * 2 + (i & 1)) * 4 + (c & 2);
            if (row < tile_rows && d < cache.head_dim) {
                *reinterpret_cast<unsigned int*>(out + static_cast<unsigned long long>(row) * row_stride + d) =
                    tandem_pack_f16(rows.acc[c][i] * inv_sum, rows.acc[c + 1][i] * inv_sum);
            }
        }
    }
}

// Launch with gridDim = (num_q_heads, tiles, 1) and blockDim.x = 128. Same K/V contract as the
// row kernels.
#define TANDEM_PAGED_GQA_TILE(NAME, KV, MAX_DIM)                                                     \
    extern "C" __global__ void NAME(                                                                 \
        const unsigned short* __restrict__ q,                                                        \
        const void* __restrict__ k_cache,                                                            \
        const void* __restrict__ v_cache,                                                            \
        const int* __restrict__ block_tables,                                                        \
        const AttentionTile* __restrict__ tiles,                                                     \
        unsigned int table_stride,                                                                   \
        const int* __restrict__ seq_len_ptr,                                                         \
        unsigned short* __restrict__ out,                                                            \
        int num_q_heads,                                                                             \
        int num_kv_heads,                                                                            \
        int head_dim,                                                                                \
        float scale                                                                                  \
    ) {                                                                                              \
        const int q_head = static_cast<int>(blockIdx.x);                                             \
        const AttentionTile tile = tiles[blockIdx.y];                                                \
        const int row_stride = num_q_heads * head_dim;                                               \
        const unsigned long long offset =                                                            \
            static_cast<unsigned long long>(tile.first_row) * row_stride + q_head * head_dim;        \
        tandem_attend_tile<KV, MAX_DIM>(                                                             \
            q + offset, k_cache, v_cache, seq_len_ptr + tile.first_row, out + offset,                \
            static_cast<int>(tile.rows), row_stride,                                                 \
            TileCache{                                                                               \
                block_tables + static_cast<unsigned long long>(tile.table) * table_stride,           \
                static_cast<int>(tile.max_len), (q_head * num_kv_heads) / num_q_heads, num_kv_heads,  \
                head_dim},                                                                           \
            scale);                                                                                  \
    }

TANDEM_PAGED_GQA_TILE(paged_gqa_tile_f16_d64, KvF16, 64)
TANDEM_PAGED_GQA_TILE(paged_gqa_tile_f16_d128, KvF16, 128)
TANDEM_PAGED_GQA_TILE(paged_gqa_tile_q8_0_d64, KvQ8_0, 64)
TANDEM_PAGED_GQA_TILE(paged_gqa_tile_q8_0_d128, KvQ8_0, 128)

struct SplitWork {
    const unsigned short* q;
    const void* k_cache;
    const void* v_cache;
    const int* block_table;
    const int* seq_len;
    unsigned short* out;
    float* partials;
    int rows;
    int kv_head;
    int num_q_heads;
    int num_kv_heads;
    int head_dim;
    float scale;
    int longer_than;
    int up_to;

    TANDEM_DEVICE_INLINE bool takes(int row) const {
        return seq_len[row] > longer_than && seq_len[row] <= up_to;
    }
};

template <class Kv, int DIM>
struct SplitBlock {
    static constexpr int CHUNKS = DIM / 8;
    unsigned int k[2][CHUNKS / 2][2];
    unsigned int v[4][CHUNKS / 4][2];

    TANDEM_DEVICE_INLINE void load(const SplitWork& work, int phys_block, int start, int max_len) {
        const int lane = static_cast<int>(threadIdx.x & 31u);
        const int group = lane >> 2;
        const int quad = lane & 3;
        const unsigned long long base =
            (static_cast<unsigned long long>(phys_block) * work.num_kv_heads + work.kv_head) * TANDEM_KV_BLOCK_SIZE;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int slot = group + half * 8;
            const int d = quad * (DIM / 4);
            const bool used = d < work.head_dim && start + slot < max_len;
            Kv::template words<DIM / 4>(work.k_cache, base, slot, work.head_dim, d, used, k[half]);
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int slot = quad * 2 + (s & 1) + (s >> 1) * 8;
            const int d = group * CHUNKS;
            const bool used = d < work.head_dim && start + slot < max_len;
            Kv::template words<CHUNKS>(work.v_cache, base, slot, work.head_dim, d, used, v[s]);
        }
    }

    TANDEM_DEVICE_INLINE void attend(
        TileRows<CHUNKS>& rows, const unsigned int (&q)[DIM / 16][4], int start, float scale
    ) const {
        float scores[2][4] = {};
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            #pragma unroll
            for (int c = 0; c < CHUNKS / 2; ++c) {
                tandem_mma_f16_k16(scores[half], q[c], k[half][c][0], k[half][c][1]);
            }
        }
        unsigned int p[1][4];
        rows.template weigh<1>(scores, start, scale, TANDEM_WEIGHT_SCALE, p);
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            const unsigned int pick = (c & 1) ? 0x7632u : 0x5410u;
            const int w = c / 4;
            const int half = (c / 2) & 1;
            tandem_mma_f16_k16(
                rows.acc[c], p[0], __byte_perm(v[0][w][half], v[1][w][half], pick),
                __byte_perm(v[2][w][half], v[3][w][half], pick));
        }
    }
};

template <class Kv, int DIM>
TANDEM_DEVICE_INLINE void tandem_split_attend_blocks(
    TileRows<DIM / 8>& rows, const unsigned int (&q)[DIM / 16][4], const SplitWork& work, int first, int step,
    int num_blocks, int max_len
) {
    if (first >= num_blocks) {
        return;
    }
    SplitBlock<Kv, DIM> now, next;
    int phys_next = first + step < num_blocks ? work.block_table[first + step] : 0;
    now.load(work, work.block_table[first], first * TANDEM_KV_BLOCK_SIZE, max_len);
    for (int block = first; block < num_blocks; block += step) {
        const int ahead = block + 2 * step;
        const int phys_ahead = ahead < num_blocks ? work.block_table[ahead] : 0;
        if (block + step < num_blocks) {
            next.load(work, phys_next, (block + step) * TANDEM_KV_BLOCK_SIZE, max_len);
        }
        now.attend(rows, q, block * TANDEM_KV_BLOCK_SIZE, work.scale);
        now = next;
        phys_next = phys_ahead;
    }
}

#define TANDEM_SPLIT_STREAMS 4
#define TANDEM_PARTIAL_COUNTERS 1024

template <int CHUNKS>
struct SplitShare {
    static constexpr int COUNT = CHUNKS / TANDEM_SPLIT_STREAMS;
    float top[2];
    float sum[2];
    float acc[COUNT][4];

    TANDEM_DEVICE_INLINE void start() {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            top[r] = TANDEM_NO_SCORE;
            sum[r] = 0.0f;
        }
        #pragma unroll
        for (int c = 0; c < COUNT; ++c) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[c][i] = 0.0f;
            }
        }
    }

    TANDEM_DEVICE_INLINE void raise(const float4& state) {
        top[0] = fmaxf(top[0], state.x);
        top[1] = fmaxf(top[1], state.y);
    }

    TANDEM_DEVICE_INLINE void add(const float4& state, const float4* from) {
        const float first = expf(state.x - top[0]);
        const float second = expf(state.y - top[1]);
        sum[0] = fmaf(state.z, first, sum[0]);
        sum[1] = fmaf(state.w, second, sum[1]);
        #pragma unroll
        for (int c = 0; c < COUNT; ++c) {
            const float4 a = from[c * 32];
            acc[c][0] = fmaf(a.x, first, acc[c][0]);
            acc[c][1] = fmaf(a.y, first, acc[c][1]);
            acc[c][2] = fmaf(a.z, second, acc[c][2]);
            acc[c][3] = fmaf(a.w, second, acc[c][3]);
        }
    }
};

template <int CHUNKS, int GROUPS>
TANDEM_DEVICE_INLINE void tandem_split_merge_streams(const TileRows<CHUNKS>& rows, SplitShare<CHUNKS>& share) {
    constexpr int STREAMS = TANDEM_SPLIT_STREAMS;
    __shared__ __align__(16) float4 s_state[GROUPS][STREAMS][32];
    __shared__ __align__(16) float4 s_acc[GROUPS][STREAMS][CHUNKS][32];
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int group = warp % GROUPS;
    const int stream = warp / GROUPS;
    s_state[group][stream][lane] = make_float4(rows.m[0], rows.m[1], rows.l[0], rows.l[1]);
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        s_acc[group][stream][c][lane] = make_float4(rows.acc[c][0], rows.acc[c][1], rows.acc[c][2], rows.acc[c][3]);
    }
    __syncthreads();
    share.start();
    #pragma unroll
    for (int s = 0; s < STREAMS; ++s) {
        share.raise(s_state[group][s][lane]);
    }
    #pragma unroll
    for (int s = 0; s < STREAMS; ++s) {
        share.add(s_state[group][s][lane], &s_acc[group][s][stream * SplitShare<CHUNKS>::COUNT][lane]);
    }
}

template <int CHUNKS, int GROUPS>
TANDEM_DEVICE_INLINE bool tandem_split_merge_parts(SplitShare<CHUNKS>& share, float* partials) {
    constexpr int STATE = 32 * (CHUNKS + 1);
    __shared__ bool s_last;
    const int parts = static_cast<int>(gridDim.x);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int group = static_cast<int>(threadIdx.x >> 5) % GROUPS;
    const int stream = static_cast<int>(threadIdx.x >> 5) / GROUPS;
    const int own = (1 + stream * SplitShare<CHUNKS>::COUNT) * 32;
    unsigned int* counter = reinterpret_cast<unsigned int*>(partials) + blockIdx.y;
    float4* all = reinterpret_cast<float4*>(partials + TANDEM_PARTIAL_COUNTERS)
        + (static_cast<unsigned long long>(blockIdx.y) * parts * GROUPS + group) * STATE + lane;
    float4* mine = all + static_cast<unsigned long long>(blockIdx.x) * GROUPS * STATE;
    if (stream == 0) {
        mine[0] = make_float4(share.top[0], share.top[1], share.sum[0], share.sum[1]);
    }
    #pragma unroll
    for (int c = 0; c < SplitShare<CHUNKS>::COUNT; ++c) {
        mine[own + c * 32] = make_float4(share.acc[c][0], share.acc[c][1], share.acc[c][2], share.acc[c][3]);
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        s_last = atomicAdd(counter, 1u) == static_cast<unsigned int>(parts - 1);
        if (s_last) {
            atomicExch(counter, 0u);
        }
        __threadfence();
    }
    __syncthreads();
    if (!s_last) {
        return false;
    }
    share.start();
    for (int part = 0; part < parts; ++part) {
        share.raise(all[static_cast<unsigned long long>(part) * GROUPS * STATE]);
    }
    for (int part = 0; part < parts; ++part) {
        const float4* from = all + static_cast<unsigned long long>(part) * GROUPS * STATE;
        share.add(from[0], from + own);
    }
    return true;
}

template <int DIM>
struct SplitQueries {
    unsigned int frag[DIM / 16][4];
    unsigned short* out[2];

    TANDEM_DEVICE_INLINE void load(const SplitWork& work, int first, int* len) {
        const int quad = static_cast<int>(threadIdx.x & 3u);
        const int ratio = work.num_q_heads / work.num_kv_heads;
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int vector = first + r * 8;
            const int row = vector / ratio;
            const bool present = row < work.rows && work.takes(row);
            const unsigned long long at = present
                ? (static_cast<unsigned long long>(row) * work.num_q_heads + work.kv_head * ratio + vector % ratio)
                    * work.head_dim
                : 0ull;
            len[r] = present ? work.seq_len[row] : 1;
            out[r] = present ? work.out + at : nullptr;
            tandem_query_fragment<DIM>(frag, r, present ? work.q + at : nullptr, quad * (DIM / 4), 4, work.head_dim);
        }
    }

    TANDEM_DEVICE_INLINE void store(const SplitShare<DIM / 8>& share, int stream, int head_dim) const {
        constexpr int COUNT = SplitShare<DIM / 8>::COUNT;
        const int quad = static_cast<int>(threadIdx.x & 3u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = i >> 1;
            const float inv_sum = 1.0f / share.sum[r];
            #pragma unroll
            for (int c = 0; c < COUNT; c += 2) {
                const int d = (quad * 2 + (i & 1)) * (DIM / 8) + stream * COUNT + c;
                if (out[r] != nullptr && d < head_dim) {
                    *reinterpret_cast<unsigned int*>(out[r] + d) =
                        tandem_pack_f16(share.acc[c][i] * inv_sum, share.acc[c + 1][i] * inv_sum);
                }
            }
        }
    }
};

template <class Kv, int DIM, int GROUPS>
TANDEM_DEVICE_INLINE void tandem_attend_split(const SplitWork& work) {
    constexpr int CHUNKS = DIM / 8;
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int stream = warp / GROUPS;
    const int step = static_cast<int>(gridDim.x) * TANDEM_SPLIT_STREAMS;

    int max_len = 0;
    for (int row = 0; row < work.rows; ++row) {
        max_len = work.takes(row) ? max(max_len, work.seq_len[row]) : max_len;
    }
    if (max_len == 0) {
        return;
    }
    TileRows<CHUNKS> rows;
    rows.clear();
    SplitQueries<DIM> queries;
    queries.load(work, (warp % GROUPS) * 16 + static_cast<int>((threadIdx.x & 31u) >> 2), rows.len);
    tandem_split_attend_blocks<Kv, DIM>(
        rows, queries.frag, work, static_cast<int>(blockIdx.x) * TANDEM_SPLIT_STREAMS + stream, step,
        (max_len + TANDEM_KV_BLOCK_SIZE - 1) / TANDEM_KV_BLOCK_SIZE, max_len);

    SplitShare<CHUNKS> share;
    tandem_split_merge_streams<CHUNKS, GROUPS>(rows, share);
    if (gridDim.x > 1 && !tandem_split_merge_parts<CHUNKS, GROUPS>(share, work.partials)) {
        return;
    }
    queries.store(share, stream, work.head_dim);
}

#define TANDEM_PAGED_GQA_SPLIT(NAME, KV, DIM, GROUPS)                                                \
    extern "C" __global__ void NAME(                                                                 \
        const unsigned short* __restrict__ q,                                                        \
        const void* __restrict__ k_cache,                                                            \
        const void* __restrict__ v_cache,                                                            \
        const int* __restrict__ block_tables,                                                        \
        const unsigned int* __restrict__ row_table,                                                  \
        unsigned int table_stride,                                                                   \
        const int* __restrict__ seq_len_ptr,                                                         \
        unsigned short* __restrict__ out,                                                            \
        int num_q_heads,                                                                             \
        int num_kv_heads,                                                                            \
        int head_dim,                                                                                \
        float scale,                                                                                 \
        float* partials,                                                                             \
        int rows,                                                                                    \
        int tile_rows,                                                                               \
        int longer_than,                                                                             \
        int up_to                                                                                    \
    ) {                                                                                              \
        const int first = static_cast<int>(blockIdx.y) / num_kv_heads * tile_rows;                   \
        const unsigned long long offset =                                                            \
            static_cast<unsigned long long>(first) * num_q_heads * head_dim;                         \
        tandem_attend_split<KV, DIM, GROUPS>(SplitWork{                                              \
            q + offset, k_cache, v_cache,                                                            \
            tandem_row_block_table(block_tables, row_table, table_stride, first),                    \
            seq_len_ptr + first, out + offset, partials, min(tile_rows, rows - first),               \
            static_cast<int>(blockIdx.y) % num_kv_heads, num_q_heads, num_kv_heads, head_dim, scale,   \
            longer_than, up_to});                                                                    \
    }

TANDEM_PAGED_GQA_SPLIT(paged_gqa_split_f16_d64, KvF16, 64, 1)
TANDEM_PAGED_GQA_SPLIT(paged_gqa_split_f16_d128, KvF16, 128, 1)
TANDEM_PAGED_GQA_SPLIT(paged_gqa_split_q8_0_d64, KvQ8_0, 64, 1)
TANDEM_PAGED_GQA_SPLIT(paged_gqa_split_q8_0_d128, KvQ8_0, 128, 1)
