#include "common.cuh"

#define TOP_K 16u
#define TOP_K_THREADS 256u
#define WALK_WARPS 16u
#define NEGATIVE_INFINITY_BITS 0xFF800000u

typedef unsigned long long u64;

struct DraftRequest {
    unsigned int token;
    unsigned int position;
    unsigned int table;
    unsigned int mask_token;
};

struct DraftTile {
    unsigned int first_row;
    unsigned int rows;
    unsigned int table;
    unsigned int max_len;
};

extern "C" __global__ void dflash_begin(
    const DraftRequest* __restrict__ request, unsigned int* __restrict__ token_ids,
    unsigned int* __restrict__ positions, unsigned int* __restrict__ seq_lens,
    unsigned int* __restrict__ row_table, DraftTile* __restrict__ tile,
    unsigned int* __restrict__ anchor, unsigned int rows
) {
    const unsigned int row = threadIdx.x;
    if (row >= rows) {
        return;
    }
    const DraftRequest r = *request;
    token_ids[row] = row == 0u ? r.token : r.mask_token;
    positions[row] = r.position + row;
    seq_lens[row] = r.position + rows;
    row_table[row] = r.table;
    if (row == 0u) {
        *tile = DraftTile{0u, rows, r.table, r.position + rows};
        *anchor = r.token;
    }
}

extern "C" __global__ void dflash_capture(
    const float* __restrict__ x, void* __restrict__ out, unsigned int rows, unsigned int cols,
    unsigned int slot, unsigned int slots
) {
    const TandemActBlock at = tandem_act_block(rows, cols);
    if (at.row >= rows) {
        return;
    }
    const unsigned int col = at.block * 32u + (threadIdx.x & 31u);
    const float value = x[static_cast<u64>(at.row) * cols + col];
    tandem_store_act_block(out, value, at.row, at.block + slot * (cols >> 5u), slots * cols);
}

struct BlockConv {
    const float* hidden;
    const float* dynamic;
    const float* base;
    unsigned int cols;
    unsigned int taps;
    unsigned int group;
    unsigned int side;

    TANDEM_DEVICE_INLINE float at(unsigned int row, unsigned int col) const {
        const unsigned int groups = cols / group;
        const float* row_dynamic = dynamic + static_cast<u64>(row) * 2u * taps * groups;
        float sum = 0.0f;
        for (unsigned int tap = 0; tap < taps && tap <= row; ++tap) {
            const unsigned int index = side * taps + tap;
            const float weight = row_dynamic[index * groups + col / group] + base[index * cols + col];
            sum += weight * hidden[static_cast<u64>(row - tap) * cols + col];
        }
        return sum;
    }
};

extern "C" __global__ void dflash_conv_acts(
    const float* __restrict__ hidden, const float* __restrict__ dynamic, const float* __restrict__ base,
    void* __restrict__ out, unsigned int rows, unsigned int cols, unsigned int taps, unsigned int group
) {
    const TandemActBlock at = tandem_act_block(rows, cols);
    if (at.row >= rows) {
        return;
    }
    const BlockConv conv{hidden, dynamic, base, cols, taps, group, 0u};
    const unsigned int col = at.block * 32u + (threadIdx.x & 31u);
    tandem_store_act_block(out, conv.at(at.row, col), at.row, at.block, cols);
}

extern "C" __global__ void dflash_conv_add(
    const float* __restrict__ hidden, const float* __restrict__ dynamic, const float* __restrict__ base,
    float* __restrict__ x, unsigned int rows, unsigned int cols, unsigned int taps, unsigned int group
) {
    const unsigned int row = blockIdx.y;
    const unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows && col < cols) {
        const BlockConv conv{hidden, dynamic, base, cols, taps, group, 1u};
        x[static_cast<u64>(row) * cols + col] += conv.at(row, col);
    }
}

TANDEM_DEVICE_INLINE u64 candidate_key(float value, unsigned int index) {
    if (value != value) {
        return 0ull;
    }
    const int bits = __float_as_int(value + 0.0f);
    const unsigned int order =
        bits < 0 ? ~static_cast<unsigned int>(bits) : static_cast<unsigned int>(bits) | 0x80000000u;
    return (static_cast<u64>(order) << 32u) | static_cast<u64>(~index);
}

TANDEM_DEVICE_INLINE float candidate_value(u64 key) {
    const unsigned int order = static_cast<unsigned int>(key >> 32u);
    return __int_as_float(static_cast<int>((order & 0x80000000u) != 0u ? order & 0x7FFFFFFFu : ~order));
}

TANDEM_DEVICE_INLINE u64 block_max(u64 key, u64* warp_best) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const u64 other = __shfl_xor_sync(0xFFFFFFFFu, key, offset);
        key = other > key ? other : key;
    }
    if ((threadIdx.x & 31u) == 0u) {
        warp_best[threadIdx.x >> 5u] = key;
    }
    __syncthreads();
    u64 best = 0ull;
    #pragma unroll
    for (unsigned int w = 0; w < TOP_K_THREADS / 32u; ++w) {
        best = warp_best[w] > best ? warp_best[w] : best;
    }
    __syncthreads();
    return best;
}

extern "C" __global__ void dflash_candidates(
    const float* __restrict__ logits, unsigned int* __restrict__ tokens, float* __restrict__ values,
    unsigned int rows, unsigned int vocab
) {
    __shared__ u64 warp_best[TOP_K_THREADS / 32u];
    const unsigned int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const float* row_logits = logits + static_cast<u64>(row) * vocab;
    u64 kept[TOP_K];
    for (unsigned int k = 0; k < TOP_K; ++k) {
        kept[k] = 0ull;
    }
    for (unsigned int c = threadIdx.x; c < vocab; c += TOP_K_THREADS) {
        const u64 key = candidate_key(row_logits[c], c);
        if (key <= kept[TOP_K - 1u]) {
            continue;
        }
        unsigned int k = TOP_K - 1u;
        for (; k > 0u && kept[k - 1u] < key; --k) {
            kept[k] = kept[k - 1u];
        }
        kept[k] = key;
    }
    unsigned int next = 0u;
    for (unsigned int k = 0; k < TOP_K; ++k) {
        const u64 mine = next < TOP_K ? kept[next] : 0ull;
        const u64 best = block_max(mine, warp_best);
        next += (mine == best && best != 0ull) ? 1u : 0u;
        if (threadIdx.x == 0u) {
            tokens[row * TOP_K + k] = best == 0ull ? 0u : ~static_cast<unsigned int>(best);
            values[row * TOP_K + k] = best == 0ull ? __int_as_float(static_cast<int>(NEGATIVE_INFINITY_BITS)) : candidate_value(best);
        }
    }
}

extern "C" __global__ void dflash_walk(
    const unsigned int* __restrict__ tokens, const float* __restrict__ values,
    const float* __restrict__ previous, const float* __restrict__ next, const float* __restrict__ gate,
    unsigned int* __restrict__ out_tokens, float* __restrict__ out_chances, unsigned int steps,
    unsigned int rank
) {
    __shared__ float scores[WALK_WARPS];
    const unsigned int candidate = threadIdx.x >> 5u;
    const unsigned int lane = threadIdx.x & 31u;
    unsigned int from = 0u;
    for (unsigned int step = 0; step < steps; ++step) {
        const float* p = previous + static_cast<u64>(from) * rank;
        const float* n = next + static_cast<u64>(step * TOP_K + candidate) * rank;
        const float* g = gate + static_cast<u64>(step) * rank;
        float sum = 0.0f;
        for (unsigned int r = lane; r < rank; r += 32u) {
            sum += p[r] * g[r] * n[r];
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, offset);
        }
        if (lane == 0u) {
            scores[candidate] = sum + values[step * TOP_K + candidate];
        }
        __syncthreads();
        unsigned int best = 0u;
        for (unsigned int k = 1; k < TOP_K; ++k) {
            best = scores[k] > scores[best] ? k : best;
        }
        if (threadIdx.x == 0u) {
            float total = 0.0f;
            for (unsigned int k = 0; k < TOP_K; ++k) {
                total += expf(scores[k] - scores[best]);
            }
            out_tokens[step] = tokens[step * TOP_K + best];
            out_chances[step] = 1.0f / total;
        }
        __syncthreads();
        from = 1u + step * TOP_K + best;
    }
}
