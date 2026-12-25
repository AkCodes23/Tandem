#ifndef TANDEM_COMMON_CUH
#define TANDEM_COMMON_CUH

#define TANDEM_WARP_SIZE 32u
#define TANDEM_DEFAULT_BLOCK_SIZE 256u
#define TANDEM_DEVICE_INLINE __device__ __forceinline__

TANDEM_DEVICE_INLINE unsigned int tandem_div_ceil_u32(unsigned int n, unsigned int d) {
    return (n + d - 1u) / d;
}

TANDEM_DEVICE_INLINE unsigned long long tandem_global_tid_1d() {
    return static_cast<unsigned long long>(blockIdx.x) * static_cast<unsigned long long>(blockDim.x)
         + static_cast<unsigned long long>(threadIdx.x);
}

TANDEM_DEVICE_INLINE unsigned long long tandem_global_stride_1d() {
    return static_cast<unsigned long long>(gridDim.x) * static_cast<unsigned long long>(blockDim.x);
}

// Block table of batch row `row`. `row_table` maps rows to tables of `table_stride` entries inside
// `tables`; a null `row_table` means every row uses the first table.
TANDEM_DEVICE_INLINE const int* tandem_row_block_table(
    const int* tables,
    const unsigned int* row_table,
    unsigned int table_stride,
    unsigned int row
) {
    if (row_table == nullptr) {
        return tables;
    }
    return tables + static_cast<unsigned long long>(row_table[row]) * table_stride;
}

#define TANDEM_ACT_UNIT_BYTES 1152u
#define TANDEM_ACT_SCALES 1024u
#define TANDEM_ACT_SUMS 1088u
#define TANDEM_QUIET_NAN_F32 __int_as_float(0x7fc00000)

TANDEM_DEVICE_INLINE bool tandem_is_nonfinite_f32(float v) {
    return (__float_as_uint(v) & 0x7F800000u) == 0x7F800000u;
}

TANDEM_DEVICE_INLINE float tandem_abs_or_inf(float v) {
    return tandem_is_nonfinite_f32(v) ? __int_as_float(0x7f800000) : fabsf(v);
}

TANDEM_DEVICE_INLINE float tandem_half_to_float(unsigned int h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(static_cast<unsigned short>(h)));
    return f;
}

TANDEM_DEVICE_INLINE unsigned short tandem_float_to_half(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

TANDEM_DEVICE_INLINE unsigned int tandem_act_units(unsigned int cols) {
    return (cols + 127u) >> 7u;
}

TANDEM_DEVICE_INLINE float tandem_swiglu(float gate, float up) {
    return gate / (1.0f + expf(-gate)) * up;
}

struct TandemActBlock {
    unsigned int row;
    unsigned int block;
};

TANDEM_DEVICE_INLINE TandemActBlock tandem_act_block(unsigned int rows, unsigned int cols) {
    const unsigned int per_row = tandem_act_units(cols) * 4u;
    const unsigned int index = blockIdx.x * (blockDim.x >> 5u) + (threadIdx.x >> 5u);
    return TandemActBlock{index / per_row, index % per_row};
}

TANDEM_DEVICE_INLINE void tandem_store_act_byte(
    unsigned char* unit, unsigned int part, unsigned int col, unsigned int lane, int q
) {
    const unsigned int slot = ((part >> 1u) * 32u + col * 4u + ((lane >> 2u) & 3u)) * 4u + (part & 1u) * 2u + (lane >> 4u);
    unit[slot * 4u + (lane & 3u)] = static_cast<unsigned char>(static_cast<signed char>(q));
}

TANDEM_DEVICE_INLINE void tandem_store_act_scale(
    unsigned char* unit, unsigned int part, unsigned int col, float d, int sum
) {
    const unsigned short d_half = tandem_float_to_half(d);
    reinterpret_cast<unsigned short*>(unit + TANDEM_ACT_SCALES)[(col >> 1u) * 8u + part * 2u + (col & 1u)] = d_half;
    reinterpret_cast<unsigned short*>(unit + TANDEM_ACT_SUMS)[col * 4u + part] =
        tandem_float_to_half(tandem_half_to_float(d_half) * static_cast<float>(sum));
}

TANDEM_DEVICE_INLINE void tandem_store_act_block(
    void* out, float value, unsigned int row, unsigned int block, unsigned int cols
) {
    const unsigned int lane = threadIdx.x & 31u;
    const bool bad = __ballot_sync(0xFFFFFFFFu, tandem_is_nonfinite_f32(value)) != 0u;
    float amax = fabsf(value);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
    }
    const float d = bad ? TANDEM_QUIET_NAN_F32 : (amax / 127.0f);
    const float id = (d != 0.0f && !bad) ? (1.0f / d) : 0.0f;
    int q = bad ? 0 : __float2int_rn(value * id);
    q = (q > 127) ? 127 : (q < -127) ? -127 : q;
    int sum = q;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, offset);
    }

    const unsigned int col = row & 7u;
    const unsigned int part = block & 3u;
    unsigned char* unit = reinterpret_cast<unsigned char*>(out)
        + (static_cast<unsigned long long>(row >> 3u) * tandem_act_units(cols) + (block >> 2u)) * TANDEM_ACT_UNIT_BYTES;
    tandem_store_act_byte(unit, part, col, lane, q);
    if (lane == 0u) {
        tandem_store_act_scale(unit, part, col, d, sum);
    }
}

template <int COUNT, int WARPS>
TANDEM_DEVICE_INLINE void tandem_largest_of_blocks(float (&largest)[COUNT], int group, int quad) {
    __shared__ float s_largest[WARPS][COUNT][4];
    const int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int i = 0; i < COUNT; ++i) {
        #pragma unroll
        for (int offset = 16; offset > 2; offset >>= 1) {
            largest[i] = fmaxf(largest[i], __shfl_xor_sync(0xFFFFFFFFu, largest[i], offset));
        }
        if (group == 0) {
            s_largest[warp][i][quad] = largest[i];
        }
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < COUNT; ++i) {
        largest[i] = fmaxf(largest[i], s_largest[warp ^ 1][i][quad]);
    }
}

template <int COUNT, int WARPS>
TANDEM_DEVICE_INLINE void tandem_sums_of_blocks(int (&sum)[COUNT], int group, int quad) {
    __shared__ int s_sum[WARPS][COUNT][4];
    const int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int i = 0; i < COUNT; ++i) {
        #pragma unroll
        for (int offset = 16; offset > 2; offset >>= 1) {
            sum[i] += __shfl_xor_sync(0xFFFFFFFFu, sum[i], offset);
        }
        if (group == 0) {
            s_sum[warp][i][quad] = sum[i];
        }
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < COUNT; ++i) {
        sum[i] += s_sum[warp ^ 1][i][quad];
    }
}

template <int TILES, int WARPS>
TANDEM_DEVICE_INLINE void tandem_store_act_blocks(
    unsigned char* out, const float (&values)[TILES][4], unsigned int gate, unsigned int row0, unsigned int cols,
    unsigned int n_rows, int group, int quad
) {
    constexpr int COUNT = TILES * 2;
    float scale[COUNT];
    #pragma unroll
    for (int i = 0; i < COUNT; ++i) {
        scale[i] = fmaxf(
            tandem_abs_or_inf(values[i >> 1][i & 1]),
            tandem_abs_or_inf(values[i >> 1][(i & 1) + 2]));
    }
    tandem_largest_of_blocks<COUNT, WARPS>(scale, group, quad);
    int q[COUNT][2];
    int sum[COUNT];
    #pragma unroll
    for (int i = 0; i < COUNT; ++i) {
        const bool bad = tandem_is_nonfinite_f32(scale[i]);
        const float d = bad ? TANDEM_QUIET_NAN_F32 : (scale[i] / 127.0f);
        scale[i] = d;
        const float id = (d != 0.0f && !bad) ? (1.0f / d) : 0.0f;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            q[i][h] = bad ? 0 : max(-127, min(127, __float2int_rn(values[i >> 1][(i & 1) + h * 2] * id)));
        }
        sum[i] = q[i][0] + q[i][1];
    }
    tandem_sums_of_blocks<COUNT, WARPS>(sum, group, quad);
    if (gate >= (cols >> 4u)) {
        return;
    }
    const unsigned int part = (gate >> 1u) & 3u;
    const unsigned long long tile_bytes = static_cast<unsigned long long>(tandem_act_units(cols)) * TANDEM_ACT_UNIT_BYTES;
    #pragma unroll
    for (int i = 0; i < COUNT; ++i) {
        const unsigned int col = quad * 2 + (i & 1);
        const unsigned int row = row0 + (i >> 1) * 8 + col;
        if (row >= n_rows) {
            continue;
        }
        unsigned char* unit = out + (row >> 3u) * tile_bytes + (gate >> 3u) * TANDEM_ACT_UNIT_BYTES;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            tandem_store_act_byte(unit, part, col, (gate & 1u) * 16u + group + h * 8, q[i][h]);
        }
        if (group == 0 && (gate & 1u) == 0u) {
            tandem_store_act_scale(unit, part, col, scale[i], sum[i]);
        }
    }
}

#endif
