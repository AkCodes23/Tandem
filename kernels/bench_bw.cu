#include "common.cuh"

TANDEM_DEVICE_INLINE float4 tandem_ldcg_f4(const float4* ptr) {
    float4 v;
    asm volatile(
        "ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(ptr)
    );
    return v;
}

TANDEM_DEVICE_INLINE float tandem_warp_reduce_sum(float val) {
    const unsigned int mask = 0xffffffffu;
    val += __shfl_down_sync(mask, val, 16);
    val += __shfl_down_sync(mask, val, 8);
    val += __shfl_down_sync(mask, val, 4);
    val += __shfl_down_sync(mask, val, 2);
    val += __shfl_down_sync(mask, val, 1);
    return val;
}

TANDEM_DEVICE_INLINE void tandem_block_reduce_write(float val, float* __restrict__ block_sums) {
    __shared__ float warp_sums[32];
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int warp_id = threadIdx.x >> 5;
    const unsigned int num_warps = (blockDim.x + 31u) >> 5;

    val = tandem_warp_reduce_sum(val);
    if (lane == 0u) {
        warp_sums[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0u) {
        val = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        val = tandem_warp_reduce_sum(val);
        if (lane == 0u) {
            block_sums[blockIdx.x] = val;
        }
    }
}

extern "C" __global__ void fill_pattern_f4(
    float4* __restrict__ dst,
    unsigned long long num_vec4
) {
    const unsigned long long stride = tandem_global_stride_1d();
    for (unsigned long long i = tandem_global_tid_1d(); i < num_vec4; i += stride) {
        if ((i & 1ULL) == 0ULL) {
            dst[i] = make_float4(0.25f, 0.50f, 0.75f, 1.00f);
        } else {
            dst[i] = make_float4(1.25f, 1.50f, 1.75f, 2.00f);
        }
    }
}

extern "C" __global__ void zero_f4(
    float4* __restrict__ dst,
    unsigned long long num_vec4
) {
    const unsigned long long stride = tandem_global_stride_1d();
    const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (unsigned long long i = tandem_global_tid_1d(); i < num_vec4; i += stride) {
        dst[i] = z;
    }
}

extern "C" __global__ void vram_read_f4(
    const float4* __restrict__ src,
    float* __restrict__ block_sums,
    unsigned long long num_vec4
) {
    const unsigned long long stride = tandem_global_stride_1d();
    const unsigned long long stride4 = stride * 4ULL;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    float sum3 = 0.0f;

    unsigned long long i = tandem_global_tid_1d();
    for (; i + stride * 3ULL < num_vec4; i += stride4) {
        const float4 v0 = src[i];
        const float4 v1 = src[i + stride];
        const float4 v2 = src[i + stride * 2ULL];
        const float4 v3 = src[i + stride * 3ULL];
        sum0 += (v0.x + v0.y) + (v0.z + v0.w);
        sum1 += (v1.x + v1.y) + (v1.z + v1.w);
        sum2 += (v2.x + v2.y) + (v2.z + v2.w);
        sum3 += (v3.x + v3.y) + (v3.z + v3.w);
    }
    for (; i < num_vec4; i += stride) {
        const float4 v = src[i];
        sum0 += (v.x + v.y) + (v.z + v.w);
    }

    tandem_block_reduce_write((sum0 + sum1) + (sum2 + sum3), block_sums);
}

extern "C" __global__ void vram_copy_f4(
    const float4* __restrict__ src,
    float4* __restrict__ dst,
    unsigned long long num_vec4
) {
    const unsigned long long stride = tandem_global_stride_1d();
    const unsigned long long stride4 = stride * 4ULL;
    unsigned long long i = tandem_global_tid_1d();
    for (; i + stride * 3ULL < num_vec4; i += stride4) {
        const float4 v0 = src[i];
        const float4 v1 = src[i + stride];
        const float4 v2 = src[i + stride * 2ULL];
        const float4 v3 = src[i + stride * 3ULL];
        dst[i] = v0;
        dst[i + stride] = v1;
        dst[i + stride * 2ULL] = v2;
        dst[i + stride * 3ULL] = v3;
    }
    for (; i < num_vec4; i += stride) {
        dst[i] = src[i];
    }
}

extern "C" __global__ void l2_read_f4(
    const float4* __restrict__ src,
    float* __restrict__ block_sums,
    unsigned long long num_vec4,
    unsigned int iters
) {
    const unsigned long long tid = tandem_global_tid_1d();
    const unsigned long long stride = tandem_global_stride_1d();
    const unsigned long long stride4 = stride * 4ULL;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    float sum3 = 0.0f;

    for (unsigned int iter = 0u; iter < iters; ++iter) {
        unsigned long long i = tid;
        for (; i + stride * 3ULL < num_vec4; i += stride4) {
            const float4 v0 = tandem_ldcg_f4(src + i);
            const float4 v1 = tandem_ldcg_f4(src + i + stride);
            const float4 v2 = tandem_ldcg_f4(src + i + stride * 2ULL);
            const float4 v3 = tandem_ldcg_f4(src + i + stride * 3ULL);
            sum0 += (v0.x + v0.y) + (v0.z + v0.w);
            sum1 += (v1.x + v1.y) + (v1.z + v1.w);
            sum2 += (v2.x + v2.y) + (v2.z + v2.w);
            sum3 += (v3.x + v3.y) + (v3.z + v3.w);
        }
        for (; i < num_vec4; i += stride) {
            const float4 v = tandem_ldcg_f4(src + i);
            sum0 += (v.x + v.y) + (v.z + v.w);
        }
    }

    tandem_block_reduce_write((sum0 + sum1) + (sum2 + sum3), block_sums);
}

extern "C" __global__ void tiny_add_scalar(
    float* __restrict__ x,
    float delta
) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        x[0] += delta;
    }
}
