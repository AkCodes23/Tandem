#include "common.cuh"

extern "C" __global__ void array_add_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    unsigned long long n
) {
    const unsigned long long stride = tandem_global_stride_1d();
    for (unsigned long long i = tandem_global_tid_1d(); i < n; i += stride) {
        out[i] = a[i] + b[i];
    }
}
