#include "common.cuh"

typedef unsigned long long u64;

#define NIBBLES 0x0F0F0F0Fu
#define GROUP_OUTS 16
#define PARTS 4

TANDEM_DEVICE_INLINE unsigned int sub_bytes(unsigned int v, unsigned int bias) {
    return ((v | 0x80808080u) - bias) ^ 0x80808080u;
}

TANDEM_DEVICE_INLINE float byte_to_float(unsigned int word, int index) {
    return static_cast<float>((word >> (index * 8)) & 0xFFu);
}

TANDEM_DEVICE_INLINE unsigned int spread_bits(unsigned int v) {
    return ((v & 1u) << 4u) | ((v & 2u) << 11u) | ((v & 4u) << 18u) | ((v & 8u) << 25u);
}

template <class T>
TANDEM_DEVICE_INLINE T load_at(const unsigned char* p, u64 offset) {
    return *reinterpret_cast<const T*>(p + offset);
}

TANDEM_DEVICE_INLINE void mma_k32(int* c, const unsigned int* a, unsigned int b0, unsigned int b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}

TANDEM_DEVICE_INLINE void mma_k16(int* c, unsigned int a0, unsigned int a1, unsigned int b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5},{%6},{%7,%7,%7,%7};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(0));
}

TANDEM_DEVICE_INLINE void mma_f16_k8(float* c, unsigned int a0, unsigned int a1, unsigned int b0) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5},{%6},{%7,%7,%7,%7};"
        : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
        : "r"(a0), "r"(a1), "r"(b0), "f"(0.0f));
}

struct Lane {
    int id;
    int group;
    int quad;
};

TANDEM_DEVICE_INLINE unsigned int chunks_of(unsigned int in_dim) {
    return (in_dim + 63u) >> 6u;
}

template <int TILES>
struct ActChunk {
    uint4 values[TILES];
    uint2 scales[TILES];
};

template <int TILES>
struct Acts {
    const unsigned char* tile[TILES];
    bool idle[TILES];
    unsigned int chunks;

    TANDEM_DEVICE_INLINE void init(
        const void* x, unsigned int row0, unsigned int n_rows, unsigned int in_dim, const Lane& l
    ) {
        const u64 stride = static_cast<u64>(tandem_act_units(in_dim)) * TANDEM_ACT_UNIT_BYTES;
        const unsigned int first = row0 >> 3u;
        const unsigned int last = (n_rows - 1u) >> 3u;
        #pragma unroll
        for (int t = 0; t < TILES; ++t) {
            const unsigned int index = first + t < last ? first + t : last;
            tile[t] = reinterpret_cast<const unsigned char*>(x) + index * stride;
            idle[t] = TILES <= 4 && index * 8u + l.group >= n_rows;
        }
        chunks = chunks_of(in_dim);
    }
    TANDEM_DEVICE_INLINE void load(unsigned int chunk, const Lane& l, ActChunk<TILES>* out) const {
        const unsigned int c = chunk < chunks ? chunk : chunks - 1u;
        const u64 unit = static_cast<u64>(c >> 1u) * TANDEM_ACT_UNIT_BYTES;
        #pragma unroll
        for (int t = 0; t < TILES; ++t) {
            out->values[t] = make_uint4(0u, 0u, 0u, 0u);
            if (!idle[t]) {
                out->values[t] = load_at<uint4>(tile[t], unit + ((c & 1u) * 32u + l.id) * 16u);
            }
            out->scales[t] = load_at<uint2>(tile[t], unit + TANDEM_ACT_SCALES + l.quad * 16u + (c & 1u) * 8u);
        }
    }
    TANDEM_DEVICE_INLINE unsigned int sums(int t, unsigned int chunk, const Lane& l) const {
        const u64 unit = static_cast<u64>(chunk >> 1u) * TANDEM_ACT_UNIT_BYTES;
        return load_at<unsigned int>(tile[t], unit + TANDEM_ACT_SUMS + l.group * 8u + (chunk & 1u) * 4u);
    }
};

TANDEM_DEVICE_INLINE void add_scaled(float* acc, const int* c, const float* row_scale, unsigned int d_pair) {
    const float d0 = tandem_half_to_float(d_pair & 0xFFFFu);
    const float d1 = tandem_half_to_float(d_pair >> 16u);
    acc[0] = __fmaf_rn(row_scale[0], __fmul_rn(d0, static_cast<float>(c[0])), acc[0]);
    acc[1] = __fmaf_rn(row_scale[0], __fmul_rn(d1, static_cast<float>(c[1])), acc[1]);
    acc[2] = __fmaf_rn(row_scale[1], __fmul_rn(d0, static_cast<float>(c[2])), acc[2]);
    acc[3] = __fmaf_rn(row_scale[1], __fmul_rn(d1, static_cast<float>(c[3])), acc[3]);
}

struct PackedQ4_K {
    static constexpr unsigned int CHUNKS = 4;
    static constexpr unsigned int BYTES = 2304;
    uint4 q[4];
    uint4 head[2];

    TANDEM_DEVICE_INLINE void load(const unsigned char* p, const Lane& l) {
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            q[ch] = load_at<uint4>(p, (ch * 32 + l.id) * 16);
        }
        head[0] = load_at<uint4>(p, 2048 + l.group * 16);
        head[1] = load_at<uint4>(p, 2048 + (l.group + 8) * 16);
    }

    template <int TILES>
    TANDEM_DEVICE_INLINE void subtract_mins(
        const Acts<TILES>& x, unsigned int chunk, const Lane& l, float (&acc)[TILES][4]
    ) const {
        unsigned int mins[2];
        float dmin[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint4 h = head[r];
            dmin[r] = tandem_half_to_float(h.x >> 16u);
            const unsigned int m = (l.quad < 2) ? (h.z & 0x3F3F3F3Fu)
                                                : (((h.w >> 4u) & NIBBLES) | ((h.z >> 2u) & 0x30303030u));
            const int first = (l.quad & 1) * 2;
            mins[r] = static_cast<unsigned int>(tandem_float_to_half(byte_to_float(m, first)))
                | (static_cast<unsigned int>(tandem_float_to_half(byte_to_float(m, first + 1))) << 16u);
        }
        #pragma unroll
        for (int t = 0; t < TILES; ++t) {
            float c[4];
            mma_f16_k8(c, mins[0], mins[1], x.sums(t, chunk + l.quad, l));
            acc[t][0] = __fmaf_rn(-dmin[0], c[0], acc[t][0]);
            acc[t][1] = __fmaf_rn(-dmin[0], c[1], acc[t][1]);
            acc[t][2] = __fmaf_rn(-dmin[1], c[2], acc[t][2]);
            acc[t][3] = __fmaf_rn(-dmin[1], c[3], acc[t][3]);
        }
    }

    template <int TILES>
    TANDEM_DEVICE_INLINE void add_chunk(
        int ch, const ActChunk<TILES>& x, const Lane& l, float (&acc)[TILES][4]
    ) const {
        const unsigned int packed[4] = {q[ch].x, q[ch].y, q[ch].z, q[ch].w};
        unsigned int lo[4], hi[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            lo[i] = packed[i] & NIBBLES;
            hi[i] = (packed[i] >> 4u) & NIBBLES;
        }
        float scale_lo[2], scale_hi[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint4 h = head[r];
            const float d = tandem_half_to_float(h.x & 0xFFFFu);
            const unsigned int bits = (ch < 2) ? (h.y & 0x3F3F3F3Fu) : ((h.w & NIBBLES) | ((h.y >> 2u) & 0x30303030u));
            scale_lo[r] = __fmul_rn(d, byte_to_float(bits, (ch & 1) * 2));
            scale_hi[r] = __fmul_rn(d, byte_to_float(bits, (ch & 1) * 2 + 1));
        }
        #pragma unroll
        for (int t = 0; t < TILES; ++t) {
            int c[4];
            mma_k32(c, lo, x.values[t].x, x.values[t].y);
            add_scaled(acc[t], c, scale_lo, x.scales[t].x);
            mma_k32(c, hi, x.values[t].z, x.values[t].w);
            add_scaled(acc[t], c, scale_hi, x.scales[t].y);
        }
    }
};

struct PackedQ6_K {
    static constexpr unsigned int CHUNKS = 4;
    static constexpr unsigned int BYTES = 3360;
    uint4 low[4];
    uint4 high[2];
    uint4 scale_bytes[2];
    unsigned short d_half[2];

    TANDEM_DEVICE_INLINE void load(const unsigned char* p, const Lane& l) {
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            low[ch] = load_at<uint4>(p, (ch * 32 + l.id) * 16);
        }
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            high[half] = load_at<uint4>(p, 2048 + (half * 32 + l.id) * 16);
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            scale_bytes[r] = load_at<uint4>(p, 3072 + (l.group + r * 8) * 16);
            d_half[r] = load_at<unsigned short>(p, 3328 + (l.group + r * 8) * 2);
        }
    }

    template <int TILES>
    TANDEM_DEVICE_INLINE void subtract_mins(const Acts<TILES>&, unsigned int, const Lane&, float (&)[TILES][4]) const {}

    TANDEM_DEVICE_INLINE unsigned int scale_word(int r, int ch) const {
        const uint4 v = scale_bytes[r];
        return (ch == 0) ? v.x : (ch == 1) ? v.y : (ch == 2) ? v.z : v.w;
    }

    template <int TILES>
    TANDEM_DEVICE_INLINE void add_chunk(
        int ch, const ActChunk<TILES>& x, const Lane& l, float (&acc)[TILES][4]
    ) const {
        const float d[2] = {tandem_half_to_float(d_half[0]), tandem_half_to_float(d_half[1])};
        const int half = ch >> 1;
        const unsigned int hi_bits[4] = {high[half].x, high[half].y, high[half].z, high[half].w};
        unsigned int a[2][4];
        int split[2][2][2];
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int j = (ch & 1) * 2 + s;
            const uint4 word = low[half * 2 + (j & 1)];
            const unsigned int lo_bits[4] = {word.x, word.y, word.z, word.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                a[s][i] = sub_bytes(
                    ((lo_bits[i] >> ((j >> 1) * 4)) & NIBBLES) | (((hi_bits[i] >> (j * 2)) & 0x03030303u) << 4u),
                    0x20202020u);
            }
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const unsigned int bits = scale_word(r, ch) >> (s * 16);
                split[s][r][0] = static_cast<signed char>(bits & 0xFFu);
                split[s][r][1] = static_cast<signed char>((bits >> 8u) & 0xFFu);
            }
        }
        #pragma unroll
        for (int t = 0; t < TILES; ++t) {
            const unsigned int b[2][2] = {{x.values[t].x, x.values[t].y}, {x.values[t].z, x.values[t].w}};
            const unsigned int xd[2] = {x.scales[t].x, x.scales[t].y};
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int c0[4], c1[4];
                mma_k16(c0, a[s][0], a[s][1], b[s][0]);
                mma_k16(c1, a[s][2], a[s][3], b[s][1]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    c0[i] = split[s][i >> 1][0] * c0[i] + split[s][i >> 1][1] * c1[i];
                }
                add_scaled(acc[t], c0, d, xd[s]);
            }
        }
    }
};

struct PackedQ5_0 {
    static constexpr unsigned int CHUNKS = 1;
    static constexpr unsigned int BYTES = 704;
    uint4 nibbles;
    uint2 high[2];
    unsigned int d_half[2];

    TANDEM_DEVICE_INLINE void load(const unsigned char* p, const Lane& l) {
        nibbles = load_at<uint4>(p, l.id * 16);
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            high[r] = load_at<uint2>(p, 512 + (l.group + r * 8) * 8);
            d_half[r] = load_at<unsigned int>(p, 640 + (l.group + r * 8) * 4);
        }
    }

    template <int TILES>
    TANDEM_DEVICE_INLINE void subtract_mins(const Acts<TILES>&, unsigned int, const Lane&, float (&)[TILES][4]) const {}

    template <int TILES>
    TANDEM_DEVICE_INLINE void add_chunk(
        int, const ActChunk<TILES>& x, const Lane& l, float (&acc)[TILES][4]
    ) const {
        const unsigned int words[2][2] = {{nibbles.x, nibbles.y}, {nibbles.z, nibbles.w}};
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            unsigned int a[4];
            float d[2];
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const unsigned int bits = ((s == 0) ? high[r].x : high[r].y) >> (l.quad * 4);
                a[r] = sub_bytes((words[s][r] & NIBBLES) | spread_bits(bits), 0x10101010u);
                a[r + 2] = sub_bytes(((words[s][r] >> 4u) & NIBBLES) | spread_bits(bits >> 16u), 0x10101010u);
                d[r] = tandem_half_to_float((d_half[r] >> (s * 16)) & 0xFFFFu);
            }
            #pragma unroll
            for (int t = 0; t < TILES; ++t) {
                int c[4];
                mma_k32(c, a, (s == 0) ? x.values[t].x : x.values[t].z, (s == 0) ? x.values[t].y : x.values[t].w);
                add_scaled(acc[t], c, d, (s == 0) ? x.scales[t].x : x.scales[t].y);
            }
        }
    }
};

struct PackedQ8_0 {
    static constexpr unsigned int CHUNKS = 1;
    static constexpr unsigned int BYTES = 1088;
    uint4 q[2];
    unsigned int d_half[2];

    TANDEM_DEVICE_INLINE void load(const unsigned char* p, const Lane& l) {
        q[0] = load_at<uint4>(p, l.id * 16);
        q[1] = load_at<uint4>(p, (32 + l.id) * 16);
        d_half[0] = load_at<unsigned int>(p, 1024 + l.group * 4);
        d_half[1] = load_at<unsigned int>(p, 1024 + (l.group + 8) * 4);
    }

    template <int TILES>
    TANDEM_DEVICE_INLINE void subtract_mins(const Acts<TILES>&, unsigned int, const Lane&, float (&)[TILES][4]) const {}

    template <int TILES>
    TANDEM_DEVICE_INLINE void add_chunk(
        int, const ActChunk<TILES>& x, const Lane&, float (&acc)[TILES][4]
    ) const {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const unsigned int a[4] = {q[s].x, q[s].y, q[s].z, q[s].w};
            const float d[2] = {
                tandem_half_to_float((d_half[0] >> (s * 16)) & 0xFFFFu), tandem_half_to_float((d_half[1] >> (s * 16)) & 0xFFFFu)};
            #pragma unroll
            for (int t = 0; t < TILES; ++t) {
                int c[4];
                mma_k32(c, a, (s == 0) ? x.values[t].x : x.values[t].z, (s == 0) ? x.values[t].y : x.values[t].w);
                add_scaled(acc[t], c, d, (s == 0) ? x.scales[t].x : x.scales[t].y);
            }
        }
    }
};

template <int GROUPS, int TILES>
TANDEM_DEVICE_INLINE void clear_sums(float (&acc)[GROUPS][TILES][4]) {
    #pragma unroll
    for (int i = 0; i < GROUPS * TILES * 4; ++i) {
        acc[i / (TILES * 4)][(i >> 2) % TILES][i & 3] = 0.0f;
    }
}

template <class F, int GROUPS, int TILES, bool AHEAD>
TANDEM_DEVICE_INLINE void sum_part(
    const unsigned char* const (&w)[GROUPS], const Acts<TILES>& x, unsigned int units, int part, const Lane& l,
    float (&acc)[GROUPS][TILES][4]
) {
    const unsigned int first = units * part / PARTS;
    const unsigned int last = units * (part + 1) / PARTS;
    if (first >= last) {
        return;
    }
    F current[GROUPS];
    #pragma unroll
    for (int g = 0; g < GROUPS; ++g) {
        current[g].load(w[g] + static_cast<u64>(first) * F::BYTES, l);
    }
    ActChunk<TILES> now;
    if (AHEAD) {
        x.load(first * F::CHUNKS, l, &now);
    }
    for (unsigned int u = first; u < last; ++u) {
        const u64 ahead = static_cast<u64>(u + 1u < last ? u + 1u : u) * F::BYTES;
        F next[GROUPS];
        #pragma unroll
        for (int g = 0; g < GROUPS; ++g) {
            next[g].load(w[g] + ahead, l);
        }
        #pragma unroll
        for (int g = 0; g < GROUPS; ++g) {
            current[g].template subtract_mins<TILES>(x, u * F::CHUNKS, l, acc[g]);
        }
        #pragma unroll
        for (int ch = 0; ch < static_cast<int>(F::CHUNKS); ++ch) {
            ActChunk<TILES> loaded;
            x.load(u * F::CHUNKS + ch + (AHEAD ? 1u : 0u), l, &loaded);
            const ActChunk<TILES>& chunk = AHEAD ? now : loaded;
            #pragma unroll
            for (int g = 0; g < GROUPS; ++g) {
                current[g].template add_chunk<TILES>(ch, chunk, l, acc[g]);
            }
            if (AHEAD) {
                now = loaded;
            }
        }
        #pragma unroll
        for (int g = 0; g < GROUPS; ++g) {
            current[g] = next[g];
        }
    }
}

template <int TILES>
TANDEM_DEVICE_INLINE void store_sums(
    float* y, unsigned int y_stride, const float (&acc)[TILES][4], unsigned int out0, unsigned int row0,
    unsigned int out_dim, unsigned int n_rows, const Lane& l
) {
    #pragma unroll
    for (int t = 0; t < TILES; ++t) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned int out = out0 + l.group + (i >> 1) * 8;
            const unsigned int row = row0 + t * 8 + l.quad * 2 + (i & 1);
            if (out < out_dim && row < n_rows) {
                y[static_cast<u64>(row) * y_stride + out] = acc[t][i];
            }
        }
    }
}

TANDEM_DEVICE_INLINE Lane this_lane() {
    const int id = threadIdx.x & 31;
    return Lane{id, id >> 2, id & 3};
}

template <class F, int TILES>
TANDEM_DEVICE_INLINE void multiply_few(
    const void* w, const void* x, float* y, unsigned int y_stride, unsigned int out_dim, unsigned int in_dim,
    unsigned int n_rows
) {
    constexpr int SUMS = TILES * 4;
    __shared__ float s_sums[(PARTS - 1) * SUMS][32];
    const Lane l = this_lane();
    const int part = threadIdx.x >> 5;
    const unsigned int row0 = blockIdx.y * TILES * 8u;
    const unsigned int units = chunks_of(in_dim) / F::CHUNKS;
    const unsigned char* const group[1] = {
        reinterpret_cast<const unsigned char*>(w) + static_cast<u64>(blockIdx.x) * units * F::BYTES};
    Acts<TILES> acts;
    acts.init(x, row0, n_rows, in_dim, l);
    float acc[1][TILES][4];
    clear_sums<1, TILES>(acc);
    sum_part<F, 1, TILES, true>(group, acts, units, part, l, acc);
    if (part > 0) {
        #pragma unroll
        for (int i = 0; i < SUMS; ++i) {
            s_sums[(part - 1) * SUMS + i][l.id] = acc[0][i >> 2][i & 3];
        }
    }
    __syncthreads();
    if (part > 0) {
        return;
    }
    #pragma unroll
    for (int p = 0; p < PARTS - 1; ++p) {
        #pragma unroll
        for (int i = 0; i < SUMS; ++i) {
            acc[0][i >> 2][i & 3] = __fadd_rn(acc[0][i >> 2][i & 3], s_sums[p * SUMS + i][l.id]);
        }
    }
    store_sums<TILES>(y, y_stride, acc[0], blockIdx.x * GROUP_OUTS, row0, out_dim, n_rows, l);
}

template <class F, int GROUPS, int TILES, int WARPS>
TANDEM_DEVICE_INLINE void sum_groups(
    const void* w, const void* x, const unsigned int (&index)[GROUPS], unsigned int row0, unsigned int in_dim,
    unsigned int n_rows, const Lane& l, float (&acc)[GROUPS][TILES][4]
) {
    constexpr int SUMS = GROUPS * TILES * 4;
    __shared__ float s_total[WARPS][SUMS][32];
    const unsigned int warp = threadIdx.x >> 5u;
    const unsigned int units = chunks_of(in_dim) / F::CHUNKS;
    const unsigned char* group[GROUPS];
    #pragma unroll
    for (int g = 0; g < GROUPS; ++g) {
        group[g] = reinterpret_cast<const unsigned char*>(w) + static_cast<u64>(index[g]) * units * F::BYTES;
    }
    Acts<TILES> acts;
    acts.init(x, row0, n_rows, in_dim, l);
    #pragma unroll 1
    for (int part = 0; part < PARTS; ++part) {
        clear_sums<GROUPS, TILES>(acc);
        sum_part<F, GROUPS, TILES, false>(group, acts, units, part, l, acc);
        #pragma unroll
        for (int i = 0; i < SUMS; ++i) {
            float& sum = acc[i / (TILES * 4)][(i >> 2) % TILES][i & 3];
            float& total = s_total[warp][i][l.id];
            sum = (part == 0) ? sum : __fadd_rn(total, sum);
            total = sum;
        }
    }
}

template <class F, int GROUPS, int TILES, int WARPS>
TANDEM_DEVICE_INLINE void multiply_many(
    const void* w, const void* x, float* y, unsigned int y_stride, unsigned int out_dim, unsigned int in_dim,
    unsigned int n_rows
) {
    const Lane l = this_lane();
    const unsigned int row0 = blockIdx.x * TILES * 8u;
    const unsigned int group0 = (blockIdx.y * WARPS + (threadIdx.x >> 5u)) * GROUPS;
    const unsigned int group_count = (out_dim + GROUP_OUTS - 1u) / GROUP_OUTS;
    if (group0 >= group_count) {
        return;
    }
    unsigned int index[GROUPS];
    #pragma unroll
    for (int g = 0; g < GROUPS; ++g) {
        index[g] = group0 + g < group_count ? group0 + g : group_count - 1u;
    }
    float acc[GROUPS][TILES][4];
    sum_groups<F, GROUPS, TILES, WARPS>(w, x, index, row0, in_dim, n_rows, l, acc);
    #pragma unroll
    for (int g = 0; g < GROUPS; ++g) {
        store_sums<TILES>(y, y_stride, acc[g], (group0 + g) * GROUP_OUTS, row0, out_dim, n_rows, l);
    }
}

template <class F, int TILES, int WARPS>
TANDEM_DEVICE_INLINE void multiply_gated(
    const void* w, const void* x, void* out, unsigned int out_dim, unsigned int in_dim, unsigned int n_rows
) {
    const Lane l = this_lane();
    const unsigned int row0 = blockIdx.x * TILES * 8u;
    const unsigned int gate = blockIdx.y * WARPS + (threadIdx.x >> 5u);
    const unsigned int gate_count = out_dim / (2u * GROUP_OUTS);
    const bool active = gate < gate_count;
    float acc[2][TILES][4];
    if (active) {
        const unsigned int index[2] = {gate, gate + gate_count};
        sum_groups<F, 2, TILES, WARPS>(w, x, index, row0, in_dim, n_rows, l, acc);
        #pragma unroll
        for (int i = 0; i < TILES * 4; ++i) {
            float& value = acc[0][i >> 2][i & 3];
            value = tandem_swiglu(value, acc[1][i >> 2][i & 3]);
        }
    } else {
        clear_sums<2, TILES>(acc);
    }
    tandem_store_act_blocks<TILES, WARPS>(
        reinterpret_cast<unsigned char*>(out), acc[0], gate, row0, out_dim / 2u, n_rows, l.group, l.quad);
}

#define GATED_KERNEL(name, format)                                                                 \
    extern "C" __global__ void name(                                                               \
        const void* __restrict__ w, const void* __restrict__ x, void* __restrict__ out,            \
        unsigned int out_dim, unsigned int in_dim, unsigned int n_rows                             \
    ) {                                                                                            \
        multiply_gated<format, 8, 4>(w, x, out, out_dim, in_dim, n_rows);                          \
    }

#define MULTIPLY_KERNEL(name, body)                                                                \
    extern "C" __global__ void name(                                                               \
        const void* __restrict__ w, const void* __restrict__ x, float* __restrict__ y,             \
        unsigned int y_stride, unsigned int out_dim, unsigned int in_dim, unsigned int n_rows      \
    ) {                                                                                            \
        body(w, x, y, y_stride, out_dim, in_dim, n_rows);                                          \
    }

#define MULTIPLY_KERNELS(name, format, groups)                                                     \
    MULTIPLY_KERNEL(name##_r8, (multiply_few<format, 1>))                                          \
    MULTIPLY_KERNEL(name##_r16, (multiply_few<format, 2>))                                         \
    MULTIPLY_KERNEL(name##_r24, (multiply_few<format, 3>))                                         \
    MULTIPLY_KERNEL(name##_r32, (multiply_few<format, 4>))                                         \
    MULTIPLY_KERNEL(name##_many, (multiply_many<format, groups, 8, 4>))

MULTIPLY_KERNELS(packed_q4_k, PackedQ4_K, 2)
MULTIPLY_KERNELS(packed_q5_0, PackedQ5_0, 2)
MULTIPLY_KERNELS(packed_q6_k, PackedQ6_K, 1)
MULTIPLY_KERNELS(packed_q8_0, PackedQ8_0, 2)
GATED_KERNEL(packed_q4_k_gated, PackedQ4_K)
GATED_KERNEL(packed_q5_0_gated, PackedQ5_0)
GATED_KERNEL(packed_q8_0_gated, PackedQ8_0)

struct PackLane {
    const unsigned char* rows[2];
    unsigned int left[2];
    unsigned char* out;
    Lane lane;

    TANDEM_DEVICE_INLINE unsigned int byte(int r, unsigned int offset) const {
        return offset < left[r] ? rows[r][offset] : 0u;
    }
    TANDEM_DEVICE_INLINE unsigned int word(int r, unsigned int offset) const {
        return byte(r, offset) | (byte(r, offset + 1u) << 8u) | (byte(r, offset + 2u) << 16u)
            | (byte(r, offset + 3u) << 24u);
    }
    TANDEM_DEVICE_INLINE void words(unsigned int out_offset, unsigned int first, unsigned int second) const {
        const unsigned int skip = lane.quad * 4u;
        *reinterpret_cast<uint4*>(out + out_offset + lane.id * 16) =
            make_uint4(word(0, first + skip), word(1, first + skip), word(0, second + skip), word(1, second + skip));
    }
    TANDEM_DEVICE_INLINE void bytes(
        unsigned int out_offset, unsigned int stride, unsigned int size, unsigned int source
    ) const {
        if (lane.quad != 0) {
            return;
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            for (unsigned int i = 0; i < size; ++i) {
                out[out_offset + (lane.group + r * 8) * stride + i] = static_cast<unsigned char>(byte(r, source + i));
            }
        }
    }
};

TANDEM_DEVICE_INLINE unsigned int byte_slot(unsigned int row, unsigned int offset) {
    const unsigned int lane = (row & 7u) * 4u + ((offset & 15u) >> 2u);
    return lane * 16u + ((offset >> 4u) * 2u + (row >> 3u)) * 4u + (offset & 3u);
}

struct LayoutQ4_K {
    typedef PackedQ4_K Format;
    static constexpr unsigned int SOURCE = 144;

    TANDEM_DEVICE_INLINE static void pack(const PackLane& p) {
        #pragma unroll
        for (unsigned int ch = 0; ch < 4u; ++ch) {
            p.words(ch * 512u, 16u + ch * 32u, 32u + ch * 32u);
        }
        p.bytes(2048u, 16u, 16u, 0u);
    }
    TANDEM_DEVICE_INLINE static float value(const unsigned char* p, unsigned int row, unsigned int i) {
        const uint4 h = load_at<uint4>(p, 2048u + row * 16u);
        const unsigned int block = i >> 5u;
        const unsigned int scales = (block < 4u) ? (h.y & 0x3F3F3F3Fu) : ((h.w & NIBBLES) | ((h.y >> 2u) & 0x30303030u));
        const unsigned int mins =
            (block < 4u) ? (h.z & 0x3F3F3F3Fu) : (((h.w >> 4u) & NIBBLES) | ((h.z >> 2u) & 0x30303030u));
        const unsigned int packed = p[(i >> 6u) * 512u + byte_slot(row, i & 31u)];
        const float q = static_cast<float>((packed >> ((block & 1u) * 4u)) & 15u);
        return __fsub_rn(
            __fmul_rn(__fmul_rn(tandem_half_to_float(h.x & 0xFFFFu), byte_to_float(scales, block & 3u)), q),
            __fmul_rn(tandem_half_to_float(h.x >> 16u), byte_to_float(mins, block & 3u)));
    }
};

struct LayoutQ6_K {
    typedef PackedQ6_K Format;
    static constexpr unsigned int SOURCE = 210;

    TANDEM_DEVICE_INLINE static void pack(const PackLane& p) {
        #pragma unroll
        for (unsigned int ch = 0; ch < 4u; ++ch) {
            p.words(ch * 512u, ch * 32u, ch * 32u + 16u);
        }
        #pragma unroll
        for (unsigned int half = 0; half < 2u; ++half) {
            p.words(2048u + half * 512u, 128u + half * 32u, 144u + half * 32u);
        }
        p.bytes(3072u, 16u, 16u, 192u);
        p.bytes(3328u, 2u, 2u, 208u);
    }
    TANDEM_DEVICE_INLINE static float value(const unsigned char* p, unsigned int row, unsigned int i) {
        const unsigned int half = i >> 7u;
        const unsigned int block = (i >> 5u) & 3u;
        const unsigned int slot = byte_slot(row, i & 31u);
        const unsigned int low = (p[(half * 2u + (block & 1u)) * 512u + slot] >> ((block >> 1u) * 4u)) & 15u;
        const unsigned int high = (p[2048u + half * 512u + slot] >> (block * 2u)) & 3u;
        const signed char scale = static_cast<signed char>(p[3072u + row * 16u + (i >> 4u)]);
        return tandem_half_to_float(load_at<unsigned short>(p, 3328u + row * 2u)) * static_cast<float>(scale)
            * static_cast<float>(static_cast<int>(low | (high << 4u)) - 32);
    }
};

struct LayoutQ5_0 {
    typedef PackedQ5_0 Format;
    static constexpr unsigned int SOURCE = 44;

    TANDEM_DEVICE_INLINE static void pack(const PackLane& p) {
        p.words(0u, 6u, 28u);
        #pragma unroll
        for (unsigned int s = 0; s < 2u; ++s) {
            p.bytes(512u + s * 4u, 8u, 4u, s * 22u + 2u);
            p.bytes(640u + s * 2u, 4u, 2u, s * 22u);
        }
    }
    TANDEM_DEVICE_INLINE static float value(const unsigned char* p, unsigned int row, unsigned int i) {
        const unsigned int block = i >> 5u;
        const unsigned int at = i & 31u;
        const unsigned int low = (p[byte_slot(row, block * 16u + (at & 15u))] >> ((at >> 4u) * 4u)) & 15u;
        const unsigned int high = (load_at<unsigned int>(p, 512u + row * 8u + block * 4u) >> at) & 1u;
        return tandem_half_to_float(load_at<unsigned short>(p, 640u + row * 4u + block * 2u))
            * static_cast<float>(static_cast<int>(low | (high << 4u)) - 16);
    }
};

struct LayoutQ8_0 {
    typedef PackedQ8_0 Format;
    static constexpr unsigned int SOURCE = 68;

    TANDEM_DEVICE_INLINE static void pack(const PackLane& p) {
        #pragma unroll
        for (unsigned int s = 0; s < 2u; ++s) {
            p.words(s * 512u, s * 34u + 2u, s * 34u + 18u);
            p.bytes(1024u + s * 2u, 4u, 2u, s * 34u);
        }
    }
    TANDEM_DEVICE_INLINE static float value(const unsigned char* p, unsigned int row, unsigned int i) {
        const unsigned int block = i >> 5u;
        return tandem_half_to_float(load_at<unsigned short>(p, 1024u + row * 4u + block * 2u))
            * static_cast<float>(static_cast<signed char>(p[block * 512u + byte_slot(row, i & 31u)]));
    }
};

template <class L>
TANDEM_DEVICE_INLINE void pack_rows(const void* src, void* dst, unsigned int n_rows, unsigned int in_dim) {
    typedef typename L::Format F;
    const Lane l = this_lane();
    const unsigned int units = chunks_of(in_dim) / F::CHUNKS;
    const unsigned int row_bytes = in_dim / 32u * L::SOURCE / (F::CHUNKS * 2u);
    unsigned char* group = reinterpret_cast<unsigned char*>(dst) + blockIdx.x * static_cast<u64>(units) * F::BYTES;
    for (unsigned int u = threadIdx.x >> 5u; u < units; u += blockDim.x >> 5u) {
        PackLane p;
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const unsigned int row = blockIdx.x * GROUP_OUTS + l.group + r * 8;
            p.rows[r] = reinterpret_cast<const unsigned char*>(src) + static_cast<u64>(row) * row_bytes + u * L::SOURCE;
            p.left[r] = row < n_rows ? row_bytes - u * L::SOURCE : 0u;
        }
        p.out = group + static_cast<u64>(u) * F::BYTES;
        p.lane = l;
        L::pack(p);
    }
}

template <class L>
TANDEM_DEVICE_INLINE void embed_packed(
    const void* table, const unsigned int* token_ids, float* out, unsigned int dim, unsigned int vocab_size
) {
    typedef typename L::Format F;
    const unsigned int token = token_ids[blockIdx.y];
    if (token >= vocab_size) {
        return;
    }
    const unsigned int values = F::CHUNKS * 64u;
    const u64 group_bytes = static_cast<u64>(chunks_of(dim) / F::CHUNKS) * F::BYTES;
    const unsigned char* group = reinterpret_cast<const unsigned char*>(table) + (token / GROUP_OUTS) * group_bytes;
    float* row = out + static_cast<u64>(blockIdx.y) * dim;
    const unsigned int stride = gridDim.x * blockDim.x;
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < dim; i += stride) {
        row[i] = L::value(group + (i / values) * F::BYTES, token % GROUP_OUTS, i % values);
    }
}

#define LAYOUT_KERNELS(name, layout)                                                               \
    extern "C" __global__ void pack_##name(                                                        \
        const void* __restrict__ src, void* __restrict__ dst, unsigned int n_rows,                 \
        unsigned int in_dim                                                                        \
    ) {                                                                                            \
        pack_rows<layout>(src, dst, n_rows, in_dim);                                               \
    }                                                                                              \
    extern "C" __global__ void embed_##name(                                                       \
        const void* __restrict__ table, const unsigned int* __restrict__ token_ids,                \
        float* __restrict__ out, unsigned int dim, unsigned int vocab_size                         \
    ) {                                                                                            \
        embed_packed<layout>(table, token_ids, out, dim, vocab_size);                              \
    }

LAYOUT_KERNELS(q4_k, LayoutQ4_K)
LAYOUT_KERNELS(q5_0, LayoutQ5_0)
LAYOUT_KERNELS(q6_k, LayoutQ6_K)
LAYOUT_KERNELS(q8_0, LayoutQ8_0)

TANDEM_DEVICE_INLINE float act_value(const float* x, u64 i) {
    return x[i];
}

TANDEM_DEVICE_INLINE float act_value(const unsigned short* x, u64 i) {
    return tandem_half_to_float(x[i]);
}

template <class T>
TANDEM_DEVICE_INLINE void quantize_rows(const T* x, void* out, unsigned int rows, unsigned int cols) {
    const TandemActBlock at = tandem_act_block(rows, cols);
    if (at.row >= rows) {
        return;
    }
    const unsigned int col = at.block * 32u + (threadIdx.x & 31u);
    const float value = col < cols ? act_value(x, static_cast<u64>(at.row) * cols + col) : 0.0f;
    tandem_store_act_block(out, value, at.row, at.block, cols);
}

extern "C" __global__ void quantize_acts(
    const float* __restrict__ x, void* __restrict__ out, unsigned int rows, unsigned int cols
) {
    quantize_rows(x, out, rows, cols);
}

extern "C" __global__ void quantize_acts_f16(
    const unsigned short* __restrict__ x, void* __restrict__ out, unsigned int rows, unsigned int cols
) {
    quantize_rows(x, out, rows, cols);
}
