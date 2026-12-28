#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct Params {
    uint m, n, k, r, pm, pn, nct, tiles, chunks, transcript;
};

kernel void convert_inputs(device const char *src [[buffer(0)]],
                           device half *dst [[buffer(1)]],
                           constant uint &count [[buffer(2)]],
                           uint i [[thread_position_in_grid]]) {
    if (i < count) dst[i] = half(src[i]);
}

// Each SIMD group owns 16x16 outputs, in four 8x8 fragments. Each lane
// holds two adjacent columns of each fragment. Adjacent row pairs belong
// to the same transcript tile: reduce their 2x2 XOR before the atomic.
inline void emit_xor(int a, int b, uint row, uint col, uint ch,
                     device atomic_uint *x, device const int *row_map,
                     device const int *col_map, constant Params &p) {
    uint z = as_type<uint>(a) ^ as_type<uint>(b);
    z ^= simd_shuffle_xor(z, 4);
    int rt = row_map[row], ct = col_map[col];
    if ((row & 1) == 0 && rt >= 0 && ct >= 0) {
        atomic_fetch_xor_explicit(x + (uint(rt) * p.nct + uint(ct)) * p.chunks + ch,
                                 z, memory_order_relaxed);
    }
}

// FP16 inputs are exact for [-128,126]. Every r-segment starts at zero:
// |partial| <= 128*128*128 = 2^21, so FP32 integer sums are exact regardless
// of summation order. Only int32 accumulators survive segment boundaries.
// Plain=true is the ordinary FP16 GEMM baseline, with one FP32 accumulation
// over all k, without segment conversion, integer accumulation or transcript.
template<bool Plain>
inline void matrix_gemm(device const half *a, device const half *bt,
                        device int *c, device atomic_uint *x,
                        device const int *row_map, device const int *col_map,
                        constant Params &p, uint2 group, ushort sg, ushort lane,
                        threadgroup float *scratch) {
    uint row0 = group.y * 32 + (sg / 2) * 16;
    uint col0 = group.x * 32 + (sg % 2) * 16;
    int acc[8] = {0};
    uint step = Plain ? p.k : p.r;
    for (uint lo = 0; lo < p.k; lo += step) {
        simdgroup_matrix<float, 8, 8> d[4];
        for (uint f = 0; f < 4; ++f)
            d[f] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint q = lo; q < min(lo + step, p.k); q += 8) {
            simdgroup_matrix<half, 8, 8> a0, a1, b0, b1;
            simdgroup_load(a0, a + row0 * p.k + q, p.k);
            simdgroup_load(a1, a + (row0 + 8) * p.k + q, p.k);
            simdgroup_load(b0, bt + col0 * p.k + q, p.k, ulong2(0), true);
            simdgroup_load(b1, bt + (col0 + 8) * p.k + q, p.k, ulong2(0), true);
            simdgroup_multiply_accumulate(d[0], a0, b0, d[0]);
            simdgroup_multiply_accumulate(d[1], a0, b1, d[1]);
            simdgroup_multiply_accumulate(d[2], a1, b0, d[2]);
            simdgroup_multiply_accumulate(d[3], a1, b1, d[3]);
        }
        for (uint f = 0; f < 4; ++f)
            simdgroup_store(d[f], scratch + sg * 256 + f * 64, 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint f = 0; f < 4; ++f) {
            uint row = row0 + (f / 2) * 8 + lane / 4;
            uint col = col0 + (f % 2) * 8 + (lane % 4) * 2;
            for (uint v = 0; v < 2; ++v) {
                float value = scratch[sg * 256 + f * 64 + lane * 2 + v];
                if (Plain) {
                    if (row < p.m && col + v < p.n)
                        reinterpret_cast<device float *>(c)[row * p.n + col + v] = value;
                } else {
                    acc[f * 2 + v] += int(value);
                }
            }
            if (!Plain && p.transcript && lo + p.r <= p.k)
                emit_xor(acc[f * 2], acc[f * 2 + 1], row, col, lo / p.r,
                         x, row_map, col_map, p);
        }
        // Prevent scratch reuse before every lane has consumed the segment.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!Plain) {
        for (uint f = 0; f < 4; ++f) {
            uint row = row0 + (f / 2) * 8 + lane / 4;
            uint col = col0 + (f % 2) * 8 + (lane % 4) * 2;
            for (uint v = 0; v < 2; ++v)
                if (row < p.m && col + v < p.n)
                    c[row * p.n + col + v] = acc[f * 2 + v];
        }
    }
}

#define GEMM_ARGS(T) \
    device const T *a [[buffer(0)]], device const T *bt [[buffer(1)]], \
    device int *c [[buffer(2)]], device atomic_uint *x [[buffer(3)]], \
    device const int *row_map [[buffer(4)]], device const int *col_map [[buffer(5)]], \
    device uint *jp [[buffer(6)]], constant Params &p [[buffer(7)]], \
    uint2 group [[threadgroup_position_in_grid]], \
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]

kernel void mma_gemm(GEMM_ARGS(half)) {
    threadgroup float scratch[1024];
    matrix_gemm<false>(a, bt, c, x, row_map, col_map, p, group, sg, lane, scratch);
}

kernel void fp16_gemm(GEMM_ARGS(half)) {
    threadgroup float scratch[1024];
    matrix_gemm<true>(a, bt, c, x, row_map, col_map, p, group, sg, lane, scratch);
}

inline int dot4(char4 a, char4 b) {
    int4 v = int4(a) * int4(b);
    return v.x + v.y + v.z + v.w;
}

kernel void alu_gemm(GEMM_ARGS(char)) {
    uint row0 = group.y * 32 + (sg / 2) * 16;
    uint col0 = group.x * 32 + (sg % 2) * 16;
    int acc[8] = {0};
    for (uint lo = 0; lo < p.k; lo += p.r) {
        for (uint q = lo; q < min(lo + p.r, p.k); q += 4) {
            char4 ar[2], br[4];
            for (uint u = 0; u < 2; ++u)
                ar[u] = *reinterpret_cast<device const char4 *>(a + (row0 + u*8 + lane/4)*p.k + q);
            for (uint v = 0; v < 4; ++v)
                br[v] = *reinterpret_cast<device const char4 *>(bt + (col0 + (v/2)*8 + (lane%4)*2 + v%2)*p.k + q);
            for (uint f = 0; f < 4; ++f)
                for (uint v = 0; v < 2; ++v)
                    acc[f*2+v] += dot4(ar[f/2], br[(f%2)*2+v]);
        }
        if (p.transcript && lo + p.r <= p.k) {
            for (uint f = 0; f < 4; ++f) {
                uint row = row0 + (f/2)*8 + lane/4;
                uint col = col0 + (f%2)*8 + (lane%4)*2;
                emit_xor(acc[f*2], acc[f*2+1], row, col, lo/p.r, x, row_map, col_map, p);
            }
        }
    }
    for (uint f = 0; f < 4; ++f) {
        uint row = row0 + (f/2)*8 + lane/4;
        uint col = col0 + (f%2)*8 + (lane%4)*2;
        for (uint v = 0; v < 2; ++v)
            if (row < p.m && col+v < p.n) c[row*p.n+col+v] = acc[f*2+v];
    }
}

// Staged simdgroup MMA directly from int8 inputs: converts char4 -> half4 into
// threadgroup tiles (32x32 output, BK=32), avoiding separate half device buffers
// and convert_inputs dispatches. Exactness: every char in [-128,127] is exact in
// half ([-2048,2048]), and each r-segment (r <= 128) sums at most 128 products of
// magnitude <= 128^2 = 2^14, so every partial sum stays in [-2^21, 2^21], strictly
// inside FP32's exact integer range [-2^24, 2^24]. k is a multiple of 64, hence a
// multiple of BK=32, and a/bt are padded to pm/pn (multiples of 32).
kernel void mma_gemm_i8(GEMM_ARGS(char)) {
    constexpr uint BK = 32;
    constexpr uint STRIDE = 40; // halfs per row; 80 bytes (8-byte aligned, avoids bank conflicts)
    threadgroup half4 sa_v[32 * (STRIDE / 4)];
    threadgroup half4 sb_v[32 * (STRIDE / 4)];
    threadgroup half *sa = reinterpret_cast<threadgroup half *>(sa_v);
    threadgroup half *sb = reinterpret_cast<threadgroup half *>(sb_v);
    threadgroup float scratch[1024];

    uint g_row = group.y * 32, g_col = group.x * 32;
    uint sr = (sg / 2) * 16, sc = (sg % 2) * 16;
    uint row0 = g_row + sr, col0 = g_col + sc;
    uint tid = sg * 32 + lane;
    uint load_r = tid / 8, load_c4 = (tid % 8) * 4;

    int acc[8] = {0};
    for (uint lo = 0; lo < p.k; lo += p.r) {
        simdgroup_matrix<float, 8, 8> d[4];
        for (uint f = 0; f < 4; ++f)
            d[f] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        uint hi = min(lo + p.r, p.k);
        for (uint q0 = lo; q0 < hi; q0 += BK) {
            for (uint u = 0; u < 2; ++u) {
                uint rr = load_r + u * 16;
                sa_v[rr * (STRIDE / 4) + (load_c4 / 4)] =
                    half4(*reinterpret_cast<device const char4 *>(a + (g_row + rr) * p.k + q0 + load_c4));
                sb_v[rr * (STRIDE / 4) + (load_c4 / 4)] =
                    half4(*reinterpret_cast<device const char4 *>(bt + (g_col + rr) * p.k + q0 + load_c4));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0; kk < BK; kk += 8) {
                simdgroup_matrix<half, 8, 8> a0, a1, b0, b1;
                simdgroup_load(a0, sa + sr * STRIDE + kk, STRIDE);
                simdgroup_load(a1, sa + (sr + 8) * STRIDE + kk, STRIDE);
                simdgroup_load(b0, sb + sc * STRIDE + kk, STRIDE, ulong2(0), true);
                simdgroup_load(b1, sb + (sc + 8) * STRIDE + kk, STRIDE, ulong2(0), true);
                simdgroup_multiply_accumulate(d[0], a0, b0, d[0]);
                simdgroup_multiply_accumulate(d[1], a0, b1, d[1]);
                simdgroup_multiply_accumulate(d[2], a1, b0, d[2]);
                simdgroup_multiply_accumulate(d[3], a1, b1, d[3]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint f = 0; f < 4; ++f)
            simdgroup_store(d[f], scratch + sg * 256 + f * 64, 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint f = 0; f < 4; ++f) {
            uint row = row0 + (f / 2) * 8 + lane / 4;
            uint col = col0 + (f % 2) * 8 + (lane % 4) * 2;
            for (uint v = 0; v < 2; ++v)
                acc[f * 2 + v] += int(scratch[sg * 256 + f * 64 + lane * 2 + v]);
            if (p.transcript && lo + p.r <= p.k)
                emit_xor(acc[f * 2], acc[f * 2 + 1], row, col, lo / p.r,
                         x, row_map, col_map, p);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint f = 0; f < 4; ++f) {
        uint row = row0 + (f / 2) * 8 + lane / 4;
        uint col = col0 + (f % 2) * 8 + (lane % 4) * 2;
        for (uint v = 0; v < 2; ++v)
            if (row < p.m && col + v < p.n)
                c[row * p.n + col + v] = acc[f * 2 + v];
    }
}

// Exact int32 denoising via simdgroup MMA: c = raw - sums_a*br^T - al*sums_b^T.
// sums_a/sums_b can reach +-65536 (for k=65536, r=128), exceeding half's exact
// integer range [-2048,2048]. Splitting each int s into lo = s & 255 in [0,255]
// and hi = (s - lo) / 256 in [-256,256] makes both parts exact in half, with
// s = hi*256 + lo. Over r <= 128 elements with |br|,|al| <= 64, both combined
// accumulators stay within +-4.2e6 < 2^24 (exact in FP32), and the final mod 2^32
// combination is bit-identical to integer arithmetic. p = (m, n, r, 0).
kernel void remove_noise_mma(device const int *raw [[buffer(0)]],
                             device const int *sums_a [[buffer(1)]],
                             device const int *sums_b [[buffer(2)]],
                             device const char *al [[buffer(3)]],
                             device const char *br [[buffer(4)]],
                             device int *c [[buffer(5)]],
                             constant uint4 &p [[buffer(8)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    constexpr uint BK = 32;
    constexpr uint STRIDE = 40;
    threadgroup half4 t_lo_v[32 * (STRIDE / 4)];
    threadgroup half4 t_hi_v[32 * (STRIDE / 4)];
    threadgroup half4 t_ch_v[32 * (STRIDE / 4)];
    threadgroup half *t_lo = reinterpret_cast<threadgroup half *>(t_lo_v);
    threadgroup half *t_hi = reinterpret_cast<threadgroup half *>(t_hi_v);
    threadgroup half *t_ch = reinterpret_cast<threadgroup half *>(t_ch_v);
    threadgroup float scratch[1024];

    uint g_row = group.y * 32, g_col = group.x * 32;
    uint sr = (sg / 2) * 16, sc = (sg % 2) * 16;
    uint row0 = g_row + sr, col0 = g_col + sc;
    uint tid = sg * 32 + lane;
    uint load_r = tid / 8, load_c4 = (tid % 8) * 4;

    simdgroup_matrix<float, 8, 8> d_lo[4], d_hi[4];
    for (uint f = 0; f < 4; ++f) {
        d_lo[f] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        d_hi[f] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    // Pass 1: sums_a (m x r, int) * br^T (n x r, char)
    for (uint t0 = 0; t0 < p.z; t0 += BK) {
        for (uint u = 0; u < 2; ++u) {
            uint rr = load_r + u * 16;
            uint row = g_row + rr, col = g_col + rr;
            int4 s = (row < p.x)
                ? *reinterpret_cast<device const int4 *>(sums_a + row * p.z + t0 + load_c4)
                : int4(0);
            int4 lo = s & 255;
            int4 hi = (s - lo) / 256;
            t_lo_v[rr * (STRIDE / 4) + (load_c4 / 4)] = half4(lo);
            t_hi_v[rr * (STRIDE / 4) + (load_c4 / 4)] = half4(hi);
            char4 b = (col < p.y)
                ? *reinterpret_cast<device const char4 *>(br + col * p.z + t0 + load_c4)
                : char4(0);
            t_ch_v[rr * (STRIDE / 4) + (load_c4 / 4)] = half4(b);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_matrix<half, 8, 8> a0, a1, b0, b1;
            simdgroup_load(b0, t_ch + sc * STRIDE + kk, STRIDE, ulong2(0), true);
            simdgroup_load(b1, t_ch + (sc + 8) * STRIDE + kk, STRIDE, ulong2(0), true);
            simdgroup_load(a0, t_lo + sr * STRIDE + kk, STRIDE);
            simdgroup_load(a1, t_lo + (sr + 8) * STRIDE + kk, STRIDE);
            simdgroup_multiply_accumulate(d_lo[0], a0, b0, d_lo[0]);
            simdgroup_multiply_accumulate(d_lo[1], a0, b1, d_lo[1]);
            simdgroup_multiply_accumulate(d_lo[2], a1, b0, d_lo[2]);
            simdgroup_multiply_accumulate(d_lo[3], a1, b1, d_lo[3]);
            simdgroup_load(a0, t_hi + sr * STRIDE + kk, STRIDE);
            simdgroup_load(a1, t_hi + (sr + 8) * STRIDE + kk, STRIDE);
            simdgroup_multiply_accumulate(d_hi[0], a0, b0, d_hi[0]);
            simdgroup_multiply_accumulate(d_hi[1], a0, b1, d_hi[1]);
            simdgroup_multiply_accumulate(d_hi[2], a1, b0, d_hi[2]);
            simdgroup_multiply_accumulate(d_hi[3], a1, b1, d_hi[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Pass 2: al (m x r, char) * sums_b^T (n x r, int)
    for (uint t0 = 0; t0 < p.z; t0 += BK) {
        for (uint u = 0; u < 2; ++u) {
            uint rr = load_r + u * 16;
            uint row = g_row + rr, col = g_col + rr;
            char4 av = (row < p.x)
                ? *reinterpret_cast<device const char4 *>(al + row * p.z + t0 + load_c4)
                : char4(0);
            t_ch_v[rr * (STRIDE / 4) + (load_c4 / 4)] = half4(av);
            int4 s = (col < p.y)
                ? *reinterpret_cast<device const int4 *>(sums_b + col * p.z + t0 + load_c4)
                : int4(0);
            int4 lo = s & 255;
            int4 hi = (s - lo) / 256;
            t_lo_v[rr * (STRIDE / 4) + (load_c4 / 4)] = half4(lo);
            t_hi_v[rr * (STRIDE / 4) + (load_c4 / 4)] = half4(hi);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_matrix<half, 8, 8> a0, a1, b0, b1;
            simdgroup_load(a0, t_ch + sr * STRIDE + kk, STRIDE);
            simdgroup_load(a1, t_ch + (sr + 8) * STRIDE + kk, STRIDE);
            simdgroup_load(b0, t_lo + sc * STRIDE + kk, STRIDE, ulong2(0), true);
            simdgroup_load(b1, t_lo + (sc + 8) * STRIDE + kk, STRIDE, ulong2(0), true);
            simdgroup_multiply_accumulate(d_lo[0], a0, b0, d_lo[0]);
            simdgroup_multiply_accumulate(d_lo[1], a0, b1, d_lo[1]);
            simdgroup_multiply_accumulate(d_lo[2], a1, b0, d_lo[2]);
            simdgroup_multiply_accumulate(d_lo[3], a1, b1, d_lo[3]);
            simdgroup_load(b0, t_hi + sc * STRIDE + kk, STRIDE, ulong2(0), true);
            simdgroup_load(b1, t_hi + (sc + 8) * STRIDE + kk, STRIDE, ulong2(0), true);
            simdgroup_multiply_accumulate(d_hi[0], a0, b0, d_hi[0]);
            simdgroup_multiply_accumulate(d_hi[1], a0, b1, d_hi[1]);
            simdgroup_multiply_accumulate(d_hi[2], a1, b0, d_hi[2]);
            simdgroup_multiply_accumulate(d_hi[3], a1, b1, d_hi[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint corr[8];
    for (uint f = 0; f < 4; ++f)
        simdgroup_store(d_lo[f], scratch + sg * 256 + f * 64, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint f = 0; f < 4; ++f)
        for (uint v = 0; v < 2; ++v)
            corr[f * 2 + v] = uint(int(scratch[sg * 256 + f * 64 + lane * 2 + v]));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint f = 0; f < 4; ++f)
        simdgroup_store(d_hi[f], scratch + sg * 256 + f * 64, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint f = 0; f < 4; ++f) {
        uint row = row0 + (f / 2) * 8 + lane / 4;
        uint col = col0 + (f % 2) * 8 + (lane % 4) * 2;
        for (uint v = 0; v < 2; ++v) {
            uint delta = corr[f * 2 + v] + (uint(int(scratch[sg * 256 + f * 64 + lane * 2 + v])) << 8);
            if (row < p.x && col + v < p.y)
                c[row * p.y + col + v] = int(uint(raw[row * p.y + col + v]) - delta);
        }
    }
}

kernel void fold_jackpots(device const uint *x [[buffer(3)]],
                          device uint *jp [[buffer(6)]],
                          constant Params &p [[buffer(7)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= p.tiles * 16) return;
    uint v = 0;
    for (uint ch = i % 16; ch < p.chunks; ch += 16)
        v = rotate(v, 13u) ^ x[(i / 16) * p.chunks + ch];
    jp[i] = v;
}

kernel void gemv_i8(device const char *a [[buffer(0)]],
                    device const char *bt [[buffer(1)]],
                    device int *c [[buffer(2)]],
                    constant Params &p [[buffer(7)]],
                    uint group [[threadgroup_position_in_grid]],
                    ushort sg [[simdgroup_index_in_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]]) {
    uint row = group * 4 + sg;
    if (row >= p.n) return;
    device const char4 *av = reinterpret_cast<device const char4 *>(a);
    device const char4 *bv = reinterpret_cast<device const char4 *>(bt + row * p.k);
    uint k4 = p.k / 4;
    int acc = 0;
    for (uint i = lane; i < k4; i += 32) {
        acc += dot4(av[i], bv[i]);
    }
    int sum = simd_sum(acc);
    if (lane == 0) c[row] = sum;
}

kernel void matvec_f16(device const float *x [[buffer(0)]],
                       device const half *w [[buffer(1)]],
                       device float *out [[buffer(2)]],
                       constant uint2 &shape [[buffer(3)]],
                       uint group [[threadgroup_position_in_grid]],
                       ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    uint row = group * 4 + sg;
    uint n = shape.x;
    uint k = shape.y;
    if (row >= n) return;
    device const float4 *xv = reinterpret_cast<device const float4 *>(x);
    device const half4 *wv = reinterpret_cast<device const half4 *>(w + row * k);
    uint k4 = k / 4;
    float acc = 0.0f;
    for (uint i = lane; i < k4; i += 32) {
        acc += dot(xv[i], float4(wv[i]));
    }
    float sum = simd_sum(acc);
    if (lane == 0) out[row] = sum;
}
