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
        simdgroup_barrier(mem_flags::mem_threadgroup);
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
        simdgroup_barrier(mem_flags::mem_threadgroup);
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
