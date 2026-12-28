#include <metal_stdlib>
using namespace metal;

inline float tg_sum_256(float v, ushort sg, ushort lane, threadgroup float *red) {
    float s = simd_sum(v);
    if (lane == 0) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    if (sg == 0) {
        total = simd_sum(lane < 8 ? red[lane] : 0.0f);
        if (lane == 0) red[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return red[0];
}

inline float tg_max_256(float v, ushort sg, ushort lane, threadgroup float *red) {
    float m = simd_max(v);
    if (lane == 0) red[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    if (sg == 0) {
        total = simd_max(lane < 8 ? red[lane] : 0.0f);
        if (lane == 0) red[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return red[0];
}

inline float tg_sum_128(float v, ushort sg, ushort lane, threadgroup float *red) {
    float s = simd_sum(v);
    if (lane == 0) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    if (sg == 0) {
        total = simd_sum(lane < 4 ? red[lane] : 0.0f);
        if (lane == 0) red[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return red[0];
}

inline int dot4_i8(char4 a, char4 b) {
    int4 v = int4(a) * int4(b);
    return v.x + v.y + v.z + v.w;
}

kernel void embed_lookup(device const half *embed [[buffer(0)]],
                         device const uint *tok_id [[buffer(1)]],
                         device float *out [[buffer(2)]],
                         constant uint &dim [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
    if (i < dim) {
        out[i] = float(embed[tok_id[0] * dim + i]);
    }
}

kernel void rms_norm_quant_i8(device const float *x [[buffer(0)]],
                              device const float *w [[buffer(1)]],
                              device float *normed [[buffer(2)]],
                              device char *q_i8 [[buffer(3)]],
                              device float *a_scale [[buffer(4)]],
                              constant uint &dim [[buffer(5)]],
                              ushort tid [[thread_index_in_threadgroup]],
                              ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    float ss = 0.0f;
    for (uint i = tid; i < dim; i += 256) {
        float v = x[i];
        ss += v * v;
    }
    float total_ss = tg_sum_256(ss, sg, lane, red);
    float inv = 1.0f / sqrt(total_ss / float(dim) + 1e-6f);
    float lmax = 0.0f;
    for (uint i = tid; i < dim; i += 256) {
        float v = x[i] * inv * (1.0f + w[i]);
        normed[i] = v;
        lmax = max(lmax, fabs(v));
    }
    float amax = tg_max_256(lmax, sg, lane, red);
    float s = amax > 0.0f ? (amax / 63.0f) : 1.0f;
    float inv_s = 1.0f / s;
    if (tid == 0) a_scale[0] = s;
    for (uint i = tid; i < dim; i += 256) {
        float q = clamp(rint(normed[i] * inv_s), -63.0f, 63.0f);
        q_i8[i] = char(int(q));
    }
}

kernel void final_rms_norm(device const float *x [[buffer(0)]],
                           device const float *w [[buffer(1)]],
                           device float *out [[buffer(2)]],
                           constant uint &dim [[buffer(3)]],
                           ushort tid [[thread_index_in_threadgroup]],
                           ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    float ss = 0.0f;
    for (uint i = tid; i < dim; i += 256) {
        float v = x[i];
        ss += v * v;
    }
    float total_ss = tg_sum_256(ss, sg, lane, red);
    float inv = 1.0f / sqrt(total_ss / float(dim) + 1e-6f);
    for (uint i = tid; i < dim; i += 256) {
        out[i] = x[i] * inv * (1.0f + w[i]);
    }
}

kernel void quant_i8_vec(device const float *x [[buffer(0)]],
                         device char *q_i8 [[buffer(1)]],
                         device float *a_scale [[buffer(2)]],
                         constant uint &dim [[buffer(3)]],
                         ushort tid [[thread_index_in_threadgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    float lmax = 0.0f;
    for (uint i = tid; i < dim; i += 256) {
        lmax = max(lmax, fabs(x[i]));
    }
    float amax = tg_max_256(lmax, sg, lane, red);
    float s = amax > 0.0f ? (amax / 63.0f) : 1.0f;
    float inv_s = 1.0f / s;
    if (tid == 0) a_scale[0] = s;
    for (uint i = tid; i < dim; i += 256) {
        float q = clamp(rint(x[i] * inv_s), -63.0f, 63.0f);
        q_i8[i] = char(int(q));
    }
}

kernel void swiglu_quant_i8(device const float *gate [[buffer(0)]],
                            device const float *up [[buffer(1)]],
                            device char *q_i8 [[buffer(2)]],
                            device float *a_scale [[buffer(3)]],
                            constant uint &dim [[buffer(4)]],
                            ushort tid [[thread_index_in_threadgroup]],
                            ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float buf[3584];
    threadgroup float red[8];
    float lmax = 0.0f;
    for (uint i = tid; i < dim; i += 256) {
        float g = gate[i];
        float v = (g / (1.0f + exp(-g))) * up[i];
        buf[i] = v;
        lmax = max(lmax, fabs(v));
    }
    float amax = tg_max_256(lmax, sg, lane, red);
    float s = amax > 0.0f ? (amax / 63.0f) : 1.0f;
    float inv_s = 1.0f / s;
    if (tid == 0) a_scale[0] = s;
    for (uint i = tid; i < dim; i += 256) {
        float q = clamp(rint(buf[i] * inv_s), -63.0f, 63.0f);
        q_i8[i] = char(int(q));
    }
}

kernel void gemv_i8_dequant(device const char *q_i8 [[buffer(0)]],
                            device const float *a_scale [[buffer(1)]],
                            device const char *bt [[buffer(2)]],
                            device const float *w_scale [[buffer(3)]],
                            device float *out [[buffer(4)]],
                            constant uint4 &p [[buffer(5)]],
                            uint group [[threadgroup_position_in_grid]],
                            ushort tid [[thread_index_in_threadgroup]],
                            ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup char4 sa[896];
    uint n = p.x;
    uint k = p.y;
    uint add_res = p.z;
    uint k4 = k / 4;
    device const char4 *av = reinterpret_cast<device const char4 *>(q_i8);
    for (uint i = tid; i < k4; i += 128) {
        sa[i] = av[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row = group * 4 + sg;
    if (row >= n) return;
    device const char4 *bv = reinterpret_cast<device const char4 *>(bt + row * k);
    int acc0 = 0;
    int acc1 = 0;
    uint i = lane;
    for (; i + 32 < k4; i += 64) {
        acc0 += dot4_i8(sa[i], bv[i]);
        acc1 += dot4_i8(sa[i + 32], bv[i + 32]);
    }
    if (i < k4) {
        acc0 += dot4_i8(sa[i], bv[i]);
    }
    int sum = simd_sum(acc0 + acc1);
    if (lane == 0) {
        float val = float(sum) * a_scale[0] * w_scale[row];
        if (add_res != 0) {
            out[row] += val;
        } else {
            out[row] = val;
        }
    }
}

kernel void matvec_f32_ab(device const float *x [[buffer(0)]],
                          device const float *w_a [[buffer(1)]],
                          device const float *w_b [[buffer(2)]],
                          device float *ab_out [[buffer(3)]],
                          constant uint &k [[buffer(4)]],
                          uint group [[threadgroup_position_in_grid]],
                          ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    uint row = group * 4 + sg;
    if (row >= 32) return;
    device const float4 *xv = reinterpret_cast<device const float4 *>(x);
    device const float *wsrc = (row < 16) ? (w_a + row * k) : (w_b + (row - 16) * k);
    device const float4 *wv = reinterpret_cast<device const float4 *>(wsrc);
    uint k4 = k / 4;
    float acc = 0.0f;
    for (uint i = lane; i < k4; i += 32) {
        acc += dot(xv[i], wv[i]);
    }
    float sum = simd_sum(acc);
    if (lane == 0) ab_out[row] = sum;
}

kernel void linear_attn_conv_silu(device const float *qkv_in [[buffer(0)]],
                                  device float *conv_state [[buffer(1)]],
                                  device const float *conv_w [[buffer(2)]],
                                  device float *qkv_act [[buffer(3)]],
                                  constant uint &dim [[buffer(4)]],
                                  uint c [[thread_position_in_grid]]) {
    if (c >= dim) return;
    device float *st = conv_state + c * 4;
    device const float *cw = conv_w + c * 4;
    float s0 = st[1];
    float s1 = st[2];
    float s2 = st[3];
    float s3 = qkv_in[c];
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
    st[3] = s3;
    float acc = s0 * cw[0] + s1 * cw[1] + s2 * cw[2] + s3 * cw[3];
    qkv_act[c] = acc / (1.0f + exp(-acc));
}

kernel void linear_attn_ssm_gated(device const float *qkv_act [[buffer(0)]],
                                  device const float *z [[buffer(1)]],
                                  device const float *ab [[buffer(2)]],
                                  device const float *a_log [[buffer(3)]],
                                  device const float *dt_bias [[buffer(4)]],
                                  device const float *norm_w [[buffer(5)]],
                                  device float *ssm [[buffer(6)]],
                                  device float *attn_out [[buffer(7)]],
                                  uint h [[threadgroup_position_in_grid]],
                                  ushort vi [[thread_index_in_threadgroup]],
                                  ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float s_q[128];
    threadgroup float s_k[128];
    threadgroup float red[4];

    uint ho = h * 128;
    float qv = qkv_act[ho + vi];
    float kv_in = qkv_act[2048 + ho + vi];
    float vh = qkv_act[4096 + ho + vi];
    float zv = z[ho + vi];

    float q_ss = tg_sum_128(qv * qv, sg, lane, red);
    s_q[vi] = qv * ((1.0f / sqrt(128.0f)) / sqrt(q_ss + 1e-6f));
    float k_ss = tg_sum_128(kv_in * kv_in, sg, lane, red);
    s_k[vi] = kv_in * (1.0f / sqrt(k_ss + 1e-6f));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float a_val = ab[h];
    float b_val = ab[16 + h];
    float beta = 1.0f / (1.0f + exp(-b_val));
    float xsp = a_val + dt_bias[h];
    float sp = xsp > 20.0f ? xsp : log(1.0f + exp(xsp));
    float decay = exp(-exp(a_log[h]) * sp);

    device float *s = ssm + h * 16384;
    float kv_mem = 0.0f;
    for (uint ki = 0; ki < 128; ++ki) {
        float sv = s[ki * 128 + vi] * decay;
        s[ki * 128 + vi] = sv;
        kv_mem += sv * s_k[ki];
    }
    float delta = (vh - kv_mem) * beta;
    float out_v = 0.0f;
    for (uint ki = 0; ki < 128; ++ki) {
        float sv = s[ki * 128 + vi] + s_k[ki] * delta;
        s[ki * 128 + vi] = sv;
        out_v += sv * s_q[ki];
    }

    float o_ss = tg_sum_128(out_v * out_v, sg, lane, red);
    float inv = 1.0f / sqrt(o_ss / 128.0f + 1e-6f);
    float silu_z = zv / (1.0f + exp(-zv));
    attn_out[ho + vi] = (out_v * inv * norm_w[vi]) * silu_z;
}

kernel void full_attn_k_update(device const float *k_raw [[buffer(0)]],
                               device const float *v_raw [[buffer(1)]],
                               device const float *k_norm [[buffer(2)]],
                               device float *k_cache [[buffer(3)]],
                               device float *v_cache [[buffer(4)]],
                               constant float *rope_cs [[buffer(5)]],
                               constant uint2 &params [[buffer(6)]],
                               uint kvh [[threadgroup_position_in_grid]],
                               ushort d [[thread_index_in_threadgroup]],
                               ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sk[256];
    threadgroup float red[8];
    uint pos = params.x;
    uint max_ctx = params.y;
    uint ko = kvh * 256;
    float kv = k_raw[ko + d];
    float ss = tg_sum_256(kv * kv, sg, lane, red);
    float inv = 1.0f / sqrt(ss / 256.0f + 1e-6f);
    sk[d] = kv * inv * (1.0f + k_norm[d]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out_k = sk[d];
    if (d < 32) {
        float c = rope_cs[d];
        float s = rope_cs[32 + d];
        out_k = sk[d] * c - sk[d + 32] * s;
    } else if (d < 64) {
        uint j = d - 32;
        float c = rope_cs[j];
        float s = rope_cs[32 + j];
        out_k = sk[d] * c + sk[j] * s;
    }
    uint slot = (kvh * max_ctx + pos) * 256 + d;
    k_cache[slot] = out_k;
    v_cache[slot] = v_raw[ko + d];
}

kernel void full_attn_q_attend(device const float *qg [[buffer(0)]],
                               device const float *q_norm [[buffer(1)]],
                               device const float *k_cache [[buffer(2)]],
                               device const float *v_cache [[buffer(3)]],
                               device float *attn_out [[buffer(4)]],
                               constant float *rope_cs [[buffer(5)]],
                               constant uint2 &params [[buffer(6)]],
                               uint qh [[threadgroup_position_in_grid]],
                               ushort d [[thread_index_in_threadgroup]],
                               ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sq[256];
    threadgroup float red[8];
    uint pos = params.x;
    uint max_ctx = params.y;
    uint qo = qh * 512;
    float qv = qg[qo + d];
    float ss = tg_sum_256(qv * qv, sg, lane, red);
    float inv = 1.0f / sqrt(ss / 256.0f + 1e-6f);
    sq[d] = qv * inv * (1.0f + q_norm[d]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q_rot = sq[d];
    if (d < 32) {
        float c = rope_cs[d];
        float s = rope_cs[32 + d];
        q_rot = sq[d] * c - sq[d + 32] * s;
    } else if (d < 64) {
        uint j = d - 32;
        float c = rope_cs[j];
        float s = rope_cs[32 + j];
        q_rot = sq[d] * c + sq[j] * s;
    }

    uint kvh = qh / 4;
    uint cur_len = pos + 1;
    device const float *kc = k_cache + kvh * max_ctx * 256;
    device const float *vc = v_cache + kvh * max_ctx * 256;

    float max_s = -INFINITY;
    float sum_e = 0.0f;
    float out_d = 0.0f;
    for (uint s_idx = 0; s_idx < cur_len; ++s_idx) {
        float dot = tg_sum_256(q_rot * kc[s_idx * 256 + d], sg, lane, red) * 0.0625f;
        float new_max = max(max_s, dot);
        float alpha = (s_idx == 0) ? 0.0f : exp(max_s - new_max);
        float w = exp(dot - new_max);
        sum_e = sum_e * alpha + w;
        out_d = out_d * alpha + w * vc[s_idx * 256 + d];
        max_s = new_max;
    }
    float gv = qg[qo + 256 + d];
    attn_out[qh * 256 + d] = (out_d / sum_e) * (1.0f / (1.0f + exp(-gv)));
}

kernel void matvec_f16_fast(device const float *x [[buffer(0)]],
                            device const half *w [[buffer(1)]],
                            device float *out [[buffer(2)]],
                            constant uint2 &shape [[buffer(3)]],
                            uint group [[threadgroup_position_in_grid]],
                            ushort tid [[thread_index_in_threadgroup]],
                            ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 sx[256];
    uint n = shape.x;
    uint k = shape.y;
    uint k4 = k / 4;
    device const float4 *xv = reinterpret_cast<device const float4 *>(x);
    for (uint i = tid; i < k4; i += 128) {
        sx[i] = xv[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row = group * 4 + sg;
    if (row >= n) return;
    device const half4 *wv = reinterpret_cast<device const half4 *>(w + row * k);
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    uint i = lane;
    for (; i + 32 < k4; i += 64) {
        acc0 += dot(sx[i], float4(wv[i]));
        acc1 += dot(sx[i + 32], float4(wv[i + 32]));
    }
    if (i < k4) {
        acc0 += dot(sx[i], float4(wv[i]));
    }
    float sum = simd_sum(acc0 + acc1);
    if (lane == 0) out[row] = sum;
}

kernel void argmax_stage1(device const float *logits [[buffer(0)]],
                          device float *part_val [[buffer(1)]],
                          device uint *part_idx [[buffer(2)]],
                          constant uint &n [[buffer(3)]],
                          uint group [[threadgroup_position_in_grid]],
                          ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float sv[256];
    threadgroup uint si[256];
    uint stride = 256 * 256;
    float best_v = -INFINITY;
    uint best_i = 0;
    for (uint idx = group * 256 + tid; idx < n; idx += stride) {
        float v = logits[idx];
        if (v > best_v) {
            best_v = v;
            best_i = idx;
        }
    }
    sv[tid] = best_v;
    si[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            float ov = sv[tid + off];
            uint oi = si[tid + off];
            if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        part_val[group] = sv[0];
        part_idx[group] = si[0];
    }
}

kernel void argmax_stage2(device const float *part_val [[buffer(0)]],
                          device const uint *part_idx [[buffer(1)]],
                          device uint *out_tok [[buffer(2)]],
                          ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float sv[256];
    threadgroup uint si[256];
    sv[tid] = part_val[tid];
    si[tid] = part_idx[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            float ov = sv[tid + off];
            uint oi = si[tid + off];
            if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        out_tok[0] = si[0];
    }
}
