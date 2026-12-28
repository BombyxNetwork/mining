typedef unsigned int u32;
typedef signed char i8;
typedef unsigned char u8;

struct Params { u32 m, n, k, r, pm, pn, nct, tiles, chunks, transcript; };
struct P4 { u32 x, y, z, w; };
struct CV { u32 w[8]; };

__constant__ u32 IV[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
__constant__ u32 SALT[2][8] = {
    {0x6c404982,0x1615eda0,0x92f61696,0xf876f0fc,0x2adbdb92,0x52b82370,0x1977d4f0,0x7b0190c3},
    {0x32063011,0xca0163ec,0x71afe22b,0x4f4d3f8b,0x39c6e91a,0x04cce888,0x1d304448,0xa99ab871}
};
__constant__ u32 PERM[16] = {2,6,3,10,7,0,4,13,1,11,12,5,9,14,15,8};

__device__ __forceinline__ u32 rotl(u32 x, u32 n) { return (x << n) | (x >> (32 - n)); }

__device__ __forceinline__ u32 gid() { return blockIdx.x * blockDim.x + threadIdx.x; }

__device__ __forceinline__ void g(u32 &a, u32 &b, u32 &c, u32 &d, u32 x, u32 y) {
    a += b + x; d = rotl(d ^ a, 16);
    c += d; b = rotl(b ^ c, 20);
    a += b + y; d = rotl(d ^ a, 24);
    c += d; b = rotl(b ^ c, 25);
}

__device__ CV compress(const CV &key, const CV &left, const CV &right, u32 counter, u32 flags) {
    u32 a[4], b[4], c[4], d[4] = {counter, 0, 64, flags}, m[16];
    for (u32 i = 0; i < 4; ++i) { a[i] = key.w[i]; b[i] = key.w[4 + i]; c[i] = IV[i]; }
    for (u32 i = 0; i < 8; ++i) { m[i] = left.w[i]; m[8 + i] = right.w[i]; }
    for (u32 round = 0; round < 7; ++round) {
        for (u32 i = 0; i < 4; ++i) g(a[i], b[i], c[i], d[i], m[2 * i], m[2 * i + 1]);
        for (u32 i = 0; i < 4; ++i) g(a[i], b[(i + 1) % 4], c[(i + 2) % 4], d[(i + 3) % 4], m[8 + 2 * i], m[9 + 2 * i]);
        u32 tmp[16];
        for (u32 i = 0; i < 16; ++i) tmp[i] = m[PERM[i]];
        for (u32 i = 0; i < 16; ++i) m[i] = tmp[i];
    }
    CV out;
    for (u32 i = 0; i < 4; ++i) { out.w[i] = a[i] ^ c[i]; out.w[4 + i] = b[i] ^ d[i]; }
    return out;
}

__device__ __forceinline__ CV cv(const u32 *w) {
    CV v;
    for (u32 i = 0; i < 8; ++i) v.w[i] = w[i];
    return v;
}

__device__ __forceinline__ void emit_xor(int a, int b, u32 row, u32 col, u32 ch, u32 *x,
                                         const int *row_map, const int *col_map, const Params &p) {
    u32 z = (u32)a ^ (u32)b;
    z ^= __shfl_xor_sync(0xffffffffu, z, 4);
    int rt = row_map[row], ct = col_map[col];
    if ((row & 1) == 0 && rt >= 0 && ct >= 0)
        atomicXor(x + ((size_t)rt * p.nct + (u32)ct) * p.chunks + ch, z);
}

extern "C" __global__ void alu_gemm(const i8 *a, const i8 *bt, int *c, u32 *x,
                                    const int *row_map, const int *col_map, Params p) {
    u32 sg = threadIdx.x / 32, lane = threadIdx.x % 32;
    u32 row0 = blockIdx.y * 32 + (sg / 2) * 16;
    u32 col0 = blockIdx.x * 32 + (sg % 2) * 16;
    int acc[8] = {0};
    for (u32 lo = 0; lo < p.k; lo += p.r) {
        u32 hi = min(lo + p.r, p.k);
        for (u32 q = lo; q < hi; q += 4) {
            int ar[2], br[4];
            for (u32 u = 0; u < 2; ++u)
                ar[u] = *reinterpret_cast<const int *>(a + (size_t)(row0 + u * 8 + lane / 4) * p.k + q);
            for (u32 v = 0; v < 4; ++v)
                br[v] = *reinterpret_cast<const int *>(bt + (size_t)(col0 + (v / 2) * 8 + (lane % 4) * 2 + v % 2) * p.k + q);
            for (u32 f = 0; f < 4; ++f)
                for (u32 v = 0; v < 2; ++v)
                    acc[f * 2 + v] = __dp4a(ar[f / 2], br[(f % 2) * 2 + v], acc[f * 2 + v]);
        }
        if (p.transcript && lo + p.r <= p.k) {
            for (u32 f = 0; f < 4; ++f) {
                u32 row = row0 + (f / 2) * 8 + lane / 4;
                u32 col = col0 + (f % 2) * 8 + (lane % 4) * 2;
                emit_xor(acc[f * 2], acc[f * 2 + 1], row, col, lo / p.r, x, row_map, col_map, p);
            }
        }
    }
    for (u32 f = 0; f < 4; ++f) {
        u32 row = row0 + (f / 2) * 8 + lane / 4;
        u32 col = col0 + (f % 2) * 8 + (lane % 4) * 2;
        for (u32 v = 0; v < 2; ++v)
            if (row < p.m && col + v < p.n) c[(size_t)row * p.n + col + v] = acc[f * 2 + v];
    }
}

extern "C" __global__ void fold_jackpots(const u32 *x, u32 *jp, Params p) {
    u32 i = gid();
    if (i >= p.tiles * 16) return;
    u32 v = 0;
    for (u32 ch = i % 16; ch < p.chunks; ch += 16)
        v = rotl(v, 13) ^ x[(size_t)(i / 16) * p.chunks + ch];
    jp[i] = v;
}

extern "C" __global__ void chunks(const CV *src, const CV *key, CV *dst, P4 p) {
    u32 i = gid();
    if (i >= p.x) return;
    CV v = key[0];
    for (u32 b = 0; b < 16; ++b) {
        size_t offset = 32 * (size_t)i + 2 * b;
        u32 flags = 16 | (b == 0 ? 1 : 0) | (b == 15 ? (p.x == 1 ? 10 : 2) : 0);
        v = compress(v, src[offset], src[offset + 1], i, flags);
    }
    dst[i] = v;
}

extern "C" __global__ void parents(const CV *src, const CV *key, CV *dst, P4 p) {
    u32 i = gid();
    if (2 * i >= p.x) return;
    CV v = src[2 * i];
    if (2 * i + 1 < p.x) v = compress(key[0], v, src[2 * i + 1], 0, p.x == 2 ? 28 : 20);
    dst[i] = v;
}

extern "C" __global__ void derive(const CV *ra, const CV *rb, const CV *key, CV *seed, P4 p) {
    if (gid() != 0) return;
    CV la = {{p.x, 0, 0, 0, 0, 0, 0, 0}}, lb = {{p.y, 0, 0, 0, 0, 0, 0, 0}};
    CV a = compress(cv(SALT[0]), ra[0], la, 0, 27);
    CV b = compress(cv(SALT[1]), rb[0], lb, 0, 27);
    CV sb = compress(cv(IV), key[0], b, 0, 11);
    seed[1] = sb;
    seed[0] = compress(cv(IV), sb, a, 0, 11);
}

__device__ CV random_block(const CV &key, u32 side, u32 block, u32 slot) {
    CV prefix = {{0, 0, 0, 0, 0, 0, 0, 0}};
    prefix.w[slot] = block + 1;
    CV label = {{0x65745f41u + side, 0x726f736e, 0, 0, 0, 0, 0, 0}};
    return compress(key, prefix, label, 0, 27);
}

extern "C" __global__ void uniform_noise(const CV *seed, i8 *out, P4 p) {
    u32 i = gid();
    if (i >= p.x) return;
    CV h = random_block(seed[p.y], p.y, i, 0);
    for (u32 j = 0; j < 8; ++j)
        for (u32 b = 0; b < 4; ++b)
            out[(size_t)i * 32 + j * 4 + b] = (i8)((int)((h.w[j] >> (8 * b)) & 127u) - 64);
}

extern "C" __global__ void shuffle_noise(const CV *seed, u8 *perm, u8 *inverse, P4 p) {
    u32 i = gid();
    if (i >= p.x) return;
    u8 order[128];
    for (u32 j = 0; j < p.z; ++j) order[j] = (u8)j;
    for (u32 b = p.z / 8; b > 0; --b) {
        CV h = random_block(seed[p.y], p.y, i * p.z / 8 + b - 1, 1);
        for (u32 q = 8; q > 0; --q) {
            u32 j = (b - 1) * 8 + q - 1;
            u32 t = __umulhi(j + 1, h.w[q - 1]);
            u8 temp = order[j]; order[j] = order[t]; order[t] = temp;
        }
    }
    for (u32 j = 0; j < p.z; ++j) {
        perm[(size_t)i * p.z + j] = order[j];
        inverse[(size_t)i * p.z + order[j]] = (u8)j;
    }
}

extern "C" __global__ void add_noise(const i8 *input, const i8 *factor, const u8 *perm, i8 *out, P4 p) {
    u32 i = gid();
    if (i >= p.w) return;
    out[i] = i < p.x ? (i8)(input[i] + factor[(size_t)(i / p.y) * p.z + perm[i % p.y]]) : (i8)0;
}

extern "C" __global__ void group_sums(const i8 *input, const u8 *inverse, int *out, P4 p) {
    u32 i = gid();
    if (i >= p.x) return;
    int sum = 0;
    for (u32 start = 0; start < p.y; start += p.z) {
        u32 col = start + inverse[start + i % p.z];
        if (col < p.y) sum += input[(size_t)(i / p.z) * p.y + col];
    }
    out[i] = sum;
}

extern "C" __global__ void remove_noise(const int *raw, const int *sums_a, const int *sums_b,
                                        const i8 *al, const i8 *br, int *c, P4 p) {
    u32 i = gid();
    if (i >= p.x) return;
    u32 v = (u32)raw[i];
    for (u32 t = 0; t < p.z; ++t) {
        size_t a = (size_t)(i / p.y) * p.z + t, b = (size_t)(i % p.y) * p.z + t;
        v -= (u32)(sums_a[a] * (int)br[b]) + (u32)(sums_b[b] * (int)al[a]);
    }
    c[i] = (int)v;
}

extern "C" __global__ void score_tiles(const CV *jp, const CV *seed, const CV *bound, CV *hash, u8 *hit, P4 p) {
    u32 i = gid();
    if (i >= p.x) return;
    CV v = compress(seed[0], jp[2 * i], jp[2 * i + 1], 0, 27);
    hash[i] = v;
    bool ok = true;
    for (u32 j = 0; j < 8; ++j)
        if (v.w[j] != bound[0].w[j]) ok = v.w[j] < bound[0].w[j];
    hit[i] = (u8)ok;
}
