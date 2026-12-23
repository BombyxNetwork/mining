#include <metal_stdlib>
using namespace metal;

struct CV { uint4 lo, hi; };
constant CV IV = {uint4(0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a),
                  uint4(0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19)};
constant CV SALT[2] = {
    {uint4(0x6c404982,0x1615eda0,0x92f61696,0xf876f0fc), uint4(0x2adbdb92,0x52b82370,0x1977d4f0,0x7b0190c3)},
    {uint4(0x32063011,0xca0163ec,0x71afe22b,0x4f4d3f8b), uint4(0x39c6e91a,0x04cce888,0x1d304448,0xa99ab871)}
};
constant uint PERM[16] = {2,6,3,10,7,0,4,13,1,11,12,5,9,14,15,8};

inline void mix4(thread uint4 &a, thread uint4 &b, thread uint4 &c, thread uint4 &d,
                 uint4 x, uint4 y) {
    a += b + x; d = rotate(d ^ a, uint4(16));
    c += d; b = rotate(b ^ c, uint4(20));
    a += b + y; d = rotate(d ^ a, uint4(24));
    c += d; b = rotate(b ^ c, uint4(25));
}

inline CV compress(CV key, CV left, CV right, uint counter, uint flags) {
    uint4 a = key.lo, b = key.hi, c = IV.lo, d = uint4(counter,0,64,flags);
    uint m[16];
    for (uint i=0; i<4; ++i) {
        m[i] = left.lo[i]; m[4+i] = left.hi[i];
        m[8+i] = right.lo[i]; m[12+i] = right.hi[i];
    }
    for (uint round=0; round<7; ++round) {
        mix4(a,b,c,d, uint4(m[0],m[2],m[4],m[6]), uint4(m[1],m[3],m[5],m[7]));
        b = b.yzwx; c = c.zwxy; d = d.wxyz;
        mix4(a,b,c,d, uint4(m[8],m[10],m[12],m[14]), uint4(m[9],m[11],m[13],m[15]));
        b = b.wxyz; c = c.zwxy; d = d.yzwx;
        uint tmp[16];
        for (uint i=0; i<16; ++i) tmp[i] = m[PERM[i]];
        for (uint i=0; i<16; ++i) m[i] = tmp[i];
    }
    return CV{a^c, b^d};
}

#define ARGS constant uint4 &p [[buffer(8)]], uint i [[thread_position_in_grid]]

kernel void chunks(device const CV *src [[buffer(0)]], device const CV *key [[buffer(1)]],
                   device CV *dst [[buffer(2)]], ARGS) {
    if (i >= p.x) return;
    CV v = key[0];
    for (uint b=0; b<16; ++b) {
        uint offset = 32*i + 2*b;
        uint flags = 16 | (b==0 ? 1 : 0) | (b==15 ? (p.x==1 ? 10 : 2) : 0);
        v = compress(v,src[offset],src[offset+1],i,flags);
    }
    dst[i] = v;
}

kernel void parents(device const CV *src [[buffer(0)]], device const CV *key [[buffer(1)]],
                    device CV *dst [[buffer(2)]], ARGS) {
    if (2*i >= p.x) return;
    CV v = src[2*i];
    if (2*i+1 < p.x) v = compress(key[0],v,src[2*i+1],0,p.x==2 ? 28 : 20);
    dst[i] = v;
}

kernel void derive(device const CV *ra [[buffer(0)]], device const CV *rb [[buffer(1)]],
                   device const CV *key [[buffer(2)]], device CV *seed [[buffer(3)]], ARGS) {
    if (i != 0) return;
    CV a = compress(SALT[0],ra[0],CV{uint4(p.x,0,0,0),uint4(0)},0,27);
    CV b = compress(SALT[1],rb[0],CV{uint4(p.y,0,0,0),uint4(0)},0,27);
    CV sb = compress(IV,key[0],b,0,11);
    seed[1] = sb;
    seed[0] = compress(IV,sb,a,0,11);
}

inline CV random_block(CV key, uint side, uint block, uint slot) {
    CV prefix = {uint4(0),uint4(0)};
    prefix.lo[slot] = block+1;
    return compress(key,prefix,CV{uint4(0x65745f41u+side,0x726f736e,0,0),uint4(0)},0,27);
}

kernel void uniform_noise(device const CV *seed [[buffer(0)]], device char *out [[buffer(1)]], ARGS) {
    if (i >= p.x) return;
    CV h = random_block(seed[p.y],p.y,i,0);
    for (uint j=0; j<8; ++j) {
        uint word = j<4 ? h.lo[j] : h.hi[j-4];
        for (uint b=0; b<4; ++b) out[i*32+j*4+b] = char((word>>(8*b)) & 127u)-64;
    }
}

kernel void shuffle_noise(device const CV *seed [[buffer(0)]], device uchar *perm [[buffer(1)]],
                          device uchar *inverse [[buffer(2)]], ARGS) {
    if (i >= p.x) return;
    uchar order[128];
    for (uint j=0; j<p.z; ++j) order[j] = uchar(j);
    for (uint b=p.z/8; b>0; --b) {
        CV h = random_block(seed[p.y],p.y,i*p.z/8+b-1,1);
        for (uint q=8; q>0; --q) {
            uint j = (b-1)*8+q-1;
            uint v = q<=4 ? h.lo[q-1] : h.hi[q-5];
            uint t = mulhi(j+1,v);
            uchar temp = order[j]; order[j] = order[t]; order[t] = temp;
        }
    }
    for (uint j=0; j<p.z; ++j) {
        perm[i*p.z+j] = order[j];
        inverse[i*p.z+order[j]] = uchar(j);
    }
}

kernel void add_noise(device const char *input [[buffer(0)]], device const char *factor [[buffer(1)]],
                      device const uchar *perm [[buffer(2)]], device char *out [[buffer(3)]], ARGS) {
    if (i >= p.w) return;
    out[i] = i < p.x ? input[i] + factor[i/p.y*p.z + perm[i%p.y]] : 0;
}

kernel void group_sums(device const char *input [[buffer(0)]], device const uchar *inverse [[buffer(1)]],
                       device int *out [[buffer(2)]], ARGS) {
    if (i >= p.x) return;
    int sum = 0;
    for (uint start=0; start<p.y; start+=p.z) {
        uint col = start + inverse[start + i%p.z];
        if (col<p.y) sum += input[i/p.z*p.y + col];
    }
    out[i] = sum;
}

kernel void remove_noise(device const int *raw [[buffer(0)]], device const int *sums_a [[buffer(1)]],
                         device const int *sums_b [[buffer(2)]], device const char *al [[buffer(3)]],
                         device const char *br [[buffer(4)]], device int *c [[buffer(5)]], ARGS) {
    if (i>=p.x) return;
    int v = raw[i];
    for (uint t=0; t<p.z; ++t) {
        uint a = i/p.y*p.z+t, b = i%p.y*p.z+t;
        v -= sums_a[a]*int(br[b]) + sums_b[b]*int(al[a]);
    }
    c[i] = v;
}

kernel void score_tiles(device const CV *jp [[buffer(0)]], device const CV *seed [[buffer(1)]],
                        device const CV *bound [[buffer(2)]], device CV *hash [[buffer(3)]],
                        device uchar *hit [[buffer(4)]], ARGS) {
    if (i>=p.x) return;
    CV v = compress(seed[0],jp[2*i],jp[2*i+1],0,27);
    hash[i] = v;
    bool ok = true;
    for (uint j=0; j<8; ++j) {
        uint x = j<4 ? v.lo[j] : v.hi[j-4];
        uint y = j<4 ? bound[0].lo[j] : bound[0].hi[j-4];
        if (x!=y) ok = x<y;
    }
    hit[i] = uchar(ok);
}
