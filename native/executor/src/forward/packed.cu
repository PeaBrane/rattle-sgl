// NVRTC SM80+. Single-layer MLA and DSA use the executor's BF16 GEMMs.
using bf16 = unsigned short;
__device__ float fp(bf16 x) { return __uint_as_float(unsigned(x) << 16); }
__device__ bf16 bf(float x) {
    bf16 r;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
    return r;
}
__device__ float sum32(float x) {
    for (int i = 16; i; i /= 2) x += __shfl_xor_sync(0xffffffff, x, i);
    return x;
}
// All callers use 128 threads. Fence both sides for repeated reductions.
__device__ float sum128(float x) {
    __shared__ float scratch[4];
    int lane = threadIdx.x % 32;
    x = sum32(x);
    if (!lane) scratch[threadIdx.x / 32] = x;
    __syncthreads();
    x = sum32(lane < 4 ? scratch[lane] : 0.f);
    __syncthreads();
    return x;
}

extern "C" __global__ void rms(bf16* x, const void* gain, int count, int stride, float eps, int wide) {
    x += blockIdx.x * stride;
    float sq = 0;
    for (int i = threadIdx.x; i < count; i += 128) sq += fp(x[i]) * fp(x[i]);
    float scale = rsqrtf(sum128(sq) / count + eps);
    for (int i = threadIdx.x; i < count; i += 128) {
        float g = wide ? ((const float*)gain)[i] : fp(((const bf16*)gain)[i]);
        x[i] = bf(fp(x[i]) * scale * g);
    }
}

extern "C" __global__ void rotate(bf16* x, const float* phase, int stride, int start, int split) {
    int i = threadIdx.x;
    phase += blockIdx.x * 64;
    int a = split ? i : 2 * i, b = split ? i + 32 : a + 1;
    x += (blockIdx.x * gridDim.y + blockIdx.y) * stride + start;
    float u = fp(x[a]), v = fp(x[b]), s = phase[2*i], c = phase[2*i + 1];
    x[a] = bf(u * c - v * s);
    x[b] = bf(v * c + u * s);
}

// Scatter/gather the complete [normalized latent | rotary key] slot together.
extern "C" __global__ void packed_copy(const bf16* src, bf16* dst, const int* slots, int gather) {
    int t = blockIdx.x;
    src += (gather ? slots[t] : t) * 576;
    dst += (gather ? t : slots[t]) * 576;
    for (int i = threadIdx.x; i < 576; i += blockDim.x) dst[i] = src[i];
}

extern "C" __global__ void mla(const bf16* query, const bf16* w, const bf16* cache,
        const int* meta, bf16* latent, int nrows, int dim, int value, int width, float scale) {
    const int t = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    const int* pos = meta + gridDim.x;
    const int* qo = pos + 2 * gridDim.x;
    const int* kv = qo + nrows + 1;
    int row = 0;
    while (qo[row + 1] <= t) ++row;
    const int* pages = kv + nrows + 1 + kv[row];
    query += (t * gridDim.y + h) * (dim + 64);
    w += h * (dim + value) * 512;
    latent += (t * gridDim.y + h) * 512;
    // Absorb Wk into the non-rotary query. Compute causal online softmax
    // over the packed page table, never materializing full K/V per head.
    float q[4] = {}, acc[4] = {};
    for (int j = 0; j < dim; ++j)
        for (int i = 0; i < 4; ++i)
            q[i] += fp(query[j]) * fp(w[j * 512 + 128 * i + tid]);
    for (int i = 0; i < 4; ++i) q[i] = fp(bf(q[i]));
    float mass = 0, peak = -__uint_as_float(0x7f800000u);
    for (int p = 0; p <= pos[t]; ++p) {
        const bf16* k = cache + (pages[p / width] * width + p % width) * 576;
        float dot = tid < 64 ? fp(k[512 + tid]) * fp(query[dim + tid]) : 0.f;
        for (int i = 0; i < 4; ++i) dot += q[i] * fp(k[128 * i + tid]);
        float score = sum128(dot) * scale;
        float next = fmaxf(peak, score), prev = expf(peak - next), prob = expf(score - next);
        mass = mass * prev + prob;
        for (int i = 0; i < 4; ++i)
            acc[i] = acc[i] * prev + prob * fp(k[128 * i + tid]);
        peak = next;
    }
    for (int i = 0; i < 4; ++i) latent[128 * i + tid] = bf(acc[i] / mass);
}

extern "C" __global__ void expand_value(const bf16* latent, const bf16* w,
                                       bf16* out, int dim, int value) {
    int id = blockIdx.x * gridDim.y + blockIdx.y;
    w += (blockIdx.y * (dim + value) + dim) * 512;
    for (int v = threadIdx.x / 32; v < value; v += blockDim.x / 32) {
        float x = 0;
        for (int i = threadIdx.x % 32; i < 512; i += 32)
            x += fp(latent[id * 512 + i]) * fp(w[v * 512 + i]);
        x = sum32(x);
        if (!(threadIdx.x % 32)) out[id * value + v] = bf(x);
    }
}

extern "C" __global__ void normalize_key(bf16* key, const float* scale, const float* bias) {
    int i = threadIdx.x;
    key += blockIdx.x * 128;
    float x = fp(key[i]);
    x -= sum128(x) / 128;
    float inv = rsqrtf(sum128(x * x) / 128 + 1e-6f);
    key[i] = bf(x * inv * scale[i] + bias[i]);
}

extern "C" __global__ void head_weights(const bf16* x, const float* w, float* heads, int hidden) {
    float v = 0;
    for (int i = threadIdx.x; i < hidden; i += 128)
        v += fp(x[blockIdx.x * hidden + i]) * w[blockIdx.y * hidden + i];
    v = sum128(v);
    if (!threadIdx.x) heads[blockIdx.x * gridDim.y + blockIdx.y] = v * rsqrtf(float(gridDim.y));
}

// E4M3FN. Nearest-even rounding can carry into the next exponent.
__device__ unsigned char e4m3(float x) {
    int e = max(1, int(__float_as_uint(fabsf(x)) >> 23) - 120);
    int sig = __float2int_rn(ldexpf(fabsf(x), 10 - e));
    return (__float_as_uint(x) >> 24 & 128) | min(126, (e - 1) * 8 + sig);
}
__device__ float decode(unsigned char x) {
    int e = (x >> 3) & 15;
    float mag = ldexpf(float((x & 7) + (e ? 8 : 0)), max(e, 1) - 10);
    return x & 128 ? -mag : mag;
}

// DeepSeek transforms both operands into the same orthonormal basis,
// then stores only key codes and one scale per vector in the page pool.
extern "C" __global__ void index_encode(bf16* input, void* cache, float* scales,
                                       const int* slots, int query, int quantize) {
    int i = threadIdx.x;
    int offset = (blockIdx.x * gridDim.y + blockIdx.y) * 128 + i;
    int slot = slots[blockIdx.x];
    if (!quantize) {
        if (!query) ((bf16*)cache)[128 * slot + i] = input[offset];
        return;
    }
    __shared__ float h[128];
    float x = fp(input[offset]);
    for (int d = 1; d < 128; d *= 2) {
        h[i] = x;
        __syncthreads();
        x = h[i ^ d] + (i & d ? -x : x);
        __syncthreads();
    }
    x = fp(bf(x * rsqrtf(128.f)));
    h[i] = fabsf(x);
    __syncthreads();
    for (int d = 64; d; d /= 2) {
        if (i < d) h[i] = fmaxf(h[i], h[i + d]);
        __syncthreads();
    }
    float step = exp2f(ceilf(log2f(fmaxf(h[0], 1e-4f) / 448.f)));
    unsigned char code = e4m3(x / step);
    if (query) {
        input[offset] = bf(decode(code) * step);
    } else {
        ((unsigned char*)cache)[128 * slot + i] = code;
        if (!i) scales[slot] = step;
    }
}

extern "C" __global__ void index_gather(const void* cache, const float* scales,
                                       const int* pages, bf16* keys, int quantize) {
    int p = blockIdx.x, slot = pages[p / 64] * 64 + p % 64;
    int index = slot * 128 + threadIdx.x;
    keys[p * 128 + threadIdx.x] = quantize ?
        bf(decode(((const unsigned char*)cache)[index]) * scales[slot]) : ((const bf16*)cache)[index];
}

extern "C" __global__ void index_score(const bf16* q, const bf16* k, const float* weights,
                                       float* scores, int heads, int start, int end) {
    int t = blockIdx.x, p = blockIdx.y * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (p >= end) return;
    float score = 0;
    if (p <= t + start) {
        for (int h = 0; h < heads; ++h) {
            float dot = 0;
            for (int i = lane; i < 128; i += 32)
                dot += fp(q[(t * heads + h) * 128 + i]) * fp(k[p * 128 + i]);
            score += fmaxf(0.f, sum32(dot)) * weights[t * heads + h];
        }
        score *= rsqrtf(128.f);
    } else score = -__uint_as_float(0x7f800000u);
    if (!lane) scores[t * end + p] = score;
}

// A single CTA sorts each bounded causal row descending by score,
// then ascending by logical position for exact ties.
extern "C" __global__ void index_select(const float* scores, int* picks, int end, int width) {
    __shared__ float values[4096];
    __shared__ int ids[4096];
    const float neg = -__uint_as_float(0x7f800000u);
    scores += blockIdx.x * end;
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
        ids[i] = i;
        values[i] = i < end ? scores[i] : neg;
    }
    __syncthreads();
    for (int size = 2; size <= 4096; size *= 2) {
        for (int stride = size / 2; stride; stride /= 2) {
            for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
                int a = i + (i & -stride), b = a + stride;
                float x = values[a], y = values[b];
                int l = ids[a], r = ids[b];
                bool first = x > y || (x == y && l < r);
                if (first == bool(a & size)) {
                    values[a] = y; values[b] = x; ids[a] = r; ids[b] = l;
                }
            }
            __syncthreads();
        }
    }
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        picks[blockIdx.x * width + i] = values[i] == neg ? -1 : ids[i];
}
