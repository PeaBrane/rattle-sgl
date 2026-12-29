// NVRTC, SM80+. Rust validates the fixed Qwen3-0.6B layout and launches
// one block per token (or selected tail), with heads along grid.y.
using bf16 = unsigned short;
constexpr int D = 128, Q = 16, KV = 8, H = 1024, QKV = (Q + 2 * KV) * D;

__device__ inline float widen(bf16 x) {
    return __uint_as_float(unsigned(x) << 16);
}

__device__ inline bf16 narrow(float x) {
    bf16 bits;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(x));
    return bits;
}

__device__ inline float warp_sum(float x) {
    for (int offset = 16; offset; offset >>= 1)
        x += __shfl_xor_sync(0xffffffff, x, offset);
    return x;
}

__device__ inline float block_sum(float x) {
    __shared__ float sums[8];
    const unsigned lane = threadIdx.x % 32;
    x = warp_sum(x);
    if (!lane) sums[threadIdx.x / 32] = x;
    __syncthreads();
    return warp_sum(lane < blockDim.x / 32 ? sums[lane] : 0.f);
}

extern "C" __global__ void embed(const int* tokens, const bf16* embedding, bf16* residual) {
    for (int i = threadIdx.x; i < H; i += blockDim.x)
        residual[size_t(blockIdx.x) * H + i] = embedding[size_t(tokens[blockIdx.x]) * H + i];
}

extern "C" __global__ void add_norm(bf16* hidden, bf16* residual, const bf16* weight,
                                    float eps, int add) {
    const size_t base = size_t(blockIdx.x) * H + threadIdx.x;
    float x[4], squares = 0.f;
    // Keep the unrounded sum for normalization. Only the residual carried
    // into the next sublayer is rounded at the addition.
    for (int j = 0; j < 4; ++j) {
        const size_t i = base + j * 256;
        x[j] = widen(residual[i]);
        if (add) {
            x[j] += widen(hidden[i]);
            residual[i] = narrow(x[j]);
        }
        squares += x[j] * x[j];
    }
    const float scale = rsqrtf(block_sum(squares) / H + eps);
    for (int j = 0; j < 4; ++j)
        hidden[base + j * 256] = narrow(x[j] * scale * widen(weight[threadIdx.x + j * 256]));
}

extern "C" __global__ void qk_rope_store(bf16* qkv, const bf16* q_norm, const bf16* k_norm,
                                        const int* positions, const int* slots,
                                        bf16* key, bf16* value, float eps, float theta) {
    const size_t token = blockIdx.x, head = blockIdx.y, i = threadIdx.x;
    const bf16* weight = head < Q ? q_norm : k_norm;
    bf16* pair = qkv + token * QKV + head * D + i;
    float x = widen(pair[0]), y = widen(pair[D / 2]);
    const float scale = rsqrtf(block_sum(x * x + y * y) / D + eps);
    // Qwen rotates the two halves of the BF16-normalized head together.
    x = widen(narrow(x * scale * widen(weight[i])));
    y = widen(narrow(y * scale * widen(weight[i + D / 2])));
    const float angle = positions[token] * __powf(1.f / theta, float(i) / (D / 2));
    float s, c;
    __sincosf(angle, &s, &c);
    bf16* dst = pair;
    if (head >= Q) {
        const size_t offset = (size_t(slots[token]) * KV + head - Q) * D + i;
        dst = key + offset;
        value[offset] = pair[KV * D];
        value[offset + D / 2] = pair[KV * D + D / 2];
    }
    dst[0] = narrow(x * c - y * s);
    dst[D / 2] = narrow(y * c + x * s);
}

struct alignas(8) Four { bf16 x[4]; };

extern "C" __global__ void paged_attention(const Four* qkv, const Four* key, const Four* value,
                                          const int* positions, const int* qo, const int* kv,
                                          const int* indices, bf16* context, int page_size, int rows) {
    const int token = blockIdx.x, head = blockIdx.y, tid = threadIdx.x;
    const int warp = tid / 32, lane = tid % 32;
    // qo and kv are exclusive offsets in the token and page arrays respectively.
    int row = 0;
    while (row + 1 < rows) {
        int mid = (row + rows) / 2;
        if (qo[mid] <= token) row = mid;
        else rows = mid;
    }
    indices += kv[row];
    const Four query = qkv[(size_t(token) * QKV + head * D) / 4 + lane];
    // Four independent online softmaxes over interleaved causal positions.
    // Using absolute positions includes cached prefixes and masks future
    // keys already written by the same prefill chunk.
    float peak = -__uint_as_float(0x7f800000u), mass = 0.f, acc[4] = {};
    for (int p = warp; p <= positions[token]; p += 4) {
        const size_t slot = size_t(indices[p / page_size]) * page_size + p % page_size;
        const size_t offset = (slot * KV + head / (Q / KV)) * (D / 4) + lane;
        const Four k = key[offset], v = value[offset];
        float dot = 0.f;
        for (int i = 0; i < 4; ++i) dot += widen(query.x[i]) * widen(k.x[i]);
        const float score = warp_sum(dot) * rsqrtf(float(D));
        const float next = fmaxf(peak, score);
        const float old = expf(peak - next), weight = expf(score - next);
        mass = mass * old + weight;
        for (int i = 0; i < 4; ++i) acc[i] = acc[i] * old + weight * widen(v.x[i]);
        peak = next;
    }
    __shared__ float peaks[4], masses[4], partial[4][D];
    if (!lane) {
        peaks[warp] = peak;
        masses[warp] = mass;
    }
    for (int i = 0; i < 4; ++i) partial[warp][lane * 4 + i] = acc[i];
    __syncthreads();
    // Empty stripes have peak -inf and contribute zero. Position zero is
    // always valid, so at least one stripe is populated.
    const float top = fmaxf(fmaxf(peaks[0], peaks[1]), fmaxf(peaks[2], peaks[3]));
    float sum = 0.f, denom = 0.f;
    for (int w = 0; w < 4; ++w) {
        const float scale = expf(peaks[w] - top);
        denom += masses[w] * scale;
        sum += partial[w][tid] * scale;
    }
    context[(size_t(token) * Q + head) * D + tid] = narrow(sum / denom);
}

extern "C" __global__ void silu_mul(const bf16* gate_up, bf16* activated, int intermediate) {
    const size_t base = size_t(blockIdx.x) * intermediate;
    for (int i = threadIdx.x; i < intermediate; i += blockDim.x) {
        const float x = widen(gate_up[2 * base + i]);
        const float up = widen(gate_up[2 * base + intermediate + i]);
        activated[base + i] = narrow((x / (1.f + expf(-x))) * up);
    }
}

extern "C" __global__ void gather(const bf16* hidden, const int* tails, bf16* selected) {
    for (int i = threadIdx.x; i < H; i += blockDim.x)
        selected[size_t(blockIdx.x) * H + i] = hidden[size_t(tails[blockIdx.x]) * H + i];
}

struct Pick { float score; int id; };

__device__ inline Pick best(Pick a, Pick b) {
    return a.score > b.score || (a.score == b.score && a.id < b.id) ? a : b;
}

extern "C" __global__ void greedy(const bf16* logits, int* predictions, int vocab) {
    const int tid = threadIdx.x;
    const float inf = __uint_as_float(0x7f800000u);
    Pick pick = {-inf, vocab};
    for (int i = tid; i < vocab; i += blockDim.x) {
        const float x = widen(logits[size_t(blockIdx.x) * vocab + i]);
        if (!isfinite(x)) {
            pick = {inf, -1};
            break;
        }
        pick = best(pick, {x, i});
    }
    __shared__ Pick winners[256];
    winners[tid] = pick;
    for (int n = 128; n; n >>= 1) {
        __syncthreads();
        if (tid < n) winners[tid] = best(winners[tid], winners[tid + n]);
    }
    if (!tid) predictions[blockIdx.x] = winners[0].id;
}
