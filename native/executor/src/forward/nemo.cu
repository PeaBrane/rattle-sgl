// NVRTC, SM80+. Nemotron-H Nano BF16, one contiguous sequence.
using bf16 = unsigned short;
constexpr int NEMO_H = 2688, NEMO_VOCAB = 131072, NEMO_CONTEXT = 1616;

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

// All threads participate, in whole warps. Allow repeated reductions per block.
__device__ inline float block_sum(float x) {
    __shared__ float sums[32];
    const unsigned lane = threadIdx.x % 32;
    x = warp_sum(x);
    if (!lane) sums[threadIdx.x / 32] = x;
    __syncthreads();
    const float total = warp_sum(lane < blockDim.x / 32 ? sums[lane] : 0.f);
    __syncthreads();
    return total;
}

extern "C" __global__ void nemo_embed(const int* tokens, const bf16* embedding, bf16* residual) {
    const int token = tokens[blockIdx.x];
    for (int i = threadIdx.x; i < NEMO_H; i += blockDim.x)
        residual[blockIdx.x * NEMO_H + i] = embedding[token * NEMO_H + i];
}

// 128 threads per token. The block residual and the unit-normalized vector
// both round to BF16 before the next operation in NemotronHRMSNorm.
extern "C" __global__ void nemo_add_norm(bf16* hidden, bf16* residual, const bf16* weight, int add) {
    const int offset = blockIdx.x * NEMO_H;
    float x[NEMO_H / 128], squares = 0.f;
    for (int j = 0; j < NEMO_H / 128; ++j) {
        const int i = offset + threadIdx.x + 128 * j;
        bf16 r = residual[i];
        if (add) {
            r = narrow(widen(r) + widen(hidden[i]));
            residual[i] = r;
        }
        x[j] = widen(r);
        squares += x[j] * x[j];
    }
    const float scale = rsqrtf(block_sum(squares) / NEMO_H + 1.e-5f);
    for (int j = 0; j < NEMO_H / 128; ++j) {
        const int i = threadIdx.x + 128 * j;
        hidden[offset + i] = narrow(widen(narrow(x[j] * scale)) * widen(weight[i]));
    }
}

// Grid (tokens, 32), 128 threads. K and V contain the entire prefix and
// the new chunk at [start, start + tokens). Q and output are chunk-local.
extern "C" __global__ void nemo_attention(const bf16* q, const bf16* key, const bf16* value,
                                          bf16* out, int start) {
    const int token = blockIdx.x, head = blockIdx.y, tid = threadIdx.x;
    const int lane = tid % 32, warp = tid / 32;
    const int base = token * 4096 + head * 128;
    const int kv = (head / 16) * 128;
    const int end = start + token + 1;
    __shared__ float scores[NEMO_CONTEXT], peaks[4];
    float query[4];
    for (int j = 0; j < 4; ++j) query[j] = widen(q[base + lane + 32 * j]);
    float peak = -__uint_as_float(0x7f800000u);
    for (int p = warp; p < end; p += 4) {
        float dot = 0.f;
        for (int j = 0; j < 4; ++j)
            dot += query[j] * widen(key[p * 256 + kv + lane + 32 * j]);
        // Eager attention rounds QK and its scale separately, then computes
        // softmax in FP32 and casts probabilities back before multiplying V.
        const float product = widen(narrow(warp_sum(dot)));
        const float score = widen(narrow(product * 0.08838834764831844f));
        if (!lane) scores[p] = score;
        peak = fmaxf(peak, score);
    }
    if (!lane) peaks[warp] = peak;
    __syncthreads();
    peak = fmaxf(fmaxf(peaks[0], peaks[1]), fmaxf(peaks[2], peaks[3]));
    float sum = 0.f;
    for (int p = tid; p < end; p += 128) {
        const float weight = expf(scores[p] - peak);
        scores[p] = weight;
        sum += weight;
    }
    const float mass = block_sum(sum);
    for (int p = tid; p < end; p += 128) scores[p] = widen(narrow(scores[p] / mass));
    __syncthreads();
    float result = 0.f;
    for (int p = 0; p < end; ++p) result += scores[p] * widen(value[p * 256 + kv + tid]);
    out[base + tid] = narrow(result);
}

struct NemoPick { float score; int id; };

__device__ inline NemoPick nemo_best(NemoPick a, NemoPick b) {
    return a.score > b.score || (a.score == b.score && a.id < b.id) ? a : b;
}

// 256 threads per row. A single non-finite logit invalidates the prediction.
extern "C" __global__ void nemo_greedy(const bf16* logits, int* predictions) {
    const int tid = threadIdx.x;
    const float inf = __uint_as_float(0x7f800000u);
    NemoPick pick = {-inf, NEMO_VOCAB};
    for (int i = tid; i < NEMO_VOCAB; i += 256) {
        const float x = widen(logits[blockIdx.x * NEMO_VOCAB + i]);
        if (!isfinite(x)) {
            pick = {inf, -1};
            break;
        }
        pick = nemo_best(pick, {x, i});
    }
    __shared__ NemoPick winners[256];
    winners[tid] = pick;
    for (int n = 128; n; n >>= 1) {
        __syncthreads();
        if (tid < n) winners[tid] = nemo_best(winners[tid], winners[tid + n]);
    }
    if (!tid) predictions[blockIdx.x] = winners[0].id;
}
