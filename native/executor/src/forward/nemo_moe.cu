// Nemotron-H Nano: one routing group, six routed experts and one shared MLP.
constexpr int NEMO_E = 128, NEMO_TOP = 6, NEMO_MID = 1856;

// Grid (128, tokens), 128 threads. Keep the router and its dot products in FP32.
extern "C" __global__ void nemo_gate(const bf16* x, const float* router, float* logits) {
    const int expert = blockIdx.x, token = blockIdx.y;
    float dot = 0.f;
    #pragma unroll
    for (int j = 0; j < NEMO_H / 128; ++j) {
        const int i = threadIdx.x + 128 * j;
        dot += widen(x[token * NEMO_H + i]) * router[expert * NEMO_H + i];
    }
    const float total = block_sum(dot);
    if (!threadIdx.x) logits[token * NEMO_E + expert] = total;
}

// One warp per token. Bias affects the choice only. The six probabilities
// come from the original sigmoid scores, even when the correction is large.
extern "C" __global__ void nemo_route(const float* logits, const float* bias, int* ids, float* mix) {
    const int lane = threadIdx.x, token = blockIdx.x;
    const float inf = __uint_as_float(0x7f800000u);
    __shared__ float prob[NEMO_E];
    float score[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int e = lane + 32 * j;
        const float p = 1.f / (1.f + expf(-logits[token * NEMO_E + e]));
        prob[e] = p;
        score[j] = p + bias[e];
        // A bad score must propagate to the final finite check without
        // ever producing an invalid weight-table index.
        if (!isfinite(score[j])) {
            prob[e] = __uint_as_float(0x7fc00000u);
            score[j] = inf;
        }
    }
    __syncwarp();
    int id = 0;
    float weight = 0.f;
    #pragma unroll
    for (int k = 0; k < NEMO_TOP; ++k) {
        NemoPick best = {score[0], lane};
        #pragma unroll
        for (int j = 1; j < 4; ++j)
            best = nemo_best(best, {score[j], lane + 32 * j});
        #pragma unroll
        for (int d = 16; d; d >>= 1) {
            const float other = __shfl_xor_sync(0xffffffff, best.score, d);
            const int peer = __shfl_xor_sync(0xffffffff, best.id, d);
            best = nemo_best(best, {other, peer});
        }
        if (lane == k) {
            id = best.id;
            weight = prob[id];
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            if (lane + 32 * j == best.id) score[j] = -inf;
    }
    const float total = warp_sum(weight) + 1.e-20f;
    // Match expert-index accumulation order independently of selection order.
    int rank = 0;
    #pragma unroll
    for (int k = 0; k < NEMO_TOP; ++k)
        rank += __shfl_sync(0xffffffff, id, k) < id;
    if (lane < NEMO_TOP) {
        ids[token * NEMO_TOP + rank] = id;
        mix[token * NEMO_TOP + rank] = (weight / total) * 2.5f;
    }
}

__device__ inline bf16 nemo_square_relu(bf16 input) {
    const float x = widen(input);
    return x < 0.f ? bf16(0) : narrow(x * x);
}

// Shared expert, in place between the two cuBLAS projections.
extern "C" __global__ void nemo_relu2(bf16* shared) {
    shared += blockIdx.x * (2 * NEMO_MID);
    for (int i = threadIdx.x; i < 2 * NEMO_MID; i += 256)
        shared[i] = nemo_square_relu(shared[i]);
}

struct alignas(8) NemoFour { bf16 x[4]; };

// Decode: each warp streams one contiguous row of a selected projection.
// The up projection rounds to BF16 before the activation, like the shared MLP.
template<bool Up>
__device__ inline void nemo_matvec(const bf16* x, const bf16* const* tables, const int* ids, bf16* out) {
    constexpr int K = Up ? NEMO_H : NEMO_MID, M = Up ? NEMO_MID : NEMO_H;
    const int slot = blockIdx.y, row = blockIdx.x * 8 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const auto* w = reinterpret_cast<const NemoFour*>(tables[ids[slot]] + row * K);
    const auto* input = reinterpret_cast<const NemoFour*>(x + (Up ? slot / NEMO_TOP : slot) * K);
    float sums[4] = {};
    #pragma unroll 4
    for (int i = lane; i < K / 4; i += 32) {
        const NemoFour a = w[i], b = input[i];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            sums[j] += widen(a.x[j]) * widen(b.x[j]);
    }
    const float dot = warp_sum((sums[0] + sums[1]) + (sums[2] + sums[3]));
    if (!lane) out[slot * M + row] = Up ? nemo_square_relu(narrow(dot)) : narrow(dot);
}

extern "C" __global__ void nemo_up(const bf16* x, const bf16* const* up, const int* ids, bf16* middle) {
    nemo_matvec<true>(x, up, ids, middle);
}

extern "C" __global__ void nemo_down(const bf16* middle, const bf16* const* down, const int* ids, bf16* out) {
    nemo_matvec<false>(middle, down, ids, out);
}

// A warp multiplies 16 weight rows by up to eight tokens for the same
// expert. A and B are packed pairs. Each group of four lanes holds one
// row of A (and row + 8) and one column of B, split across two K halves.
template<bool Up>
__device__ inline void nemo_tile(const bf16* x, const bf16* w, bf16* out, int row, int slot) {
    constexpr int K = Up ? NEMO_H : NEMO_MID, M = Up ? NEMO_MID : NEMO_H;
    const int lane = threadIdx.x % 32, group = lane / 4, pair = lane % 4;
    const int source = __shfl_sync(0xffffffff, slot, group);
    const int input = source < 0 ? 0 : (Up ? source / NEMO_TOP : source);
    const auto* a = reinterpret_cast<const unsigned*>(w + (row + group) * K) + pair;
    const auto* b = reinterpret_cast<const unsigned*>(x + input * K) + pair;
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    #pragma unroll 4
    for (int i = 0; i < K / 2; i += 8) {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(a[i]), "r"(a[i + 4 * K]), "r"(a[i + 4]), "r"(a[i + 4 * K + 4]),
              "r"(b[i]), "r"(b[i + 4]));
    }
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int dest = __shfl_sync(0xffffffff, slot, pair * 2 + j);
        if (dest >= 0) {
            const bf16 top = narrow(j ? c1 : c0), bottom = narrow(j ? c3 : c2);
            bf16* y = out + dest * M + row + group;
            y[0] = Up ? nemo_square_relu(top) : top;
            y[8] = Up ? nemo_square_relu(bottom) : bottom;
        }
    }
}

// Prefill: grid (ceil(M / 128), 128 * ceil(tokens / 128)), 256 threads.
// Group a chunk's assignments in registers. The first eight lanes carry
// original output slots, so no global sorting, atomics or padded writes.
template<bool Up>
__device__ inline void nemo_tiled(const bf16* x, const bf16* const* tables, const int* ids,
                                  bf16* out, int tokens) {
    constexpr int M = Up ? NEMO_MID : NEMO_H;
    const int row = blockIdx.x * 128 + (threadIdx.x / 32) * 16;
    if (row >= M) return;
    const int lane = threadIdx.x % 32, expert = blockIdx.y % NEMO_E;
    const int first = (blockIdx.y / NEMO_E) * 128;
    const int end = (tokens < first + 128 ? tokens : first + 128) * NEMO_TOP;
    int slot = -1, count = 0;
    for (int start = first * NEMO_TOP; start < end; start += 32) {
        const int index = start + lane;
        unsigned hits = __ballot_sync(0xffffffff, index < end && ids[index] == expert);
        while (hits) {
            if (lane == count) slot = start + __ffs(hits) - 1;
            hits &= hits - 1;
            if (++count == 8) {
                nemo_tile<Up>(x, tables[expert], out, row, slot);
                count = 0;
                slot = -1;
            }
        }
    }
    if (count) nemo_tile<Up>(x, tables[expert], out, row, slot);
}

extern "C" __global__ void nemo_up_tiled(const bf16* x, const bf16* const* up, const int* ids,
                                          bf16* middle, int tokens) {
    nemo_tiled<true>(x, up, ids, middle, tokens);
}

extern "C" __global__ void nemo_down_tiled(const bf16* middle, const bf16* const* down, const int* ids,
                                            bf16* out, int tokens) {
    nemo_tiled<false>(middle, down, ids, out, tokens);
}

// One 256-thread block per token. Round the routed sum before the shared
// addition. The shared projection may also serve as the output buffer.
extern "C" __global__ void nemo_combine(const bf16* experts, const float* mix,
                                         const bf16* shared, bf16* out) {
    const int offset = blockIdx.x * NEMO_TOP;
    for (int i = threadIdx.x; i < NEMO_H; i += 256) {
        float sum = 0.f;
        #pragma unroll
        for (int j = 0; j < NEMO_TOP; ++j)
            sum += __fmul_rn(mix[offset + j], widen(experts[(offset + j) * NEMO_H + i]));
        const int dest = blockIdx.x * NEMO_H + i;
        out[dest] = narrow(widen(narrow(sum)) + widen(shared[dest]));
    }
}
