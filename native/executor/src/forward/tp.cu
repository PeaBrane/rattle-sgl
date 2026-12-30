// Synthetic rank-local parameters. Flattening each packed shard independently
// keeps generation reproducible without a checkpoint or a GPU-specific RNG.
__device__ inline float tp_value(unsigned i, unsigned seed, float scale) {
    unsigned x = i + seed * 0x9e3779b9u + 20261226u;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return (int(x >> 24) - 128) * scale;
}

extern "C" __global__ void tp_init(bf16* w, int n, int seed, float scale) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) w[i] = narrow(tp_value(i, seed, scale));
}

extern "C" __global__ void tp_router(float* gate, float* bias, int seed) {
    const int e = blockIdx.x;
    for (int i = threadIdx.x; i < NEMO_H; i += 128) {
        const int index = e * NEMO_H + i;
        const float x = tp_value(index, seed, 1.f / 131072.f);
        gate[index] = widen(narrow(x + (i == e ? 0.5f : 0.f)));
    }
    if (!threadIdx.x) bias[e] = tp_value(e, seed + 1, 1.f / 16384.f);
}

extern "C" __global__ void tp_embed(const int* tokens, bf16* residual) {
    const int t = blockIdx.x, token = tokens[t];
    for (int i = threadIdx.x; i < NEMO_H; i += 128) {
        float x = tp_value(token * NEMO_H + i, 1, 1.f / 64.f);
        if (i < 128) {
            x = 0.f;
            for (int j = 0; j < 6; ++j)
                if (i == (token + 19 * j) % 128) x = 5.f;
        }
        residual[t * NEMO_H + i] = narrow(x);
    }
}

// Metadata is tokens[n], row_ids[n], then (begin, end, start, pages[256])
// for each ragged row. Every full page and the private tail get a recurrent
// checkpoint. Forks read the old checkpoint and write only their own pages.
struct TpRow {
    int begin, end, start, pages[256];
    __device__ int page(int pos) const { return pages[pos / 16]; }
    __device__ int slot(int pos) const { return page(pos) * 16 + pos % 16; }
    __device__ int position(int t) const { return start + t - begin; }
    __device__ bool checkpoint(int t) const { return position(t) % 16 == 15 || t + 1 == end; }
};
__device__ inline const TpRow& tp_row(const int* meta, int n, int row) {
    return reinterpret_cast<const TpRow*>(meta + 2 * n)[row];
}

extern "C" __global__ void tp_conv(const int* meta, const bf16* proj, const bf16* weight,
                                  const bf16* bias, bf16* history, bf16* mixed, int n) {
    const int ch = blockIdx.x * 128 + threadIdx.x;
    const TpRow& row = tp_row(meta, n, blockIdx.y);
    bf16 taps[4] = {};
    if (row.start) {
        const int page = row.page(row.start - 1);
        for (int k = 0; k < 3; ++k) taps[k] = history[(page * 3 + k) * 3072 + ch];
    }
    for (int t = row.begin; t < row.end; ++t) {
        taps[3] = proj[t * 5152 + 2048 + ch];
        float sum = widen(bias[ch]);
        for (int k = 0; k < 4; ++k) sum += widen(taps[k]) * widen(weight[ch * 4 + k]);
        mixed[t * 3072 + ch] = narrow(sum / (1.f + expf(-sum)));
        for (int k = 0; k < 3; ++k) taps[k] = taps[k + 1];
        if (row.checkpoint(t)) {
            const int page = row.page(row.position(t));
            for (int k = 0; k < 3; ++k) history[(page * 3 + k) * 3072 + ch] = taps[k];
        }
    }
}

extern "C" __global__ void tp_scan(const int* meta, const bf16* proj, const bf16* mixed,
                                  float* saved, bf16* out, int n, int rank) {
    const int ch = blockIdx.x * 8 + threadIdx.x / 32;
    const int head = ch / 64, lane = threadIdx.x % 32;
    const TpRow& row = tp_row(meta, n, blockIdx.y);
    float state[4] = {};
    if (row.start) {
        const float* prev = saved + (row.page(row.start - 1) * 2048 + ch) * 128 + lane;
        for (int j = 0; j < 4; ++j) state[j] = prev[32 * j];
    }
    const float f = (rank * 32 + head) / 63.f;
    for (int t = row.begin; t < row.end; ++t) {
        const float u = widen(proj[t * 5152 + 5120 + head]) + (-4.5f + f);
        const float step = u > 20.f ? u : log1pf(expf(u));
        const float decay = expf(step * (-0.5f - 1.5f * f));
        const float x = widen(mixed[t * 3072 + ch]);
        const bf16* b = mixed + t * 3072 + 2048 + head / 8 * 128 + lane;
        float y = 0.f;
        for (int j = 0; j < 4; ++j) {
            state[j] = state[j] * decay + (step * x) * widen(b[32 * j]);
            y += state[j] * widen(b[512 + 32 * j]);
        }
        y = warp_sum(y) + x;
        if (!lane) out[t * 2048 + ch] = narrow(y);
        if (row.checkpoint(t)) {
            float* next = saved + (row.page(row.position(t)) * 2048 + ch) * 128 + lane;
            for (int j = 0; j < 4; ++j) next[32 * j] = state[j];
        }
    }
}

extern "C" __global__ void tp_norm_gate(const bf16* proj, bf16* out) {
    const int t = blockIdx.y;
    const int j = blockIdx.x * 512 + threadIdx.x;
    float x[2];
    for (int k = 0; k < 2; ++k) {
        const int i = j + 256 * k;
        const float gate = widen(proj[t * 5152 + i]);
        x[k] = widen(out[t * 2048 + i]) * (gate / (1.f + expf(-gate)));
    }
    const float inv = rsqrtf(block_sum(x[0] * x[0] + x[1] * x[1]) / 512.f + 1.e-5f);
    for (int k = 0; k < 2; ++k) out[t * 2048 + j + k * 256] = narrow(x[k] * inv);
}

extern "C" __global__ void tp_store(const int* meta, const bf16* qkv, bf16* kv, int n) {
    const int t = blockIdx.x;
    const TpRow& row = tp_row(meta, n, meta[n + t]);
    kv[row.slot(row.position(t)) * 256 + threadIdx.x] = qkv[t * 2304 + 2048 + threadIdx.x];
}

// Each local KV head serves sixteen query heads. One warp per query.
extern "C" __global__ void tp_attention(const int* meta, const bf16* qkv,
                                        const bf16* kv, bf16* out, int n) {
    const int t = blockIdx.x, head = blockIdx.y, lane = threadIdx.x;
    const TpRow& row = tp_row(meta, n, meta[n + t]);
    float q[4], y[4] = {};
    for (int j = 0; j < 4; ++j) q[j] = widen(qkv[t * 2304 + head * 128 + lane + 32 * j]);
    float peak = -__uint_as_float(0x7f800000u), mass = 0.f;
    for (int i = 0; i <= row.position(t); ++i) {
        const bf16* key = kv + 256 * row.slot(i) + lane;
        float score = 0.f;
        for (int j = 0; j < 4; ++j) score += q[j] * widen(key[32 * j]);
        score = warp_sum(score) * 0.08838834764831844f;
        const float next = fmaxf(peak, score);
        const float prev = expf(peak - next), weight = expf(score - next);
        for (int j = 0; j < 4; ++j)
            y[j] = prev * y[j] + weight * widen(key[128 + 32 * j]);
        mass = mass * prev + weight;
        peak = next;
    }
    for (int j = 0; j < 4; ++j)
        out[t * 2048 + head * 128 + lane + 32 * j] = narrow(y[j] / mass);
}

extern "C" __global__ void tp_relu2(bf16* shared) {
    for (int i = threadIdx.x; i < 1856; i += 256) {
        const int j = blockIdx.x * 1856 + i;
        shared[j] = nemo_square_relu(shared[j]);
    }
}

// For each selected expert the two GPUs own complementary 928-wide shards.
extern "C" __global__ void tp_expert(const bf16* x, const bf16* weights,
                                     const int* ids, bf16* out, int up) {
    const int K = up ? NEMO_H : 928, M = up ? 928 : NEMO_H;
    const int slot = blockIdx.y, r = blockIdx.x * 8 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const auto* w = reinterpret_cast<const NemoFour*>(weights + (ids[slot] * M + r) * K);
    const auto* input = reinterpret_cast<const NemoFour*>(x + (up ? slot / 6 : slot) * K);
    float dot = 0.f;
    for (int i = lane; i < K / 4; i += 32) {
        const NemoFour a = w[i], b = input[i];
        for (int j = 0; j < 4; ++j) dot += widen(a.x[j]) * widen(b.x[j]);
    }
    const bf16 y = narrow(warp_sum(dot));
    if (!lane) out[slot * M + r] = up ? nemo_square_relu(y) : y;
}

extern "C" __global__ void tp_tails(const int* meta, const bf16* hidden, bf16* tail, int n) {
    const int t = tp_row(meta, n, blockIdx.x).end - 1;
    for (int i = threadIdx.x; i < NEMO_H; i += 128)
        tail[blockIdx.x * NEMO_H + i] = hidden[t * NEMO_H + i];
}

// NCCL all-gather gives [rank, row, local_vocab]. Greedy expects [row, vocab].
extern "C" __global__ void tp_unpack(const bf16* gathered, bf16* logits) {
    const int row = blockIdx.x, rank = blockIdx.y;
    for (int i = threadIdx.x; i < 65536; i += 256)
        logits[(row * 2 + rank) * 65536 + i] = gathered[(rank * gridDim.x + row) * 65536 + i];
}
