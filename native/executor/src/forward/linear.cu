// Compiled after kernels.cu to share its BF16 conversions and reductions.
extern "C" __global__ void linear_embed(const int* ids, const bf16* table, bf16* x, int width) {
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        x[blockIdx.x * width + i] = table[ids[blockIdx.x] * width + i];
}

extern "C" __global__ void linear_bias(bf16* qkv, const bf16* bias, int width) {
    qkv += blockIdx.x * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        qkv[i] = narrow(widen(qkv[i]) + widen(bias[i]));
}

// Each block owns either a whole projection or one head. The extra query
// gate, when present, is interleaved with heads but excluded from RMSNorm.
extern "C" __global__ void linear_qk(bf16* qkv, const bf16* gain, int stride, int offset,
                                     int width, int step, float eps) {
    qkv += blockIdx.x * stride + offset + blockIdx.y * step;
    float sum = 0.f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        const float x = widen(qkv[i]);
        sum += x * x;
    }
    const float scale = rsqrtf(block_sum(sum) / width + eps);
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        qkv[i] = narrow(widen(qkv[i]) * scale * widen(gain[i]));
}

extern "C" __global__ void linear_rope_store(bf16* qkv, bf16* kv, const int* positions,
        const int* slots, int stride, int queries, int keys, int dim, int rotary,
        float theta, int step, int capacity) {
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    const bool key = h >= queries;
    bf16* src = qkv + t * stride + (key ? queries * step + (h - queries) * dim : h * step);
    bf16* dst = key ? kv + (slots[t] * keys + h - queries) * dim : src;
    if (key) dst[capacity * keys * dim + i] = src[keys * dim + i];
    if (i >= rotary) {
        if (key) dst[i] = src[i];
        return;
    }
    if (i >= rotary / 2) return;
    const float x = widen(src[i]), y = widen(src[i + rotary / 2]);
    const float angle = positions[t] * powf(theta, -2.f * i / rotary);
    float s, c;
    sincosf(angle, &s, &c);
    dst[i] = narrow(x * c - y * s);
    dst[i + rotary / 2] = narrow(y * c + x * s);
}

// One CTA per query head, including the 256-wide gated variant. The same
// page table handles ragged prefill, two rows sharing a prefix, and decode.
extern "C" __global__ void linear_attention(const bf16* qkv, const bf16* kv,
        const int* positions, const int* qo, const int* pages, const int* indices,
        bf16* ctx, bf16* gated, int stride, int queries, int keys, int dim, int step,
        int capacity, int page_width) {
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    const int row = t >= qo[1];  // checked limit of two rows
    indices += pages[row];
    const bf16* query = qkv + t * stride + h * step;
    const float q = widen(query[i]);
    float peak = -__uint_as_float(0x7f800000u), mass = 0.f, value = 0.f;
    for (int p = 0; p <= positions[t]; ++p) {
        const int slot = indices[p / page_width] * page_width + p % page_width;
        const int k = (slot * keys + h / (queries / keys)) * dim + i;
        const float score = block_sum(q * widen(kv[k])) * rsqrtf(float(dim));
        __syncthreads();  // all warps consumed the shared reduction before reuse
        const float next = fmaxf(peak, score);
        const float old = expf(peak - next), weight = expf(score - next);
        value = value * old + weight * widen(kv[capacity * keys * dim + k]);
        mass = mass * old + weight;
        peak = next;
    }
    const int o = (t * queries + h) * dim + i;
    const bf16 y = narrow(value / mass);
    ctx[o] = y;
    if (gated) gated[o] = narrow(widen(y) * widen(narrow(1.f / (1.f + expf(-widen(query[dim + i]))))));
}

extern "C" __global__ void linear_proxy(const bf16* output, const int* tails, bf16* selected,
                                        int width) {
    selected[blockIdx.x * 256 + threadIdx.x] = output[tails[blockIdx.x] * width + threadIdx.x];
}

extern "C" __global__ void delta_norm(bf16* residual, const bf16* update, bf16* hidden) {
    const int base = blockIdx.x * H + threadIdx.x;
    float x[4], sum = 0.f;
    for (int j = 0; j < 4; ++j) {
        const int i = base + j * 256;
        if (update) residual[i] = narrow(widen(residual[i]) + widen(update[i]));
        x[j] = widen(residual[i]);
        sum += x[j] * x[j];
    }
    const float scale = rsqrtf(block_sum(sum) / H + 1.e-6f);
    for (int j = 0; j < 4; ++j) hidden[base + j * 256] = narrow(x[j] * scale);
}

constexpr int CH = 16 * 128;
extern "C" __global__ void delta_conv(const bf16* raw, const bf16* weights, const bf16* prior,
                                     bf16* history, bf16* mixed, int count) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    float window[4] = {};
    for (int j = 0; j < 3; ++j) if (prior) window[j] = widen(prior[3 * i + j]);
    for (int t = 0; t < count; ++t) {
        const int at = t * 3 * CH + i;
        window[3] = widen(raw[at]);
        float x = 0.f;
        for (int j = 0; j < 4; ++j) x += window[j] * widen(weights[4 * i + j]);
        mixed[at] = narrow(x / (1.f + expf(-x)));
        for (int j = 0; j < 3; ++j) window[j] = window[j + 1];
    }
    for (int j = 0; j < 3; ++j) history[3 * i + j] = narrow(window[j]);
}

// A block owns one head. Lane i carries column i of FP32 memory through
// every token. Immutable input snapshots allow two forks of the same ticket.
extern "C" __global__ void delta_rule(const bf16* mixed, const bf16* a, const bf16* b,
        const float* log_a, const float* bias, const float* prior,
        float* state, bf16* output, int count) {
    const int h = blockIdx.x, i = threadIdx.x, base = h * D * D + i;
    __shared__ float query[D], key[D];
    float memory[D];
    for (int j = 0; j < D; ++j) memory[j] = prior ? prior[base + j * D] : 0.f;
    for (int t = 0; t < count; ++t) {
        const int at = t * 3 * CH + h * D + i;
        const float q = widen(mixed[at]), k = widen(mixed[at + CH]), v = widen(mixed[at + 2 * CH]);
        const float q_scale = rsqrtf(block_sum(q * q) + 1.e-6f);
        __syncthreads();
        const float k_scale = rsqrtf(block_sum(k * k) + 1.e-6f);
        query[i] = q * q_scale;
        key[i] = k * k_scale;
        __syncthreads();
        const float r = widen(a[t * 16 + h]) + bias[h];
        const float rate = fmaxf(r, 0.f) + log1pf(expf(-fabsf(r)));
        const float decay = expf(-expf(log_a[h]) * rate);
        const float beta = widen(narrow(1.f / (1.f + expf(-widen(b[t * 16 + h])))));
        float predicted = 0.f;
        for (int j = 0; j < D; ++j) {
            memory[j] *= decay;
            predicted += memory[j] * key[j];
        }
        const float error = (v - predicted) * beta;
        float y = 0.f;
        for (int j = 0; j < D; ++j) {
            memory[j] += key[j] * error;
            y += memory[j] * query[j];
        }
        output[t * CH + h * D + i] = narrow(y * rsqrtf(float(D)));
        __syncthreads();
    }
    for (int j = 0; j < D; ++j) state[base + j * D] = memory[j];
}

extern "C" __global__ void delta_gate(const bf16* y, const bf16* z, const bf16* gamma,
                                     bf16* gated) {
    const int i = blockIdx.x * D + threadIdx.x;
    const float x = widen(y[i]), gate = widen(z[i]);
    const float scale = rsqrtf(block_sum(x * x) / D + 1.e-6f);
    gated[i] = narrow(x * scale * widen(gamma[threadIdx.x]) * (gate / (1.f + expf(-gate))));
}
