// Nemotron-H Nano, one unpadded sequence. The projection packs gate, x, B, C, dt.
// A cold pass may have any length. A continuing pass consumes exactly one token.
extern "C" __global__ void nemo_conv(const bf16* proj, const bf16* weight, const bf16* bias,
                                    const float* dt_bias, const float* a_log, bf16* history,
                                    bf16* xbc, float* steps, int tokens, int start) {
    const int t = blockIdx.y;
    const bf16* row = proj + 10304 * t;
    if (blockIdx.x == 48) {
        const int head = threadIdx.x;
        if (head < 64) {
            const float u = widen(row[10240 + head]) + dt_bias[head];
            // The fused scan uses softplus without the initialization-time dt bounds.
            const float dt = u > 20.f ? u : log1pf(expf(u));
            steps[128 * t + head] = dt;
            steps[128 * t + 64 + head] = expf(-expf(a_log[head]) * dt);
        }
        return;
    }

    const int channel = blockIdx.x * 128 + threadIdx.x;
    bf16 taps[4];
    float sum = widen(bias[channel]);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int p = t + j - 3;
        taps[j] = p >= 0 ? proj[10304 * p + 4096 + channel]
                         : start ? history[(p + 3) * 6144 + channel] : 0;
        sum += widen(taps[j]) * widen(weight[4 * channel + j]);
    }
    xbc[6144 * t + channel] = narrow(sum / (1.f + expf(-sum)));

    // Only a decode reads the old history. The same thread owns all three taps.
    if (t + 1 == tokens) {
        #pragma unroll
        for (int j = 0; j < 3; ++j)
            history[j * 6144 + channel] = taps[j + 1];
    }
}

extern "C" __global__ void nemo_scan(const bf16* xbc, const float* steps, const float* d,
                                    float* state, bf16* out, int tokens, int start) {
    // A warp keeps one channel's entire recurrent state in registers across time.
    const int lane = threadIdx.x % 32;
    const int channel = blockIdx.x * 8 + threadIdx.x / 32;
    const int head = channel / 64;
    const int group = head / 8;
    float* saved = state + channel * 128 + lane;
    float s[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        s[j] = start ? saved[32 * j] : 0.f;

    const float skip = d[head];
    for (int t = 0; t < tokens; ++t) {
        const bf16* row = xbc + 6144 * t;
        const bf16* b = row + 4096 + 128 * group + lane;
        const bf16* c = b + 1024;
        const float x = widen(row[channel]);
        const float dt = steps[128 * t + head];
        const float decay = steps[128 * t + 64 + head];
        float dot = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            s[j] = decay * s[j] + (dt * widen(b[32 * j])) * x;
            dot += s[j] * widen(c[32 * j]);
        }
        const float y = warp_sum(dot) + skip * x;
        if (!lane) out[4096 * t + channel] = narrow(y);
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        saved[32 * j] = s[j];
}

extern "C" __global__ void nemo_gate_norm(const bf16* proj, const bf16* weight, bf16* out) {
    const int t = blockIdx.y;
    const int base = 512 * blockIdx.x + threadIdx.x;
    float x[2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = base + j * 256;
        const float gate = widen(proj[t * 10304 + i]);
        x[j] = widen(out[t * 4096 + i]) * (gate / (1.f + expf(-gate)));
    }
    const float squares = block_sum(x[0] * x[0] + x[1] * x[1]);
    const float inv = rsqrtf(squares / 512.f + 1e-5f);
    // Zamba2RMSNormGated casts the normalized values back before multiplying by gamma.
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = base + j * 256;
        out[t * 4096 + i] = narrow(widen(narrow(x[j] * inv)) * widen(weight[i]));
    }
}
