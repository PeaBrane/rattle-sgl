// A synthetic matrix is addressed by its full, unsharded row-major offset.
// Generate one selected expert at a time, including the large BF16 V3 cases.
extern "C" __global__ void expert_fixture(bf16* weight, int count, int width,
                                        int inner, int local, int first,
                                        int down, int seed, float scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int stride = down ? local : local * width;
    const int base = down ? first : first * width;
    unsigned v = seed + base + (i / stride) * (down ? inner : inner * width) + i % stride;
    for (int j = 0; j < 2; ++j) v = (v ^ (v >> 16)) * 0x45d9f3bu;
    weight[i] = narrow((float(v & 255u) - 127.5f) * scale);
}

extern "C" __global__ void expert_activation(const bf16* projection, bf16* out,
                                            int local, int relu2) {
    const int row = blockIdx.x;
    const bf16* gate = projection + row * local * (relu2 ? 1 : 2);
    for (int i = threadIdx.x; i < local; i += blockDim.x) {
        if (relu2) {
            out[row * local + i] = nemo_square_relu(gate[i]);
        } else {
            const float x = widen(gate[i]);
            out[row * local + i] = narrow(x / (1.f + expf(-x)) * widen(gate[local + i]));
        }
    }
}
