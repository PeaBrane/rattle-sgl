// Shares BF16 conversion, SwiGLU and greedy selection with kernels.cu.
#if __CUDA_ARCH__ < 890
#error "Blockwise FP8 requires SM89 or newer"
#endif

__device__ inline unsigned short e4m3_pair(float lo, float hi) {
    unsigned short pair;
    // PTX places the first operand in the high byte.
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(pair) : "f"(hi), "f"(lo));
    return pair;
}

extern "C" __global__ void quantize_128(const bf16* x, unsigned* packed, float* scale) {
    const int index = blockIdx.x * 32 + threadIdx.x;
    float v[4], peak = 1.e-10f;
    for (int i = 0; i < 4; ++i) {
        v[i] = widen(x[index * 4 + i]);
        peak = fmaxf(peak, fabsf(v[i]));
    }
    for (int offset = 16; offset; offset >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, offset));
    const float step = peak / 448.f;
    if (!threadIdx.x) scale[blockIdx.x] = step;
    packed[index] = unsigned(e4m3_pair(v[0] / step, v[1] / step))
                  | (unsigned(e4m3_pair(v[2] / step, v[3] / step)) << 16);
}

// One warp per 16x8 output tile. Each 128-wide reduction block has its own
// activation and weight scales, so its four FP8 MMAs start from zero.
extern "C" __global__ void block_fp8(const unsigned* x, const unsigned* w,
                                    const float* xs, const float* ws, bf16* y,
                                    int rows, int n, int k) {
    const int lane = threadIdx.x, r = blockIdx.y * 16 + lane / 4;
    const int col = blockIdx.x * 8, c = col + (lane % 4) * 2;
    const int groups = k / 128, stride = k / 4;
    // Duplicate the last valid row in inactive lanes; every lane participates
    // in the MMA, but only requested rows can be written.
    const int a = min(r, rows - 1), b = min(r + 8, rows - 1);
    const unsigned* x0 = x + a * stride;
    const unsigned* x1 = x + b * stride;
    const unsigned* wt = w + (col + lane / 4) * stride;
    float out[4] = {};
    for (int g = 0; g < groups; ++g) {
        float p[4] = {};
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int i = g * 32 + t * 8 + lane % 4;
            asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(p[0]), "+f"(p[1]), "+f"(p[2]), "+f"(p[3])
                : "r"(x0[i]), "r"(x1[i]), "r"(x0[i+4]), "r"(x1[i+4]),
                  "r"(wt[i]), "r"(wt[i+4]));
        }
        const float scale = ws[(col / 128) * groups + g];
        const float s0 = xs[a * groups + g] * scale, s1 = xs[b * groups + g] * scale;
        out[0] += p[0] * s0;
        out[1] += p[1] * s0;
        out[2] += p[2] * s1;
        out[3] += p[3] * s1;
    }
    if (r < rows) {
        y[r * n + c] = narrow(out[0]);
        y[r * n + c + 1] = narrow(out[1]);
    }
    if (r + 8 < rows) {
        y[(r + 8) * n + c] = narrow(out[2]);
        y[(r + 8) * n + c + 1] = narrow(out[3]);
    }
}
