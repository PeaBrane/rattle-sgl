"""Exercise the actual Nemotron-H CUDA indexing and recurrence on synthetic CPU data."""

from ctypes import CDLL, POINTER, c_float, c_int
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest


# Run warp lane zero last so it sees the completed sum. For block reductions,
# collect every input first and replay with the sum available to all threads.
CPU = r"""
#include <cmath>
#include <cstring>
#define __global__
using bf16 = float;
float widen(bf16 x) { return x; }
bf16 narrow(float x) {
    unsigned bits;
    std::memcpy(&bits, &x, 4);
    bits = (bits + 32767u + ((bits >> 16) & 1)) & 0xffff0000u;
    std::memcpy(&x, &bits, 4);
    return x;
}
float rsqrtf(float x) { return 1.f / std::sqrt(x); }
// Keep scratch symbols local when loaded into the Python process.
static struct { int x, y; } blockIdx, threadIdx;
static float dots[5], squares;
static int step;
static bool collect;
float warp_sum(float x) { return dots[step++] += x; }
float block_sum(float x) { return collect ? squares += x : squares; }
#include "nemo_mamba.cu"

extern "C" void run(float* proj, float* w, float* bias, float* dt, float* a, float* d,
                    float* gamma, float* history, float* state, float* xbc, float* steps,
                    float* raw, float* out, int tokens, int start) {
    for (blockIdx.y = 0; blockIdx.y < tokens; ++blockIdx.y)
        for (blockIdx.x = 0; blockIdx.x < 49; ++blockIdx.x)
            for (threadIdx.x = 0; threadIdx.x < 128; ++threadIdx.x)
                nemo_conv(proj, w, bias, dt, a, history, xbc, steps, tokens, start);
    for (blockIdx.x = 0; blockIdx.x < 512; ++blockIdx.x) {
        for (threadIdx.x = 255; threadIdx.x >= 0; --threadIdx.x) {
            if (threadIdx.x % 32 == 31) std::memset(dots, 0, sizeof dots);
            step = 0;
            nemo_scan(xbc, steps, d, state, raw, tokens, start);
        }
    }
    for (blockIdx.y = 0; blockIdx.y < tokens; ++blockIdx.y) {
        for (blockIdx.x = 0; blockIdx.x < 8; ++blockIdx.x) {
            squares = 0;
            int base = 4096 * blockIdx.y + 512 * blockIdx.x;
            for (int pass = 0; pass < 2; ++pass) {
                collect = pass == 0;
                std::memcpy(out + base, raw + base, 512 * sizeof(float));
                for (threadIdx.x = 0; threadIdx.x < 256; ++threadIdx.x)
                    nemo_gate_norm(proj, gamma, out);
            }
        }
    }
}
"""


def silu(x):
    return x / (1 + math.exp(-x))


def bf16(x):
    fraction, exponent = math.frexp(x)
    return math.ldexp(round(fraction * 256), exponent - 8)


class Mamba(unittest.TestCase):
    def test_prefill_and_decode(self):
        with TemporaryDirectory() as temp:
            src = Path(__file__).resolve().parents[1] / "native/executor/src/forward"
            lib = Path(temp) / "cpu.so"
            subprocess.run(
                ["c++", "-std=c++17", "-O2", "-shared", "-fPIC", "-I", str(src),
                 "-x", "c++", "-", "-o", str(lib)],
                input=CPU, text=True, check=True,
            )
            run = CDLL(str(lib)).run
            run.argtypes = [POINTER(c_float)] * 13 + [c_int, c_int]
            run.restype = None
            self.check_sequence(run)

    def check_sequence(self, run):
        def data(n, stride, scale):
            return (c_float * n)(*((i * stride % 113 - 56) / scale for i in range(n)))

        proj = data(5 * 10304, 37, 64)
        weights = data(6144 * 4, 23, 128)
        bias = data(6144, 7, 256)
        dt_bias = data(64, 11, 32)
        dt_bias[0], dt_bias[63] = -12, 100
        a_log, d = data(64, 3, 64), data(64, 5, 32)
        gamma = data(4096, 9, 32)
        history = (c_float * (3 * 6144))()
        state = (c_float * (4096 * 128))()

        def apply(start, n):
            inputs = (c_float * (10304 * n))(*proj[start * 10304:(start + n) * 10304])
            outputs = [(c_float * (n * width))() for width in (6144, 128, 4096, 4096)]
            run(inputs, weights, bias, dt_bias, a_log, d, gamma, history, state, *outputs, n, start)
            return outputs

        xbc, steps, raw, out = apply(0, 5)
        expected_state = bytes(state)
        for t in range(5):
            for i in range(6144):
                conv = bias[i] + sum(
                    weights[4 * i + 3 - lag] * proj[(t - lag) * 10304 + 4096 + i]
                    for lag in range(min(t + 1, 4))
                )
                value = silu(conv)
                self.assertIn(xbc[6144 * t + i], (bf16(value - 1e-7), bf16(value), bf16(value + 1e-7)))
            for g in range(8):
                base = g * 512
                y = [raw[t * 4096 + i] * silu(proj[t * 10304 + i]) for i in range(base, base + 512)]
                rms = math.sqrt(sum(x * x for x in y) / 512 + 1e-5)
                for i, x in enumerate(y, base):
                    # FP32 reduction order can put a value on either side of a BF16 midpoint.
                    normalized = x / rms
                    expected = [bf16(bf16(normalized * k) * gamma[i]) for k in (1 - 2e-6, 1 + 2e-6)]
                    self.assertIn(out[t * 4096 + i], expected)

        # Check both ends of each head against a scalar recurrence in double precision.
        for head in range(64):
            for channel in (64 * head, 64 * head + 63):
                s = [0.] * 128
                for t in range(5):
                    dt = math.log1p(math.exp(proj[t * 10304 + 10240 + head] + dt_bias[head]))
                    self.assertTrue(math.isclose(steps[t * 128 + head], dt, rel_tol=1e-6))
                    decay = math.exp(-math.exp(a_log[head]) * dt)
                    x = xbc[6144 * t + channel]
                    b = 6144 * t + 4096 + (head // 8) * 128
                    s = [old * decay + dt * x * xbc[b + i] for i, old in enumerate(s)]
                    y = d[head] * x + sum(v * xbc[b + 1024 + i] for i, v in enumerate(s))
                    tol = max(1e-7, abs(y) * 2e-6)
                    self.assertIn(raw[4096 * t + channel], (bf16(y - tol), bf16(y), bf16(y + tol)))
                for i, v in enumerate(s):
                    self.assertTrue(math.isclose(state[channel * 128 + i], v, rel_tol=1e-5, abs_tol=1e-7))

        # Start over with live state, including a prompt shorter than the convolution.
        for n in range(1, 5):
            parts = [bytes(apply(0, n)[3])]
            for t in range(n, 5):
                parts.append(bytes(apply(t, 1)[3]))
            self.assertEqual(b"".join(parts), bytes(out))
            for i, t in enumerate((2, 3, 4)):
                self.assertEqual(history[6144 * i:6144 * (i + 1)], proj[t * 10304 + 4096:t * 10304 + 10240])
            self.assertEqual(bytes(state), expected_state)


if __name__ == "__main__":
    unittest.main()
