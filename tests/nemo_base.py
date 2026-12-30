"""Run Nemotron's CUDA source with CPU threads and synthetic, weight-free inputs."""

from pathlib import Path
import subprocess
import tempfile


SOURCE = Path(__file__).resolve().parents[1] / "native/executor/src/forward"
HARNESS = r"""
#include <algorithm>
#include <barrier>
#include <bit>
#include <cassert>
#include <cmath>
#include <thread>
#include <vector>
using std::isfinite;
using std::vector;

// Emulate only CUDA intrinsics. The actual index arithmetic, reductions,
// masking, and writes below come from the same source the worker compiles.
struct Dim { int x, y; };
Dim blockIdx, blockDim;
thread_local Dim threadIdx;
std::barrier<>* block;
struct Warp { std::barrier<> sync{32}; float values[32]; } warps[8];
float __shfl_xor_sync(unsigned mask, float x, int offset) {
    assert(mask == 0xffffffffu);
    Warp& w = warps[threadIdx.x / 32];
    const int lane = threadIdx.x % 32;
    w.values[lane] = x;
    w.sync.arrive_and_wait();
    const float y = w.values[lane ^ offset];
    w.sync.arrive_and_wait();
    return y;
}
float __uint_as_float(unsigned x) { return std::bit_cast<float>(x); }
float rsqrtf(float x) { return 1.f / std::sqrt(x); }
unsigned short bf(float x) {
    const unsigned u = std::bit_cast<unsigned>(x);
    return (u + 0x7fffu + ((u >> 16) & 1)) >> 16;
}
#define __device__
#define __global__
#define __shared__ static
#define __syncthreads() block->arrive_and_wait()
#define asm(...) bits = bf(x)
#include "nemo.cu"
#undef asm

void launch(Dim index, int threads, auto kernel) {
    blockIdx = index;
    blockDim = {threads, 1};
    std::barrier<> sync(threads);
    block = &sync;
    vector<std::thread> workers;
    for (int i = 0; i < threads; ++i) {
        workers.emplace_back([&, i] {
            threadIdx = {i, 0};
            kernel();
        });
    }
    for (auto& worker : workers) worker.join();
}

void norm() {
    constexpr int h = 2688;
    int tokens[] = {2, 1};
    vector<bf16> table(3 * h), residual(2 * h), weight(h), hidden(2 * h, bf(1.f / 256));
    for (int i = 0; i < h; ++i) {
        table[h + i] = bf(i % 2 ? 1.f : 0.5f);
        table[2 * h + i] = bf(i % 2 ? -0.25f : 1.5f);
        weight[i] = bf(i % 3 ? 0.875f : -1.125f);
    }
    for (int t = 0; t < 2; ++t) {
        launch({t, 0}, 256, [&] { nemo_embed(tokens, table.data(), residual.data()); });
        launch({t, 0}, 128, [&] {
            nemo_add_norm(hidden.data(), residual.data(), weight.data(), t);
        });
        double ss = 0;
        for (int i = 0; i < h; ++i) {
            const auto x = bf(widen(table[tokens[t] * h + i]) + t / 256.f);
            assert(residual[t * h + i] == x);
            ss += widen(x) * widen(x);
        }
        const float scale = 1.f / sqrtf(float(ss / h) + 1.e-5f);
        for (int i = 0; i < h; ++i) {
            const auto unit = bf(widen(residual[t * h + i]) * scale);
            assert(hidden[t * h + i] == bf(widen(unit) * widen(weight[i])));
        }
    }
}

void attention(int start, int t, int head) {
    const int n = start + t + 1, base = t * 4096 + head * 128;
    vector<bf16> q(8192, bf(NAN)), k(1616 * 256, bf(NAN)), v(k), out(8192);
    vector<float> scores;
    // Poison the other KV head and every future key, including within a chunk.
    for (int p = 0; p < n; ++p) {
        float dot = 0;
        for (int d = 0; d < 128; ++d) {
            const int j = p * 256 + (head < 16 ? 0 : 128) + d;
            q[base + d] = bf((1 + d % 3) / 8.f);
            k[j] = bf(((p + d) % 13 + p % 7) / 8.f);
            v[j] = bf((3 * p + d) % 29 - 11.f);
            dot += widen(q[base + d]) * widen(k[j]);
        }
        scores.push_back(widen(bf(widen(bf(dot)) / sqrtf(128.f))));
    }
    launch({t, head}, 128, [&] { nemo_attention(q.data(), k.data(), v.data(), out.data(), start); });
    float top = *std::max_element(scores.begin(), scores.end()), mass = 0;
    for (float& x : scores) mass += (x = expf(x - top));
    for (int d = 0; d < 128; ++d) {
        float expected = 0;
        for (int p = 0; p < n; ++p)
            expected += widen(bf(scores[p] / mass)) * ((3 * p + d) % 29 - 11.f);
        assert(out[base + d] == bf(expected));
    }
}

void greedy() {
    constexpr int vocab = 131072;
    vector<bf16> logits(2 * vocab, bf(-4.f));
    logits[vocab + 257] = logits[2 * vocab - 1] = bf(-1.f);
    int result[] = {42, 0};
    for (float x : {-2.f, INFINITY, -INFINITY, NAN}) {
        logits[vocab + 8064] = bf(x);
        launch({1, 0}, 256, [&] { nemo_greedy(logits.data(), result); });
        assert(result[0] == 42 && result[1] == (isfinite(x) ? 257 : -1));
    }
}

int main() {
    norm();
    attention(0, 0, 0);
    attention(0, 1, 15);
    attention(6, 1, 16);
    attention(132, 0, 31);
    attention(1615, 0, 17);
    greedy();
}
"""


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "nemo-base"
        subprocess.run(["c++", "-std=c++20", "-O2", "-pthread", "-I", SOURCE,
                        "-x", "c++", "-", "-o", binary], input=HARNESS, text=True, check=True)
        subprocess.run([binary], timeout=45, check=True, cwd=tmp)
    print("Nemotron CPU checks passed for embedding, residual RMS, causal GQA and greedy selection.")
