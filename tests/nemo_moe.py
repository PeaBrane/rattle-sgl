"""Exercise the actual Nemotron MoE kernels with synthetic CPU warp and MMA primitives."""

from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


FORWARD = Path(__file__).resolve().parents[1] / "native/executor/src/forward"

SHIM = r"""
#include <algorithm>
#include <barrier>
#include <bit>
#include <cassert>
#include <cmath>
#include <thread>
#include <vector>
using namespace std;
using bf16 = unsigned short;
constexpr int NEMO_H = 2688;
struct Coord { int x, y; };
Coord blockIdx;
thread_local Coord threadIdx;
#define __device__
#define __global__
#define __shared__ static
float __uint_as_float(unsigned x) { return bit_cast<float>(x); }
float widen(bf16 x) { return __uint_as_float(unsigned(x) << 16); }
bf16 narrow(float v) {
    const unsigned x = bit_cast<unsigned>(v);
    return (x + 0x7fffu + ((x >> 16) & 1)) >> 16;
}
float __fmul_rn(float x, float y) { return x * y; }
int __ffs(unsigned mask) { return countr_zero(mask) + 1; }

barrier lanes(32);
void __syncwarp() { lanes.arrive_and_wait(); }
int lane() { return threadIdx.x % 32; }
template<class F> void warp(F work) {
    vector<thread> threads;
    for (int i = 0; i < 32; ++i)
        threads.emplace_back([&, i]{ threadIdx.x = i; work(); });
    for (auto& t : threads) t.join();
}
template<class T> T __shfl_sync(unsigned, T x, int src) {
    static T scratch[32];
    scratch[lane()] = x;
    __syncwarp();
    T result = scratch[src];
    __syncwarp();
    return result;
}
template<class T> T __shfl_xor_sync(unsigned m, T x, int diff) {
    return __shfl_sync(m, x, lane() ^ diff);
}
unsigned __ballot_sync(unsigned, bool hit) {
    static bool hits[32];
    hits[lane()] = hit;
    __syncwarp();
    unsigned mask = 0;
    for (int j = 0; j < 32; ++j) mask |= unsigned(hits[j]) << j;
    __syncwarp();
    return mask;
}
float warp_sum(float x) {
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(~0u, x, d);
    return x;
}
// Gate threads run in descending order so thread zero sees the complete sum.
float block_sum(float x) {
    static float total;
    if (threadIdx.x == 127) total = 0;
    return total += x;
}

// SM80 m16n8k16: gather A and B pairs from all 32 lanes, then compute
// each lane's four FP32 results independently of the kernel's pointer math.
void mma(float& c0, float& c1, float& c2, float& c3, unsigned a0, unsigned a1,
         unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    struct Fragment { unsigned a[4], b[2]; };
    static Fragment reg[32];
    reg[lane()] = {{a0, a1, a2, a3}, {b0, b1}};
    __syncwarp();
    float* c[] = {&c0, &c1, &c2, &c3};
    for (int j = 0; j < 4; ++j)
        for (int k = 0; k < 16; ++k) {
            const int offset = k % 8 / 2;
            unsigned a = reg[4 * (lane() / 4) + offset].a[2 * (k / 8) + j / 2];
            unsigned b = reg[4 * (2 * (lane() % 4) + j % 2) + offset].b[k / 8];
            *c[j] += widen(a >> (16 * (k % 2))) * widen(b >> (16 * (k % 2)));
        }
    __syncwarp();
}
"""

CASES = r"""
void routing() {
    // Four selected experts share one lane. A correction promotes a low
    // probability and an unselected expert has the highest raw score.
    int selected[] = {1, 31, 33, 65, 97, 127};
    float logits[256] = {}, bias[128] = {}, mix[12] = {};
    int ids[12] = {};
    vector<bf16> x(2 * NEMO_H, narrow(2));
    vector<float> gate(128 * NEMO_H);
    gate.back() = -1.25f;
    blockIdx = {127, 1};
    for (threadIdx.x = 127; threadIdx.x >= 0; --threadIdx.x)
        nemo_gate(x.data(), gate.data(), logits);
    assert(logits[255] == -2.5f);
    logits[128] = 5.f;
    logits[129] = 1.f;
    float total = 0.f;
    for (int id : selected) {
        bias[id] = 2.f;
        total += 1.f / (1.f + expf(-logits[128 + id]));
    }
    blockIdx = {1, 0};
    warp([&]{ nemo_route(logits, bias, ids, mix); });
    for (int i = 0; i < 6; ++i) {
        assert(ids[6 + i] == selected[i]);
        float p = 1.f / (1.f + expf(-logits[128 + selected[i]]));
        assert(abs(mix[6 + i] - 2.5f * p / total) < 1.e-6f);
    }
    vector<bf16> shared(2 * 3712, narrow(-3)), experts(12 * NEMO_H);
    shared.back() = narrow(2.5f);
    for (threadIdx.x = 0; threadIdx.x < 256; ++threadIdx.x) nemo_relu2(shared.data());
    assert(widen(shared[3711]) == -3 && shared[3712] == 0 && widen(shared.back()) == 6.25f);
    float sum = 0;
    for (int i = 0; i < 6; ++i) {
        experts[(7 + i) * NEMO_H - 1] = narrow(i - 2);
        sum += (i - 2) * mix[6 + i];
    }
    shared[2 * NEMO_H - 1] = narrow(-1.f);
    for (threadIdx.x = 0; threadIdx.x < 256; ++threadIdx.x)
        nemo_combine(experts.data(), mix, shared.data(), shared.data());
    assert(shared[2 * NEMO_H - 1] == narrow(widen(narrow(sum)) - 1.f));
}

template<bool Up> void projection() {
    constexpr int K = Up ? 2688 : 1856, M = Up ? 1856 : 2688;
    constexpr int T = 129, slots = T * 6, row = M - 16;
    const bf16 poison = 0x7fc0;
    vector<int> ids(slots, 11);
    // A full tile, a partial tile, and an assignment in the next token chunk.
    for (int i : {0, 11, 25, 36, 50, 67, 92, 115, 767, 773}) ids[i] = 93;
    vector<bf16> w(M * K), x((Up ? T : slots) * K), y(slots * M, poison), simple(slots * M, poison);
    const bf16* tables[128] = {};
    tables[93] = w.data();
    for (int r = row; r < M; ++r)
        for (int k = 0; k < K; ++k) w[r*K+k] = narrow((7*r + k*3 + k/31) % 13 - 6);
    for (int r = 0; r < (Up ? T : slots); ++r)
        for (int k = 0; k < K; ++k) x[r*K+k] = narrow((r*3 + k + k/7) % 11 - 5);
    for (int chunk : {0, 1}) {
        blockIdx = {row / 128, 93 + chunk * 128};
        warp([&]{
            threadIdx.x += (row % 128) / 16 * 32;
            if (Up) nemo_up_tiled(x.data(), tables, ids.data(), y.data(), T);
            else nemo_down_tiled(x.data(), tables, ids.data(), y.data(), T);
        });
    }
    blockIdx = {row / 8, 773};
    warp([&]{
        if (Up) nemo_up(x.data(), tables, ids.data(), simple.data());
        else nemo_down(x.data(), tables, ids.data(), simple.data());
    });
    for (int s = 0; s < slots; ++s) {
        assert(y[s*M + row - 1] == poison);
        for (int r = row; r < M; ++r) {
            bf16 result = poison;
            if (ids[s] == 93) {
                float dot = 0.f;
                for (int k = 0; k < K; ++k)
                    dot += widen(x[(Up ? s/6 : s)*K+k]) * widen(w[r*K+k]);
                result = narrow(dot);
                if (Up) result = narrow(powf(max(0.f, widen(result)), 2));
            }
            assert(y[s*M + r] == result);
            if (s == 773 && r == row) assert(simple[s*M + r] == result);
        }
    }
}

int main() {
    routing();
    projection<true>();
    projection<false>();
}
"""


def main():
    common = (FORWARD / "nemo.cu").read_text()
    pick = common[common.index("struct NemoPick"):common.index('extern "C" __global__ void nemo_greedy')]
    kernels = (FORWARD / "nemo_moe.cu").read_text()
    # Keep the actual PTX operand expressions. Only the tensor instruction
    # itself is replaced by its host-side fragment calculation.
    mma = re.search(r'asm\("mma\.sync\.aligned\.m16n8k16.*?\);', kernels, re.DOTALL)
    operands = re.findall(r'"(?:\+f|r)"\(([^()]+)\)', mma[0])
    assert len(operands) == 10
    source = kernels[:mma.start()] + "mma(" + ", ".join(operands) + ");" + kernels[mma.end():]
    with TemporaryDirectory() as tmp:
        binary = Path(tmp) / "moe"
        subprocess.run(["c++", "-std=c++20", "-O2", "-ffp-contract=off", "-fno-strict-aliasing",
                        "-pthread", "-x", "c++", "-", "-o", binary],
                       input=SHIM + pick + source + CASES, text=True, check=True)
        subprocess.run([binary], timeout=60, check=True)
    print("CPU mock passed for routing, shared expert, decode and tiled prefill")


if __name__ == "__main__":
    main()
