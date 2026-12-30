// Synchronous driver. Capture the CUDA arguments that address
// packed metadata, then read those addresses again at graph launch. No math.
#define _DEFAULT_SOURCE
#define _DARWIN_C_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "native ABI line %d: %s\n", __LINE__, #x); _Exit(90); } } while (0)
typedef void *Handle;
typedef uint64_t Device;
enum { PLANES = 56, SLOTS = 4096, SLOT_BYTES = 2048, WIDTH = 16, VOCAB = 151936 };
enum { PAGE_BYTES = PLANES * WIDTH * SLOT_BYTES, TIER_BYTES = 512 * PAGE_BYTES };
static unsigned char *tier;

static char context, stream, event;
static int depth, capturing, recorded;
static void *pending_readback;
static uint32_t pending_token;
static Device planes[PLANES];
static uint64_t cleared[SLOTS];

int cuInit(unsigned flags) { return flags; }
int cuDeviceGet(int *out, int i) { *out = i; return i; }
int cuDeviceGetAttribute(int *out, int key, int dev) { *out = key == 75 ? 8 : 0; return dev; }
int cuDevicePrimaryCtxRetain(Handle *out, int dev) { *out = &context; return dev; }
int cuDevicePrimaryCtxRelease_v2(int dev) { CHECK(!depth && !recorded && !capturing); return dev; }
int cuCtxPushCurrent_v2(Handle ctx) { CHECK(ctx == &context); ++depth; return 0; }
int cuCtxPopCurrent_v2(Handle *out) { CHECK(depth > 0); --depth; *out = &context; return 0; }
int cuStreamCreate(Handle *out, unsigned flags) { CHECK(flags == 1); *out = &stream; return 0; }
int cuStreamDestroy_v2(Handle s) { CHECK(s == &stream); return 0; }
int cuStreamGetCtx(Handle s, Handle *out) { CHECK(s == &stream); *out = &context; return 0; }
int cuStreamIsCapturing(Handle s, int *out) { CHECK(s == &stream); *out = capturing; return 0; }
int cuStreamSynchronize(Handle s) {
    CHECK(s == &stream && !capturing);
    if (pending_readback) {
        CHECK(depth > 0);
        memcpy(pending_readback, &pending_token, sizeof pending_token);
        pending_readback = NULL;
        fprintf(stderr, "mock readback drained\n");
    }
    return 0;
}
int cuEventCreate(Handle *out, unsigned flags) { CHECK(flags == 2); *out = &event; return 0; }
int cuEventRecord(Handle e, Handle s) {
    CHECK(e == &event && s == &stream && !recorded && !capturing);
    recorded = 1;
    return 0;
}
int cuEventDestroy_v2(Handle e) { CHECK(e == &event && !recorded); return 0; }
int cuEventSynchronize(Handle e) {
    CHECK(e == &event && recorded);
    recorded = 0;
    for (int i = 0; i < SLOTS; ++i) {
        if (!cleared[i]) continue;
        CHECK(cleared[i] == (UINT64_C(1) << PLANES) - 1);
        fprintf(stderr, "mock cleared %d\n", i);
        cleared[i] = 0;
    }
    return 0;
}

// A virtual device address consists of an allocation ID and a byte offset.
// Only buffers participating in host copies ever receive backing storage.
static struct { size_t bytes; unsigned char *data; } memory[512];
static unsigned allocations;
int cuMemAlloc_v2(Device *out, size_t bytes) {
    CHECK(bytes && bytes <= UINT32_MAX && ++allocations < 512);
    memory[allocations].bytes = bytes;
    *out = (Device)allocations << 32;
    return 0;
}
int cuMemFree_v2(Device addr) {
    unsigned id = addr >> 32;
    CHECK(id <= allocations && memory[id].bytes && !(uint32_t)addr);
    free(memory[id].data);
    memory[id].bytes = 0;
    return 0;
}
static void *access_bytes(Device addr, size_t n) {
    unsigned id = addr >> 32;
    size_t offset = (uint32_t)addr;
    CHECK(id <= allocations && n && offset + n <= memory[id].bytes);
    CHECK(memory[id].bytes <= 1 << 20);
    if (!memory[id].data) memory[id].data = calloc(1, memory[id].bytes);
    CHECK(memory[id].data);
    return memory[id].data + offset;
}
int cuMemHostAlloc(Handle *out, size_t n, unsigned flags) {
    CHECK(!flags);
    if (n == TIER_BYTES) {
        // Reserve the ABI's address range. Only host pages 0 and 511 have
        // backing storage. Any access to the interior fails the test.
        CHECK(!tier);
        tier = mmap(NULL, n, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
        CHECK(tier != MAP_FAILED);
        int rw = PROT_READ | PROT_WRITE;
        CHECK(!mprotect(tier, PAGE_BYTES, rw));
        CHECK(!mprotect(tier + n - PAGE_BYTES, PAGE_BYTES, rw));
        *out = tier;
        return 0;
    }
    CHECK(n <= PAGE_BYTES);
    *out = calloc(1, n);
    CHECK(*out);
    return 0;
}
int cuMemFreeHost(Handle p) {
    CHECK(!pending_readback);
    if (p == tier) {
        CHECK(!munmap(tier, TIER_BYTES));
        tier = NULL;
        fprintf(stderr, "mock tier released\n");
    } else {
        free(p);
    }
    return 0;
}
int cuMemcpyHtoDAsync_v2(Device dst, const void *src, size_t n, Handle s) {
    CHECK(s == &stream && !capturing);
    if (tier) {
        // Compare the wire tag to the actual kernel destination. A symmetric
        // K/V swap would otherwise be invisible on a successful round trip.
        unsigned plane = *(const uint8_t *)src;
        CHECK(plane < PLANES && planes[plane] == dst - (uint32_t)dst);
    }
    memcpy(access_bytes(dst, n), src, n);
    return 0;
}
int cuMemcpyDtoHAsync_v2(void *dst, Device src, size_t n, Handle s) {
    CHECK(s == &stream && !capturing && !pending_readback);
    void *data = access_bytes(src, n);
    // The first live request uses a sentinel prediction that warmup never emits.
    // Model an enqueue error that leaves the pinned destination in use.
    if (getenv("SGL_FAIL_READBACK") && n == sizeof pending_token) {
        memcpy(&pending_token, data, n);
        if (pending_token == 150123) {
            pending_readback = dst;
            fprintf(stderr, "mock readback queued\n");
            return 42;
        }
    }
    memcpy(dst, data, n);
    return 0;
}
int cuMemsetD8Async(Device dst, uint8_t byte, size_t n, Handle s) {
    CHECK(s == &stream && !capturing && !byte && n && !(n % SLOT_BYTES));
    size_t offset = (uint32_t)dst;
    CHECK(!(offset % SLOT_BYTES) && offset + n <= SLOTS * SLOT_BYTES);
    unsigned p = 0;
    while (p < PLANES && planes[p] != dst - offset) ++p;
    CHECK(p < PLANES);
    uint64_t mask = UINT64_C(1) << p;
    for (size_t i = offset / SLOT_BYTES; i < (offset + n) / SLOT_BYTES; ++i) {
        CHECK(!(cleared[i] & mask));
        cleared[i] |= mask;
    }
    return 0;
}

typedef struct {
    unsigned count, rows, outputs, nplanes;
    Device tokens, positions, slots, qo, kv, pages, tails, predictions, logits;
} Pass;
static Pass pass;

static void execute(const Pass *p, int replay) {
    unsigned n = p->count, rows = p->rows, out = p->outputs;
    CHECK(p->nplanes == PLANES && rows && rows <= 8 && out <= 40 && out <= n);
    CHECK(p->tails || out == n);
    uint32_t *tokens = access_bytes(p->tokens, 4 * n);
    uint32_t *pos = access_bytes(p->positions, 4 * n);
    uint32_t *slots = access_bytes(p->slots, 4 * n);
    uint32_t *qo = access_bytes(p->qo, 4 * (rows + 1));
    uint32_t *kv = access_bytes(p->kv, 4 * (rows + 1));
    CHECK(!qo[0] && qo[rows] == n && !kv[0] && kv[rows] <= rows * SLOTS / WIDTH);
    uint32_t *pages = access_bytes(p->pages, 4 * kv[rows]);
    uint32_t *tails = p->tails ? access_bytes(p->tails, 4 * out) : NULL;
    uint32_t *result = access_bytes(p->predictions, 4 * out);
    for (unsigned r = 0; r < rows; ++r) {
        CHECK(qo[r] < qo[r+1] && qo[r+1] <= n && kv[r] < kv[r+1] && kv[r+1] <= kv[rows]);
        for (unsigned i = qo[r]; i < qo[r+1]; ++i) {
            unsigned j = kv[r] + pos[i] / WIDTH;
            CHECK(j < kv[r+1] && pages[j] < SLOTS / WIDTH);
            CHECK(slots[i] == pages[j] * WIDTH + pos[i] % WIDTH);
        }
    }
    // Echo a fingerprint including both the selected position and physical slot.
    for (unsigned i = 0; i < out; ++i) {
        unsigned j = tails ? tails[i] : i;
        CHECK(j < n);
        result[i] = (tokens[j] + 3 * pos[j] + 7 * slots[j]) % VOCAB;
    }
    fprintf(stderr, "mock %s %u %u %u\n", replay ? "replay" : "eager", tokens[0], rows, out);
}

int cuStreamBeginCapture_v2(Handle s, int mode) {
    CHECK(s == &stream && mode == 1 && !capturing);
    capturing = 1;
    return 0;
}
int cuStreamEndCapture(Handle s, Handle *out) {
    CHECK(s == &stream && capturing);
    capturing = 0;
    *out = &pass;
    return 0;
}
int cuGraphInstantiateWithFlags(Handle *out, Handle graph, uint64_t flags) {
    CHECK(graph == &pass && !flags);
    *out = malloc(sizeof pass);
    CHECK(*out);
    memcpy(*out, graph, sizeof pass);
    return 0;
}
int cuGraphLaunch(Handle exec, Handle s) {
    CHECK(s == &stream && !capturing);
    execute(exec, 1);
    return 0;
}
int cuGraphDestroy(Handle graph) { CHECK(graph == &pass); return 0; }
int cuGraphExecDestroy(Handle exec) { free(exec); return 0; }

int cuModuleGetFunction(Handle *out, Handle module, const char *name) {
    const char *names[] = {"embed", "add_norm", "qk_rope_store", "paged_attention",
                           "silu_mul", "gather", "greedy", NULL};
    for (int i = 0; names[i]; ++i)
        if (!strcmp(name, names[i])) { *out = (Handle)names[i]; return 0; }
    return 1;
}

#define PTR(i) (*(const Device *)args[i])
#define INT(i) (*(const int *)args[i])
int cuLaunchKernel(Handle fn, unsigned x, unsigned y, unsigned z, unsigned bx, unsigned by,
                   unsigned bz, unsigned smem, Handle s, void **args, void **extra) {
    CHECK(depth && s == &stream && !extra && x && y && z == 1 && by == 1 && bz == 1);
    const char *name = fn;
    if (!strcmp(name, "embed")) {
        pass = (Pass){.count=x, .tokens=PTR(0)};
    } else if (!strcmp(name, "qk_rope_store")) {
        CHECK(x == pass.count && y == 24 && bx == 64);
        pass.positions = PTR(3);
        pass.slots = PTR(4);
        for (int i = 5; i <= 6; ++i) {
            CHECK(pass.nplanes < PLANES);
            Device *plane = &planes[pass.nplanes++];
            CHECK(!*plane || *plane == PTR(i));
            *plane = PTR(i);
        }
    } else if (!strcmp(name, "paged_attention")) {
        CHECK(x == pass.count && y == 16 && bx == 128 && INT(8) == WIDTH);
        CHECK(pass.nplanes >= 2 && planes[pass.nplanes - 2] == PTR(1));
        CHECK(planes[pass.nplanes - 1] == PTR(2) && pass.positions == PTR(3));
        pass.qo = PTR(4);
        pass.kv = PTR(5);
        pass.pages = PTR(6);
        pass.rows = INT(9);
    } else if (!strcmp(name, "gather")) {
        pass.tails = PTR(1);
        pass.outputs = x;
    } else if (!strcmp(name, "greedy")) {
        CHECK(INT(2) == VOCAB && x == pass.outputs && PTR(0) == pass.logits);
        pass.predictions = PTR(1);
        if (!capturing) execute(&pass, 0);
    }
    return 0;
}

int cublasGemmEx(Handle h, int ta, int tb, int m, int n, int k, const void *alpha,
                 const void *a, int at, int lda, const void *b, int bt, int ldb,
                 const void *beta, void *c, int ct, int ldc, int compute, int algo) {
    CHECK(ta == 1 && !tb && lda == k && ldb == k && ldc == m);
    CHECK(at == 14 && bt == 14 && ct == 14 && compute == 68 && algo == -1);
    if (m == VOCAB) {
        CHECK(n > 0 && (!pass.tails || pass.outputs == (unsigned)n));
        pass.outputs = n;
        pass.logits = (uintptr_t)c;
    }
    return 0;
}

int cublasCreate_v2(Handle *out) { *out = &stream; return 0; }
int cublasDestroy_v2(Handle h) { return 0; }
int cublasSetStream_v2(Handle h, Handle s) { CHECK(s == &stream); return 0; }
int cublasSetMathMode(Handle h, int mode) { return 0; }
int cuModuleLoadData(Handle *out, const void *ptx) { *out = &stream; return 0; }
int cuModuleUnload(Handle module) { return 0; }
int nvrtcCreateProgram(Handle *out, const char *src, const char *name, int n,
                       const char *const *headers, const char *const *names) {
    *out = &stream;
    return 0;
}
int nvrtcCompileProgram(Handle p, int n, const char *const *opts) { return 0; }
int nvrtcGetProgramLogSize(Handle p, size_t *n) { return 1; }
int nvrtcGetProgramLog(Handle p, char *out) { return 1; }
int nvrtcGetPTXSize(Handle p, size_t *n) { *n = 1; return 0; }
int nvrtcGetPTX(Handle p, char *out) { *out = 0; return 0; }
int nvrtcDestroyProgram(Handle *p) { *p = NULL; return 0; }
