// Loaded only inside the test worker. No CUDA toolkit or physical device.
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

extern int PyGILState_Check(void);
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "driver assertion: %s\n", #x); _Exit(90); } } while (0)
typedef void *Handle;
typedef struct { int id; } Event;
static _Thread_local int current;
static _Atomic int issued, recorded, completed, pipeline;

void issue(int id, int async) {
    pipeline = async;
    issued = id;
}
int done(int id) { return completed >= id; }

int cuInit(unsigned flags) { return flags; }
int cuDeviceGet(int *out, int dev) { *out = dev; return 0; }
int cuDevicePrimaryCtxRetain(Handle *out, int dev) { *out = (Handle)12; return dev; }
int cuDevicePrimaryCtxRelease_v2(int dev) { return dev; }
int cuCtxPushCurrent_v2(Handle ctx) {
    CHECK(ctx == (Handle)12 && !current);
    current = 1;
    return 0;
}
int cuCtxPopCurrent_v2(Handle *out) {
    CHECK(current);
    current = 0;
    *out = (Handle)12;
    return 0;
}
int cuStreamGetCtx(Handle stream, Handle *out) {
    CHECK(current && stream == (Handle)77);
    *out = (Handle)12;
    return 0;
}
int cuStreamIsCapturing(Handle stream, int *out) {
    CHECK(current && stream == (Handle)77);
    *out = 0;
    return 0;
}
int cuEventCreate(Event **event, unsigned flags) {
    CHECK(current && flags == 2);
    *event = calloc(1, sizeof(Event));
    CHECK(*event);
    return 0;
}
int cuEventRecord(Event *event, Handle stream) {
    CHECK(current && stream == (Handle)77);
    event->id = issued;
    recorded = event->id;
    return 0;
}
int cuEventSynchronize(Event *event) {
    CHECK(current && !PyGILState_Check());
    // Force two outstanding launches. The parent bounds a stalled worker.
    if (pipeline && event->id == 1)
        while (recorded < 2) usleep(1000);
    completed = event->id;
    return 0;
}
int cuEventDestroy_v2(Event *event) { CHECK(current); free(event); return 0; }

#define STUB(name) int name(void) { CHECK(0); return -1; }
STUB(cuStreamCreate) STUB(cuStreamDestroy_v2) STUB(cuStreamSynchronize)
STUB(cuMemHostAlloc) STUB(cuMemFreeHost) STUB(cuMemcpyDtoHAsync_v2)
STUB(cuMemcpyHtoDAsync_v2) STUB(cuMemsetD8Async)
