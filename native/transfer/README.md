# Local KV transfers

`sgl-transfer` copies physical slots between two registered CUDA pools in one
process. A single UCX backend serves both directions. GPU 0 holds prefill KV
and GPU 1 holds decode KV. This is a native adapter for a serialized transfer
lane. The scheduler owns tickets, cancellation, slot validity and retirement.

## Build

Run `cargo test --locked --offline` for CPU checks with a populated Cargo cache.
The default build has no runtime dependencies. Only Linux builds with
`--features nixl` can construct a transfer lane. Other builds fail closed.

The Linux adapter uses the [official 1.3.2 Rust bindings](https://github.com/ai-dynamo/nixl/tree/de8115ca97d3f8fb63a4988e9b4d4a038b2e0f72/src/bindings/rust).
Provide g++ with C++20, libclang for bindgen, and a matching NIXL installation
with CUDA-capable UCX. For direct linking use a fresh Cargo target directory
and the prefix containing the development headers and shared libraries
`libnixl.so`, `libnixl_common.so` and `libnixl_build.so`.

```sh
NIXL_PREFIX=/opt/nvidia/nvda_nixl NIXL_NO_STUBS_FALLBACK=1 cargo build --locked --release --features nixl
```

Without headers, the [binding build script](https://github.com/ai-dynamo/nixl/blob/de8115ca97d3f8fb63a4988e9b4d4a038b2e0f72/src/bindings/rust/build.rs)
can build its [dynamic loader](https://github.com/ai-dynamo/nixl/blob/de8115ca97d3f8fb63a4988e9b4d4a038b2e0f72/src/bindings/rust/stubs.cpp).
This path still requires the matching `libnixl_capi.so` and its dependencies
on the runtime loader search path before process start. A missing library
returns `Unavailable`. A missing symbol can abort the process. Check the actual
CUDA wheel or installation for that exact library. Set `NIXL_PLUGIN_DIR` if
the UCX plugin is outside the default `plugins` directory beside libnixl.
The [upstream wheel tooling](https://github.com/ai-dynamo/nixl/blob/de8115ca97d3f8fb63a4988e9b4d4a038b2e0f72/contrib/wheel_add_ucx_plugins.py)
places those plugins in the package's `.libs/nixl` directory and UCX modules
in `.libs/ucx`.

For the Linux CUDA 12 [1.3.2 wheel](https://pypi.org/project/nixl-cu12/1.3.2/),
set `ROOT` to its installation directory. Keep other UCX installations
off the loader path. In a container with two visible GPUs, use

```sh
export LD_LIBRARY_PATH="$ROOT/.nixl_cu12.mesonpy.libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NIXL_PLUGIN_DIR="$ROOT/nixl_cu12.libs/nixl"
export UCX_MODULE_DIR="$ROOT/nixl_cu12.libs/ucx"
export UCX_TLS=self,sm,cuda_copy
```

The single local agent explicitly sets
[`ucx_error_handling_mode`](https://github.com/ai-dynamo/nixl/blob/de8115ca97d3f8fb63a4988e9b4d4a038b2e0f72/src/plugins/ucx/ucx_backend.cpp#L814-L821)
to `none`. The self transport cannot provide peer failure notifications.
Requiring them can break startup on hosts without a network interface
visible to UCX. This setting is specific to a single process. A remote
peer would need a separate failure and lifetime protocol. The executor
binds a CUDA primary context during registration and on each transfer
thread through completion. Both allocations already belong to the same
process, so the tested configuration excludes CUDA IPC. Both the agent
progress thread and UCX worker pool are disabled. The serialized lane
polls the transfer while its source context is current.

## Ownership and completion

The plugin retains both allocations and their CUDA contexts for the worker's
entire process lifetime. Pass one plane per contiguous tensor, ordered by
layer and component. A slot is one token. For example, Qwen K and V each
use one plane per layer with 2,048 bytes per slot for eight 128-wide BF16
heads. The caller checks dtype, shape, component order, allocation provenance
and visibility of prior device writes. The adapter checks extents, disjoint
addresses, slot alignment, common capacity and corresponding strides.

`copy(from, ranges)` takes nonempty, disjoint, half-open ranges of physical
slot indices. It submits all selected slices across all planes in one request
to the agent's [local connection](https://github.com/ai-dynamo/nixl/blob/de8115ca97d3f8fb63a4988e9b4d4a038b2e0f72/src/core/nixl_agent.cpp#L435-L450).
Exclude conflicting accesses from submission through completion, including
after cancellation. Call from a dedicated lane outside scheduler locks.
Only immediate NIXL success or a successful poll fences the copy. This trusts
[UCX endpoint flush and status](https://github.com/ai-dynamo/nixl/blob/de8115ca97d3f8fb63a4988e9b4d4a038b2e0f72/src/plugins/ucx/ucx_backend.cpp#L1237-L1308)
for visibility and quiescence. The caller still revalidates the ticket before
publishing residency or reusing pages.

Discard the worker incarnation on failure or panic. A failed post, failed
poll, unwind during submission or polling, or 30-second pending timeout
quarantines the lane and intentionally retains its request, descriptors,
registrations and agent to process exit. The timeout cannot interrupt a
blocked native call. A supervisor must terminate a stuck worker without
recycling its pools. Never report a timeout as a completion.

CPU tests exercise address planning and ownership with scripted statuses.
The [GPU checks](../../docs/device.md#reproduce-the-checks) include a
two-plane contents test and a separate real-model comparison. The adapter
and its dependencies remain outside the proof.
