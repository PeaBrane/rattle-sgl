#!/usr/bin/env bash
# Exercise the checked scheduler and protocol binaries on x86-64 Linux.
set -euo pipefail
umask 077
unset CDPATH PYTHONOPTIMIZE

die() { printf '%s\n' "$*" >&2; exit 1; }

usage="usage: $0 NEW_OUTPUT_DIRECTORY [--frontend-follows|--mutations]"
[[ $# -ge 1 && $# -le 2 && $1 != -* ]] || die "$usage"
suite_option=${2:-}
case $suite_option in ''|--frontend-follows|--mutations) ;; *) die "$usage" ;; esac
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || die "x86-64 Linux required"
grep -qw avx2 /proc/cpuinfo || die "AVX2 required by the pinned Rattle compiler"
for program in curl git musl-gcc rustup zstd; do
    command -v "$program" >/dev/null || die "missing runner dependency: $program"
done

root=$(git -C "$(dirname -- "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
mkdir -- "$1"
out=$(realpath -- "$1")
scratch=$(mktemp -d "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/rattle-ci.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
export TMPDIR="$scratch" GIT_TERMINAL_PROMPT=0
export RATTLE_CACHE_DIR="${RATTLE_CACHE_DIR:-$scratch/bazel-cache}"
cd "$root"

# The source and toolchain pins are documented in docs/build.md.
revision=3237c1496bb7566637d2bacf51c67d8c984d4e56
upstream=$scratch/upstream
git init --quiet "$upstream"
git -C "$upstream" fetch --no-tags --depth 1 https://github.com/anthropics/rattle.git "$revision"
git -C "$upstream" checkout --quiet --detach FETCH_HEAD
[[ $(git -C "$upstream" rev-parse HEAD) == "$revision" ]] || die "expected Rattle $revision"

download() {
    curl --fail --location --silent --show-error --connect-timeout 30 --max-time 300 \
        --output "$2" "$1"
}

compiler_release=rattle-3237c1496-x86_64-linux
mkdir -- "$scratch/bin"
download https://releases.bazel.build/9.3.1/release/bazel-9.3.1-linux-x86_64 "$scratch/bin/bazel"
download "https://github.com/CS21B043/rattle-bench/releases/download/rattle-3237c1496/$compiler_release.tar.zst" \
    "$scratch/compiler.tar.zst"
printf '%s  %s\n' 05c736b843a8db2713e532f3c047bb35ba4d3f7d05e24341dc5c36dc4b74af8d \
    "$scratch/compiler.tar.zst" | sha256sum --check
tar --zstd -xf "$scratch/compiler.tar.zst" -C "$scratch"
install -Dm755 "$scratch/$compiler_release/rattle" "$upstream/rattle/build/rattle"
chmod +x "$scratch/bin/bazel"
export PATH="$scratch/bin:$PATH"

rust_version=1.90.0
rustup toolchain install "$rust_version" --profile minimal --no-self-update --target x86_64-unknown-linux-musl
export RUSTUP_TOOLCHAIN="$rust_version"

# Both build paths verify the installed compiler and Bazel digests.
if [[ $suite_option == --mutations ]]; then
    tools/mutations.sh "$upstream" "$out/controls"
    (cd "$out/controls" && sha256sum --check outputs.sha256)
    exit 0
fi

# One contract can produce a long context. Keep the first diagnostic and
# every failed goal visible even when the final context fills the tail.
proof_failure() {
    awk 'NR <= 25 || /^(error:|goal | *goal | *-->)/ { print }' "$1" >&2
    tail -n 80 "$1" >&2
}

if ! tools/build.sh "$upstream" "$out/checked"; then
    if [[ -f $out/checked/build.log ]]; then
        proof_failure "$out/checked/build.log"
    fi
    exit 1
fi
(cd "$out/checked" && sha256sum --check outputs.sha256)
binary=$out/checked/sgl

# Reuse the checked toolchain download. The formatting tools never build the server.
rustup toolchain install 1.100.1 --profile minimal --no-self-update
(
    cd "$upstream/rattle"
    bazel --batch --nosystem_rc --nohome_rc build --jobs=2 --spawn_strategy=local \
        --disk_cache="$RATTLE_CACHE_DIR/actions" --repository_cache="$RATTLE_CACHE_DIR/repos" \
        //tools/format/cli:rattle_format
)
RUSTUP_TOOLCHAIN=1.100.1 cargo build --locked --manifest-path "$upstream/antt/Cargo.toml" --bin antt
tools/format.sh "$upstream"

if ! RATTLE_ROUTE_CONTROL=1 RATTLE_AGENT_CONTROL=1 tools/build_protocols.sh "$upstream" "$out/protocols" \
    route pd hicache spec ranks delta dsa agent; then
    for log in "$out/protocols/"*.log; do
        if [[ -f $log ]]; then proof_failure "$log"; fi
    done
    exit 1
fi
(cd "$out/protocols" && sha256sum --check protocols.sha256)
route=$out/protocols/route

cargo build --locked --release --no-default-features --target-dir "$scratch/native" \
    --manifest-path native/executor/Cargo.toml 2>&1 | tee "$out/native-build.log"
worker=$scratch/native/release/sgl-executor
[[ -x $worker ]] || die "missing mock executor: $worker"
install -m 700 "$worker" "$out/mock-executor"
export SGL_EXECUTOR="$worker"

python=$root/.venv/bin/python
if [[ ! -x $python ]]; then
    uv venv --python 3.12 --no-python-downloads "$root/.venv" </dev/null
fi

run_case() {
    local name=$1
    shift
    printf '\n== %s ==\n' "$name"
    timeout --kill-after=10s 180s "$python" -B -u "$@" </dev/null 2>&1 | tee "$out/$name.log"
}

run_case unit -m unittest tests.test_compute_worker tests.test_split_peer tests.native_bench tests.engine_resources tests.scale
run_case route-index -m protocols.route.test_index "$route"
run_case agent-turn protocols/agent/test_turn.py "$out/protocols/agent"
run_case spec-batch -m tests.spec_batch "$binary" "$out/protocols/spec"
run_case delta-guard -m tests.delta_guard_smoke "$out/protocols/delta"
run_case crtc -m tests.crtc "$route"
run_case adaptive-route -m tests.adaptive_route "$route"
run_case backfill -m tests.backfill --binary "$binary"
run_case survivor -m tests.survivor "$binary"
run_case adversarial -m tests.adversarial --binary "$binary" --fork-matrix
for suite in peer_interleave reactor reactor_worker pd_reactor tier_reactor tier_pressure tp_reactor modes_ledger; do
    run_case "$suite" -m "tests.$suite" --binary "$binary"
done
for suite in pd_qwen tier_qwen; do
    run_case "$suite" -m "tests.$suite" --binary "$binary" --model mock \
        --out "$out/$suite.json" --deadline 135
done
run_case spec_reactor -m tests.spec_reactor --binary "$binary" --model mock
run_case native_ranks -m tests.native_ranks --binary "$binary" --executor "$worker"
run_case gpu-mock -m tests.gpu_correctness mock
run_case native_device -m tests.native_device "$binary" "$worker"
run_case native_modes -m tests.native_modes --binary "$binary" --worker "$worker" \
    --model mock --out "$out/native-modes.json"
run_case pipeline -m tests.pipeline --binary "$binary" --executor "$worker"
run_case pd-lazy -m tests.pd_lazy --binary "$binary"
run_case adaptive-split -m tests.adaptive_split "$binary"
# The --frontend variants include all base cases as well as HTTP clients.
if [[ $suite_option != --frontend-follows ]]; then
    run_case local-index -m tests.local_index "$binary" "$route"
    run_case peer-cache -m tests.peer_cache "$binary" "$worker" "$route"
fi
run_case split-peer -m tests.split_peer "$binary" "$worker"
run_case peer-faults -m tests.peer_faults "$binary" "$worker"
for mode in peer pd; do
    run_case "reuse-$mode" -m tests.reuse_parity --binary "$binary" --worker "$worker" \
        --model mock --mode "$mode" --report "$out/reuse-$mode.json"
done
run_case lane_overlap -m tests.lane_overlap --binary "$binary" --worker "$worker"
for mode in compute tier spec pd; do
    run_case "device-$mode" -m tests.device_parity --binary "$binary" --worker "$worker" \
        --model mock --mode "$mode" --rounds 1 --report "$out/device-$mode.json"
done
run_case pd-replay -m tests.device_parity --binary "$binary" --worker "$worker" \
    --model mock --mode pd --replay-pd --rounds 5 --report "$out/pd-replay.json"
run_case trace-faults -m tests.trace_faults "$out/pd-replay.json"
