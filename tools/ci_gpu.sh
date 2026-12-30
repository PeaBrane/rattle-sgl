#!/usr/bin/env bash
# Explicit, single-device probe on an already provisioned Linux runner.
set -euo pipefail
unset PYTHONOPTIMIZE
umask 077
[[ $# == 1 || ( $# == 2 && $2 == --stress ) ]] || {
    echo "usage: $0 NEW_OUTPUT_DIRECTORY [--stress]" >&2
    exit 2
}
: "${RATTLE:?prepared Rattle checkout required}" "${MODEL:?local Qwen3-0.6B snapshot required}"
: "${PYO3_PYTHON:?interpreter with PyTorch, FlashInfer and Transformers required}"
[[ $PYO3_PYTHON == /* && -x $PYO3_PYTHON && $MODEL == /* && -s $MODEL/model.safetensors ]]
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -- "$1"
out=$(realpath -- "$1")
cd "$(git -C "$(dirname -- "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
packages=$("$PYO3_PYTHON" -c 'import os, site; print(os.pathsep.join(site.getsitepackages()))')
export PYTHONPATH="$PWD:$packages"
"$PYO3_PYTHON" -c 'import torch; assert torch.cuda.device_count() == 1; print(torch.cuda.get_device_name())'
tools/build.sh "$RATTLE" "$out/checked"
(cd "$out/checked" && sha256sum -c outputs.sha256)
for feature in gpu native-gpu; do
    cargo build --release --locked --manifest-path native/executor/Cargo.toml \
        --features "$feature" --target-dir "$out/$feature"
done
timeout -k 15s 600s "$PYO3_PYTHON" -B -m tests.native_modes --binary "$out/checked/sgl" \
    --worker "$out/native-gpu/release/sgl-executor" --model "$MODEL" --out "$out/native-modes.json"
probe=("$PYO3_PYTHON" -B -m tests.runtime_gpu --binary "$out/checked/sgl" --model "$MODEL"
       --executor "$out/gpu/release/sgl-executor" --native "$out/native-gpu/release/sgl-executor")
timeout -k 15s 600s "${probe[@]}" --chat --out "$out/chat.json"
if [[ ${2:-} == --stress ]]; then
    timeout -k 15s 600s "${probe[@]}" --out "$out/stress.json"
fi
