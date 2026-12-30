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
[[ $MODEL == /* && -s $MODEL/model.safetensors && -s $MODEL/tokenizer.json ]]
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -- "$1"
out=$(realpath -- "$1")
cd "$(git -C "$(dirname -- "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
python=${PARITY_PYTHON:-"$PWD/.venv/bin/python"}
[[ $python == /* && -x $python ]]
"$python" -c 'import torch; assert torch.cuda.device_count() == 1; print(torch.cuda.get_device_name())'
tools/build.sh "$RATTLE" "$out/checked"
(cd "$out/checked" && sha256sum -c outputs.sha256)
cargo build --release --locked --manifest-path native/executor/Cargo.toml --target-dir "$out/native"
args=(--binary "$out/checked/sgl" --model "$MODEL" --worker "$out/native/release/sgl-executor")
timeout -k 15s 600s "$python" -B -m tests.native_modes "${args[@]}" --out "$out/native-modes.json"
probe=("$python" -B -m tests.runtime_gpu "${args[@]}")
timeout -k 15s 600s "${probe[@]}" --chat --out "$out/chat.json"
if [[ ${2:-} == --stress ]]; then
    timeout -k 15s 600s "${probe[@]}" --out "$out/stress.json"
fi
