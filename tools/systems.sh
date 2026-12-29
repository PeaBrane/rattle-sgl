#!/usr/bin/env bash
# Import the checked proofs into the package-local namespace used by Rattle.
set -euo pipefail
revision=2c0e2c858a2d9796961036f23716fb10c2e7ed53
mode=${1:---check}
if [[ $# -gt 2 || ( $mode != --check && $mode != --write ) ]]; then
    echo "usage: $0 [--check|--write] [ANTT_SYSTEMS_CHECKOUT]" >&2
    exit 2
fi

scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
repo=${2:-"$scratch/upstream"}
if [[ $# -lt 2 ]]; then
    git init --quiet "$repo"
    git -C "$repo" fetch --quiet --depth=1 --no-tags https://github.com/PeaBrane/antt-systems.git "$revision"
fi
# Read committed blobs even when the optional checkout has local edits.
root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
sync_file() {
    local source=$1 target="$root/$2" staged="$scratch/staged"
    git --no-replace-objects -C "$repo" cat-file blob "$revision:$source" > "$scratch/blob"
    if [[ $source == src/Progress.antt ]]; then
        sed 's/^from Systems\.Accounting use /from Rattle.sgl.specs.Accounting use /' "$scratch/blob" > "$staged"
    else
        cp "$scratch/blob" "$staged"
    fi
    if [[ $mode == --write ]]; then
        mkdir -p "$(dirname "$target")"
        mv "$staged" "$target"
    else
        diff -u "$target" "$staged"
    fi
}
for module in Accounting Ownership Progress; do
    sync_file "src/$module.antt" "specs/$module.antt"
done
sync_file src/Fencing.antt protocols/agent/specs/Fencing.antt
sync_file LICENSE third_party/antt-systems/LICENSE
