#!/usr/bin/env bash
# Reuse the isolated scheduler toolchain and build rule pins.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/build.sh"
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
(( $# >= 3 )) || die "usage: $0 RATTLE_CHECKOUT NEW_OUTPUT_DIRECTORY PROTOCOL..."
prepare "$1" "$2"
shift 2
targets=()
for name in "$@"; do
    case $name in pd|hicache|spec|route|ranks) ;; *) die "unknown protocol: $name";; esac
    lane="$workspace/pilot/$name"
    mkdir "$lane"
    cmp "$repo/protocols/$name/BUILD.bazel" "$package/BUILD.bazel"
    (
        cd "$repo/protocols/$name"
        shopt -s globstar nullglob dotglob
        cp --parents BUILD.bazel src/**/*.rt proofs/**/*.antt specs/**/*.antt "$lane"
        sha256sum BUILD.bazel src/**/*.rt proofs/**/*.antt specs/**/*.antt
    ) > "$out/$name.inputs.sha256"
    targets+=("//pilot/$name:sgl")
done
run_bazel protocols "${targets[@]}"
(( bazel_exit == 0 )) || die "proof build failed, see $out/protocols.log"
for name in "$@"; do
    lane="$workspace/pilot/$name"
    (cd "$lane" && sha256sum --check --quiet "$out/$name.inputs.sha256")
    binary="$workspace/bazel-bin/pilot/$name/sgl"
    [[ -x $binary && -s $binary && -s $binary.verdict ]] || die "missing verdict: $name"
    cmp "$binary" "$binary.verdict"
    timeout 15s "$binary" </dev/null > "$out/$name.stdout"
done
for name in "$@"; do
    binary="$workspace/bazel-bin/pilot/$name/sgl"
    install -m755 "$binary" "$out/$name"
    cp "$binary.verdict" "$out/$name.verdict"
    (cd "$out" && sha256sum "$name" "$name.verdict") >> "$out/protocols.sha256"
done
