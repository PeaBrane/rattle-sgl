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
    case $name in pd|hicache|spec|route|ranks|delta|dsa|agent) ;; *) die "unknown protocol: $name";; esac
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
    if [[ $name == dsa ]]; then
        # Smoke the row protocol, including one sparse query and a partial page.
        (
            cd "$out"
            awk 'BEGIN {
                printf "4 9 13 0 2049 5 33"
                for (j = 32; j >= 0; --j) printf " %d", j
                for (k = 1; k <= 2048; ++k) {
                    printf " %d", k
                    loc = (32 - int(k / 64)) * 64 + k % 64
                    printf "%d%s", loc, (k == 2048 ? "\n" : " ") > "dsa.expected"
                }
                printf "\n"
            }' > dsa.stdin
            timeout 15s "$binary" < dsa.stdin > dsa.replay
            cmp dsa.expected dsa.replay
        )
    fi
done
for name in "$@"; do
    binary="$workspace/bazel-bin/pilot/$name/sgl"
    install -m755 "$binary" "$out/$name"
    cp "$binary.verdict" "$out/$name.verdict"
    (cd "$out" && sha256sum "$name" "$name.verdict") >> "$out/protocols.sha256"
done

# Verify that the proof, specifically, catches a broken delayed-delete fence.
if [[ ${RATTLE_ROUTE_CONTROL:-0} == 1 ]]; then
    package="$workspace/pilot/route"
    check_rejection stale_cleanup coherence \
        '    !active && epoch == retired_epoch && seq == retired_seq' \
        '    !active && epoch == retired_epoch' \
        coherence-reclaim returns-clause-exact '' '' //pilot/route:sgl
    (cd "$package" && sha256sum --check --quiet "$out/route.inputs.sha256")
fi
if [[ ${RATTLE_AGENT_CONTROL:-0} == 1 ]]; then
    package="$workspace/pilot/agent"
    check_rejection late_epoch turn \
        '    if epoch != t.epoch {' \
        '    if epoch > t.epoch {' \
        turn-step returns-then-phase-eq3-clause-fenced '' '' //pilot/agent:sgl
    check_rejection extra_round turn \
        '        if t.batch == 1 && t.rounds == 2 {' \
        '        if t.batch == 1 && t.rounds == 1 {' \
        turn-step returns-then-rounds-eq1-clause-follow '' '' //pilot/agent:sgl
    check_rejection late_reasoning turn \
        '    if op == REASONING && t.phase == ANSWER {' \
        '    if op == REASONING && answering {' \
        turn-step returns-then-answering-clause-reasoning '' '' //pilot/agent:sgl
    (cd "$package" && sha256sum --check --quiet "$out/agent.inputs.sha256")
fi
