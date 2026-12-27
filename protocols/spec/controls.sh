#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
source "$here/../../tools/build.sh"
prepare "$@"

lane=$workspace/pilot/spec
cmp "$package/BUILD.bazel" "$here/BUILD.bazel"
mkdir "$lane"
cp -R "$here"/{BUILD.bazel,src,proofs} "$lane"
binary=$workspace/bazel-bin/pilot/spec/sgl
(
    cd "$lane"
    sha256sum BUILD.bazel src/*.rt proofs/*.antt
) > "$out/spec.inputs.sha256"

positive() {
    (cd "$lane" && sha256sum --check --quiet "$out/spec.inputs.sha256")
    run_bazel "$1" //pilot/spec:sgl
    (( bazel_exit == 0 )) || die "build failed, see $out/$1.log"
    [[ -x $binary && -s $binary ]] || die "missing binary"
    cmp "$binary" "$binary.verdict"
    sha256sum < "$binary" > "$out/$1.sha256"
}

reject() {
    local label=$1 before=$2 after=$3 fn=$4 goal=$5
    awk -v old="$before" -v new="$after" '
        $0 == old { $0 = new; changes++ }
        { print }
        END { if (changes != 1) exit 1 }
    ' "$here/src/transaction.rt" > "$lane/src/transaction.rt" || die "$label needs exactly one edit"
    run_bazel "$label" //pilot/spec:sgl
    (( bazel_exit == 1 )) || die "$label returned $bazel_exit, expected theorem rejection"
    awk -v fn="transaction-$fn" -v goal="$goal" '
        /error executing RattleTheorem command/ { theorem = 1 }
        /^error:/ { errors++; expected = ($2 == "`" fn "`" && $3 == "has" && $4 == "goals") }
        expected && $1 == "goal" && $2 == goal "," { found = 1 }
        END { exit !(theorem && errors == 1 && found) }
    ' "$out/$label.log" || die "$label expected $fn $goal, see $out/$label.log"
    cp "$lane/src/transaction.rt" "$out/$label.rt"
    printf 'Rejected %s at transaction-%s %s\n' "$label" "$fn" "$goal"
}

positive initial
reject replay \
    '    if *live || ticket <= *last || !fits(base, pending, left, n) {' \
    '    if *live || ticket < *last || !fits(base, pending, left, n) {' \
    begin returns-clause-fresh
reject rollback \
    '    (3, base + pending + accepted, accepted, output)' \
    '    (3, base + pending + draft.len(), accepted, output)' \
    finish returns-clause-rollback
reject correction \
    '            output.push(prediction);' \
    '            output.push(draft[i]);' \
    verify returns-then-draft-prediction-clause-output
reject cancel \
    '    if cancelled {' \
    '    if cancelled && ticket != last {' \
    finish returns-clause-cancelled
cp "$here/src/transaction.rt" "$lane/src/transaction.rt"
positive restored
cmp "$out/initial.sha256" "$out/restored.sha256"
