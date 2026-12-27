#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/build.sh"

check_rejection() {
    local label=$1 file=$package/src/$2.rt before=$3 after=$4 function_name=$5 goal=$6
    cp -- "$file" "$scratch/$label.orig"
    awk -v before="$before" -v after="$after" '
        $0 == before { $0 = after; changed++ }
        { print }
        END { if (changed != 1) exit 1 }
    ' "$scratch/$label.orig" > "$file" || die "$label needs exactly one matching source line"
    run_bazel "$label"
    (( bazel_exit == 1 )) || die "$label returned $bazel_exit, expected a failed proof"

    # A different error (including malformed source) is not evidence for this control.
    awk -v fn="$function_name" -v goal="$goal" '
        /error executing RattleTheorem command/ { theorem = 1 }
        /^error:/ {
            errors++
            expected = ($2 == "`" fn "`" && $3 == "has" && $4 == "goals")
        }
        expected && $1 == "goal" && $2 == goal "," { found = 1 }
        END { exit !(theorem && errors == 1 && found) }
    ' "$out/$label.log" || die "$label expected $function_name $goal, see $out/$label.log"
    cp -- "$scratch/$label.orig" "$file"
    printf 'Rejected %s at %s %s\n' "$label" "$function_name" "$goal"
}

prepare "$@"
check_positive baseline
cp -- "$binary.verdict" "$scratch/baseline.verdict"

check_rejection overbook admit \
    '    if extra > capacity - committed {' \
    '    if extra > capacity {' \
    admit-reserve returns-clause-sound
check_rejection round_down admit \
    '    Some(1 + (tokens - 1) / width)' \
    '    Some(tokens / width)' \
    admit-needed returns-clause-minimal
check_rejection stale lifecycle \
    '    if current == 0 || current != ticket {' \
    '    if current == 0 || current < ticket {' \
    lifecycle-resolve returns-clause-stale
check_rejection wrong_lane handoff \
    '    if ticket == 0 || ticket != received || lane != received_lane || lane == 0 || lane > 4 {' \
    '    if ticket == 0 || ticket != received || lane == 0 || lane > 4 {' \
    handoff-ack returns-clause-fence
check_rejection unmirrored handoff \
    '    if lane == 2 && boundary {' \
    '    if lane == 2 && !boundary {' \
    handoff-ack returns-clause-reverse
check_rejection publish_after_stop stream_gate \
    '    if cancelled || code == 0 {' \
    '    if code == 0 {' \
    stream_gate-transition returns-clause-stopped
check_rejection double_terminal stream_gate \
    '    (code, publish, terminal, cancel)' \
    '    (code, publish, terminal || cancelled, cancel)' \
    stream_gate-settle returns-clause-late
check_rejection missed_pin pages \
    '    refs[page] = count + 1;' \
    '    refs[page] = count + 0;' \
    pages-pin returns-clause-accepted
check_rejection premature_release pages \
    '    if issued != completed || page >= refs.len() || pinned == 0 || pinned > refs.len() {' \
    '    if page >= refs.len() || pinned == 0 || pinned > refs.len() {' \
    pages-release returns-clause-fence
check_rejection shared_release pages \
    '    if count == 1 { Some(pinned - 1) } else { Some(pinned) }' \
    '    if count >= 1 { Some(pinned - 1) } else { Some(pinned) }' \
    pages-release returns-clause-accepted
check_rejection false_contract pages \
    '        (p < length refs.now) × (get_elem? refs.now p ≡ Some 0) × (get_elem? children.now p ≡ Some 0)' \
    '        (p < length refs.now) × (get_elem? refs.now p ≡ Some 1) × (get_elem? children.now p ≡ Some 0)' \
    pages-victim returns-clause-safe

check_rejection mixed_copy_lane tier_gate \
    '    if ticket == 0 || ticket != received || lane != received_lane || lane < 5 || lane > 7 {' \
    '    if ticket == 0 || ticket != received || lane < 5 || lane > 7 {' \
    tier_gate-ack returns-clause-fence
check_rejection spec_busy spec_batch \
    '        !quiet || cleared != required || until != end || accepted >= left {' \
    '        cleared != required || until != end || accepted >= left {' \
    spec_batch-settle returns-clause-consume
check_positive restored
cmp -- "$scratch/baseline.verdict" "$binary"
publish_checked
