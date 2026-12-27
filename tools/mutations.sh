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
    awk -v fn="$function_name" -v goal="$goal" -v caller="${7-}" -v extra="${8-}" '
        /error executing RattleTheorem command/ { theorem = 1 }
        /^error:/ {
            errors++
            expected = ($2 == "`" fn "`" && $3 == "has" && $4 == "goals")
            propagated = (caller != "" && $2 == "`" caller "`" && $3 == "has" && $4 == "goals")
        }
        expected && $1 == "goal" && $2 == goal "," { found = 1 }
        propagated && $1 == "goal" && $2 == extra "," { also = 1 }
        END { exit !(theorem && found && (caller == "" ? errors == 1 : errors == 2 && also)) }
    ' "$out/$label.log" || die "$label expected $function_name $goal, see $out/$label.log"
    cp -- "$scratch/$label.orig" "$file"
    printf 'Rejected %s at %s %s\n' "$label" "$function_name" "$goal"
}

prepare "$@"
check_positive baseline
cp -- "$binary.verdict" "$scratch/baseline.verdict"

check_rejection stale_retract ledger \
    '    if issued == 0 || issued != completed || !quiet || !private || cleared >= until {' \
    '    if issued == 0 || !quiet || !private || cleared >= until {' \
    ledger-retract returns-clause-exact
check_rejection shared_retract ledger \
    '        if refs[table[i]] != 1 {' \
    '        if refs[table[i]] == 0 {' \
    ledger-last_readers loop-i-preserved
check_rejection lost_retract_debt ledger \
    '    *pinned -= table.len() - keep;' \
    '    *pinned -= 0;' \
    ledger-retract returns-clause-charge
check_rejection dormant_credit ledger \
    '        if refs[table[i]] != 0 {' \
    '        if refs[table[i]] == 0 {' \
    ledger-count_shared loop-i-preserved
check_rejection lost_prefix_pin ledger \
    '        refs[page] = count + 1;' \
    '        refs[page] = count;' \
    ledger-acquire loop-i-preserved
check_rejection lost_reservation ledger \
    '            *committed = next;' \
    '            *committed = *pinned;' \
    ledger-reserve returns-clause-charge
check_rejection lost_new_pin ledger \
    '                *pinned = next;' \
    '                *pinned = next - 1;' \
    ledger-grow returns-clause-charge
check_rejection stranded_suffix ledger \
    '            *committed = left + (debt - suffix);' \
    '            *committed = left + debt;' \
    ledger-retire returns-clause-charge
check_rejection forgotten_stop ledger \
    '            *closed = true;' \
    '            *closed = false;' \
    ledger-close returns-then-outstanding-clause-once
check_rejection replayable_release ledger \
    '    *ticket = 0;' \
    '    *ticket = completed;' \
    ledger-close returns-clause-consumed
check_rejection reused_ticket row \
    '    *ticket = *serial;' \
    '    *ticket = *serial - 1;' \
    row-issue returns-clause-fresh
check_rejection stranded_slow_row row \
    '    (code, publish, terminal || closed, remaining)' \
    '    (code, publish, code > 1, remaining)' \
    row-classify returns-clause-more
check_rejection late_prefix row \
    '    if decide {' \
    '    if !decide {' \
    row-complete returns-clause-late
check_rejection repeated_terminal row \
    '    (code, publish, decide, true)' \
    '    (code, publish, true, true)' \
    row-complete returns-clause-late
check_rejection vacuous_admission row \
    '    retired' \
    '    false' \
    row-admission_trace returns-clause-finishes
check_rejection wrong_rank rank_gate \
    '    if expected == 0 || expected != received || lane != rank || rank > 1 {' \
    '    if expected == 0 || expected != received || rank > 1 {' \
    rank_gate-receipt returns-clause-identity
check_rejection narrow_scrub spec_gate \
    '    if cancelled && base < keep { 3 } else { 2 }' \
    '    if cancelled && base < keep { 2 } else { 2 }' \
    spec_gate-phase returns-clause-settle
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
check_rejection wrong_table_pin pages \
    '        (specs.occupied refs.new + pinned ≡ specs.occupied refs.old + k) ×' \
    '        (specs.occupied refs.new + pinned ≡ specs.occupied refs.old + k + 1) ×' \
    pages-release_table returns-clause-effect ledger-retire returns-clause-charge
check_rejection skip_fifo admit \
    '    Some(0)' \
    '    Some(1)' \
    admit-head returns-clause-fifo
check_rejection charge_stale stream_gate \
    '            (cond (not stopping && ltb result.0 5) 1 0)' \
    '            (cond (not stopping && ltb result.0 6) 1 0)' \
    stream_gate-stream_step returns-clause-history
check_rejection queue_overflow stream_gate \
    '        left, ready, issued, tokens.len(), eos, queued < limit,' \
    '        left, ready, issued, tokens.len(), eos, queued <= limit,' \
    stream_gate-stream_step returns-clause-frames
check_rejection clobber_prediction handoff \
    '    if next != 0 && lane <= 2 {' \
    '    if next != 0 {' \
    handoff-receive returns-clause-preserved
check_rejection stopped_publish tier_gate \
    '    let keep = publish && (restore || !cached);' \
    '    let keep = restore || !cached;' \
    tier_gate-settle returns-clause-cancelled
check_rejection rank_eos rank_gate \
    '                if cursor.4 != 1 || a.0 >= VOCAB || a.0 != b.0 || a.1 != b.1 {' \
    '                if cursor.4 != 1 || a.0 >= VOCAB || a.0 != b.0 {' \
    rank_gate-resolve returns-clause-prediction
check_rejection wrong_eos spec_gate \
    '        eos(target[accepted])' \
    '        false' \
    spec_gate-resolve returns-clause-stop
check_positive restored
cmp -- "$scratch/baseline.verdict" "$binary"
publish_checked
