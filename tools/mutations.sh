#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/build.sh"

prepare "$@"
check_positive baseline
cp -- "$binary.verdict" "$scratch/baseline.verdict"

# A false eviction postcondition also invalidates the allocator's caller proof.
check_rejection false_contract pages \
    '        (p < length refs.now) × (get_elem? refs.now p ≡ Some 0) × (get_elem? children.now p ≡ Some 0)' \
    '        (p < length refs.now) × (get_elem? refs.now p ≡ Some 1) × (get_elem? children.now p ≡ Some 0)' \
    pages-victim returns-clause-safe victim-claim returns-then-not-grow-clause-complete
check_rejection replay_busy graph_gate \
    '    if drained1 {' \
    '    if !drained1 {' \
    graph_gate-grant returns-clause-second
check_rejection select_prefill_head graph_gate \
    '    let first = plan.inputs + base.len() - 1;' \
    '    let first = plan.inputs;' \
    graph_gate-append returns-clause-selection
check_rejection replay_mixed_prefill graph_gate \
    '    if plan.inputs != plan.predictions {' \
    '    if plan.inputs < plan.predictions {' \
    graph_gate-finish returns-clause-eligible
check_rejection swap_spec_launch spec_gate \
    '    if owner == 0 || owner != id || current == 0 || current != launch {' \
    '    if owner == 0 || owner != id || current == 0 {' \
    spec_gate-bind returns-clause-identity
check_rejection write_prefix packing \
    '    if pos < ready' \
    '    if false' \
    packing-slot returns-clause-span
check_rejection write_shared access \
    '    if write && (pins != 1 || published) {' \
    '    if write && published {' \
    access-forward returns-clause-exact
check_rejection spill_identity tier_gate \
    '    if (lane != 6 && lane != 12) || lane != received_lane || id != received {' \
    '    if (lane != 6 && lane != 12) || lane != received_lane {' \
    tier_gate-writeback returns-clause-fenced
check_rejection onboard_logits tier_gate \
    '    if lane != 13 || received_lane != 13 || issued >= stored {' \
    '    if lane != 13 || received_lane != 13 {' \
    tier_gate-onboard returns-clause-accepted
check_rejection append_after_prefill schedule \
    '    let veto = pressure || (issued != 0 && previous != 13);' \
    '    let veto = pressure;' \
    schedule-plan returns-clause-append
check_rejection skip_decode_copy schedule \
    '    *pending = 3;' \
    '    *pending = 0;' \
    schedule-handover returns-clause-queued
check_rejection restore_placeholder schedule \
    '        || (lane == 7 && issued >= stored)' \
    '' \
    schedule-handover returns-clause-no_placeholder
check_rejection stopped_import peer_gate \
    '    let keep = success && !stopped && !cached;' \
    '    let keep = success && !cached;' \
    peer_gate-settle returns-clause-publication
check_rejection repeated_offer peer_gate \
    '    *from = page + 1;' \
    '    *from = page;' \
    peer_gate-consume returns-clause-progress
check_rejection local_under_pressure residency \
    '    if !pressure' \
    '    if true' \
    residency-choose returns-then-delta-le16-clause-pressure_veto
check_rejection bypass_credit backfill \
    '    *credit = false;' \
    '    *credit = true;' \
    backfill-pick returns-clause-spent
check_rejection lost_debit backfill \
    '        *remaining = *remaining - prompt.len() - (limit - 1);' \
    '        *remaining = *remaining - prompt.len();' \
    backfill-metered returns-clause-debit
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
check_rejection ignore_shared_quote admit \
    '    ensures decision { result ≡ specs.quote capacity committed demand shared }' \
    '    ensures decision { result ≡ specs.quote capacity committed demand 0 }' \
    admit-reserve returns-clause-decision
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
    '    if count == 1 {' \
    '    if count >= 1 {' \
    pages-release returns-clause-accepted

check_rejection mixed_copy_lane tier_gate \
    '    if ticket == 0 || ticket != received || lane != received_lane || lane < 5 || lane > 7 {' \
    '    if ticket == 0 || ticket != received || lane < 5 || lane > 7 {' \
    tier_gate-ack returns-clause-fence
check_rejection spec_busy spec_batch \
    '        || !quiet' \
    '' \
    spec_batch-settle returns-clause-consume
check_rejection wrong_table_pin pages \
    '        (specs.occupied refs.new + pinned ≡ specs.occupied refs.old + k) ×' \
    '        (specs.occupied refs.new + pinned ≡ specs.occupied refs.old + k + 1) ×' \
    pages-release_table returns-clause-effect ledger-retire returns-clause-charge
check_rejection unpin_shared_row ledger \
    '        (pinned.new + specs.last_readers refs.old table.now ≡ pinned.old) ×' \
    '        (pinned.new + length table.now ≡ pinned.old) ×' \
    ledger-close returns-clause-unpinned
check_rejection skip_fifo admit \
    '    Some(0)' \
    '    Some(1)' \
    admit-head returns-clause-fifo
check_rejection charge_stale stream_gate \
    '            (cond (not stopping && ltb result.0 5) 1 0)' \
    '            (cond (not stopping && ltb result.0 6) 1 0)' \
    stream_gate-stream_step returns-clause-history
check_rejection queue_overflow stream_gate \
    '        queued < limit,' \
    '        queued <= limit,' \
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
