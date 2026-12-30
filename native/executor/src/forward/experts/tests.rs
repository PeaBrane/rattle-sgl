use super::*;

#[test]
fn corrected_pair_beats_singleton_but_keeps_its_raw_weight() {
    let cfg = Layout {
        experts: 4,
        topk: 2,
        groups: 2,
        keep: 1,
        ..Layout::named("v3_moe_bf16").unwrap()
    };
    let logits = [5., -4., 0., 1.];
    let bias = [0., 0., 0.48, 0.];
    let routed = route(cfg, &logits, &bias).unwrap();
    assert_eq!(routed.ids, [2, 3]);
    assert!(routed.weights[0] < routed.weights[1]);
    assert!((routed.weights.iter().sum::<f32>() - 2.5).abs() < 1e-6);
    // Bias must be applied before pruning the weaker group.
    let close = [3., 2., 0., 2.5];
    assert_eq!(route(cfg, &close, &[0.; 4]).unwrap().ids, [0, 1]);
    assert_eq!(route(cfg, &close, &bias).unwrap().ids, [2, 3]);
}

#[test]
fn maximum_group_score_without_renormalization() {
    let cfg = Layout {
        experts: 4,
        topk: 2,
        groups: 2,
        keep: 1,
        ..Layout::named("policy_probe").unwrap()
    };
    let selected = route(cfg, &[1003., 999., 1002.5, 1002.25], &[]).unwrap();
    assert_eq!(selected.ids, [0, 1]);
    let expected = 1.5 / (1. + (-4f32).exp() + (-0.5f32).exp() + (-0.75f32).exp());
    assert!((selected.weights[0] - expected).abs() < 1e-6);
    assert!(route(cfg, &[f32::NAN; 4], &[]).is_err());
    assert!(route(cfg, &[0.; 4], &[0.; 4]).is_err());
}

fn assignment(ids: &[usize]) -> Route {
    Route {
        ids: ids.to_vec(),
        weights: vec![1.; ids.len()],
    }
}

#[test]
fn asymmetric_wire_order_round_trips_every_slot() {
    let cfg = Layout {
        width: 1,
        ..Layout::named("nemotron").unwrap()
    };
    let routes = [
        assignment(&[2, 64, 65, 66, 67, 68]),
        assignment(&[2, 80, 3, 81, 82, 83]),
    ];
    let p = Placement::new(cfg, &routes, &[0, 1]).unwrap();
    assert_eq!(p.matrix(), [1, 5, 2, 4]);
    assert_eq!(
        p.inbound(0).iter().map(|j| j.slot).collect::<Vec<_>>(),
        [0, 6, 8]
    );
    assert_eq!(
        p.inbound(1).iter().map(|j| j.expert).collect::<Vec<_>>(),
        [64, 65, 66, 67, 68, 80, 81, 82, 83]
    );
    let mut outputs = [
        vec![2],
        vec![64, 65, 66, 67, 68],
        vec![2, 3],
        vec![80, 81, 82, 83],
    ];
    assert_eq!(
        p.restore(cfg, &outputs).unwrap(),
        [2, 64, 65, 66, 67, 68, 2, 80, 3, 81, 82, 83]
    );
    outputs[2].pop();
    assert!(p.restore(cfg, &outputs).is_err());
}

#[test]
fn idle_peer_and_invalid_routes() {
    let cfg = Layout::named("nemotron").unwrap();
    let p = Placement::new(cfg, &[assignment(&[2, 3, 4, 5, 6, 7])], &[0]).unwrap();
    assert_eq!(p.matrix(), [6, 0, 0, 0]);
    assert!(p.inbound(1).is_empty());
    for ids in [&[0, 1, 2, 3, 4, 4][..], &[0, 1, 2, 3, 4, 128], &[0, 1]] {
        assert!(Placement::new(cfg, &[assignment(ids)], &[0]).is_err());
    }
    assert!(Placement::new(cfg, &[assignment(&[0, 1, 2, 3, 4, 5])], &[2]).is_err());
}

#[test]
fn each_slot_uses_its_own_weight_and_shared_is_added_once() {
    let cfg = Layout {
        width: 2,
        topk: 2,
        ..Layout::named("nemotron").unwrap()
    };
    let routes = [Route {
        ids: vec![3, 2],
        weights: vec![0.25, 0.75],
    }];
    let slots = [4., -4., 8., 16.].map(narrow);
    let shared = [-1., 1.].map(narrow);
    assert_eq!(
        combine(cfg, &routes, &slots, &shared).unwrap(),
        [6., 12.].map(narrow)
    );
    assert!(combine(cfg, &routes, &slots, &[]).is_err());
}
