//! CPU driver double. Enqueued writes take effect only at a wait or drain.
use super::*;
use std::cell::RefCell;
use std::ffi::c_void;
use std::ptr;
use std::sync::mpsc;
use std::time::Duration;

#[derive(Default)]
struct Fake {
    log: Vec<&'static str>,
    fail: Option<&'static str>,
    streams: usize,
    hosts: Vec<Vec<u8>>,
    pending: Vec<(*const u8, *mut u8, usize)>,
    event_positions: Vec<usize>,
    captured: bool,
    pause: Option<(mpsc::Sender<()>, mpsc::Receiver<()>)>,
}

thread_local! {
    static STATE: RefCell<Fake> = RefCell::default();
}

fn state<T>(f: impl FnOnce(&mut Fake) -> T) -> T {
    STATE.with_borrow_mut(f)
}

fn call(name: &'static str) -> i32 {
    state(|s| {
        s.log.push(name);
        if s.fail == Some(name) { 42 } else { 0 }
    })
}

extern "C" fn init(_: u32) -> i32 {
    0
}
extern "C" fn device(out: *mut i32, dev: i32) -> i32 {
    unsafe { *out = dev };
    0
}
extern "C" fn retain(out: *mut Handle, _: i32) -> i32 {
    unsafe { *out = 12 as Handle };
    0
}
extern "C" fn release(_: i32) -> i32 {
    call("release")
}
extern "C" fn push(_: Handle) -> i32 {
    call("push")
}
extern "C" fn pop(out: *mut Handle) -> i32 {
    retain(out, 0);
    call("pop")
}
extern "C" fn context(_: Handle, out: *mut Handle) -> i32 {
    retain(out, 0)
}
extern "C" fn capture(_: Handle, out: *mut i32) -> i32 {
    unsafe { *out = i32::from(state(|s| s.captured)) };
    0
}
extern "C" fn stream_create(out: *mut Handle, _: u32) -> i32 {
    let id = state(|s| {
        s.streams += 1;
        s.streams
    });
    unsafe { *out = (100 + id) as Handle };
    call(if id == 1 {
        "spill stream"
    } else {
        "restore stream"
    })
}
extern "C" fn stream_destroy(_: Handle) -> i32 {
    call("destroy stream")
}
extern "C" fn alloc(out: *mut Handle, bytes: usize, _: u32) -> i32 {
    state(|s| {
        let mut host = vec![0; bytes];
        unsafe { *out = host.as_mut_ptr().cast() };
        s.hosts.push(host);
    });
    call("alloc")
}
extern "C" fn free(host: Handle) -> i32 {
    state(|s| s.hosts.retain(|buf| buf.as_ptr().cast() != host));
    call("free")
}
extern "C" fn event_create(out: *mut Handle, _: u32) -> i32 {
    state(|s| {
        unsafe { *out = (20 + s.event_positions.len()) as Handle };
        s.event_positions.push(0);
    });
    call("event")
}
extern "C" fn event_destroy(_: Handle) -> i32 {
    call("destroy event")
}
extern "C" fn record(event: Handle, stream: Handle) -> i32 {
    state(|s| s.event_positions[event as usize - 20] = s.pending.len());
    match stream as usize {
        101 => call("spill event"),
        102 => call("restore event"),
        _ => call("forward event"),
    }
}
fn finish(name: &'static str, event: Option<Handle>) -> i32 {
    state(|s| {
        let count = event
            .and_then(|e| s.event_positions.get(e as usize - 20).copied())
            .unwrap_or(s.pending.len());
        for pos in &mut s.event_positions {
            *pos = pos.saturating_sub(count);
        }
        for (src, dst, n) in s.pending.drain(..count) {
            if src.is_null() {
                unsafe { ptr::write_bytes(dst, 0, n) };
            } else {
                unsafe { ptr::copy_nonoverlapping(src, dst, n) };
            }
        }
    });
    call(name)
}
extern "C" fn wait(event: Handle) -> i32 {
    if let Some((paused, resume)) = state(|s| s.pause.take()) {
        let _ = paused.send(());
        let _ = resume.recv_timeout(Duration::from_secs(5));
    }
    finish("wait", Some(event))
}
extern "C" fn drain(_: Handle) -> i32 {
    finish("drain", None)
}
extern "C" fn spill(host: Handle, src: u64, n: usize, _: Handle) -> i32 {
    state(|s| s.pending.push((src as *const u8, host.cast(), n)));
    call("spill")
}
extern "C" fn restore(dst: u64, host: *const c_void, n: usize, _: Handle) -> i32 {
    state(|s| s.pending.push((host.cast(), dst as *mut u8, n)));
    call("restore")
}
extern "C" fn clear(dst: u64, value: u8, n: usize, _: Handle) -> i32 {
    if value != 0 {
        return 1;
    }
    state(|s| s.pending.push((ptr::null(), dst as *mut u8, n)));
    call("clear")
}

fn cuda() -> Cuda {
    static DRIVER: Driver = Driver {
        init,
        device,
        retain,
        release,
        push,
        pop,
        stream_create,
        stream_destroy,
        stream_context: context,
        capture,
        drain,
        event_create,
        event_record: record,
        event_wait: wait,
        event_destroy,
        alloc,
        free,
        spill,
        restore,
        clear,
    };
    state(|s| *s = Fake::default());
    Cuda::open(&DRIVER, 0).unwrap()
}

fn plane(buf: &mut [u8], slot_bytes: usize) -> Plane {
    Plane {
        address: buf.as_mut_ptr() as u64,
        bytes: buf.len(),
        slot_bytes,
        device: 0,
    }
}

#[test]
fn deferred_events_wait_only_through_their_own_submission_and_drop_fences() {
    let cuda = cuda();
    let (mut first, mut second) = ([7u8], [9u8]);
    let submit = |buf: &mut [u8]| {
        state(|s| s.pending.push((ptr::null(), buf.as_mut_ptr(), 1)));
        unsafe { cuda.defer(99).unwrap() }
    };
    let a = submit(&mut first);
    let b = submit(&mut second);
    assert_eq!((first, second), ([7], [9]));
    state(|s| assert_eq!(s.log, ["push", "event", "forward event", "pop"].repeat(2)));
    a.wait();
    assert_eq!((first, second), ([0], [9]));
    drop(b);
    assert_eq!((first, second), ([0], [0]));
    state(|s| {
        assert_eq!(
            &s.log[8..],
            ["push", "wait", "destroy event", "pop"].repeat(2)
        );
        assert!(s.pending.is_empty());
    });
}

#[test]
fn reply_thread_binds_and_releases_the_retained_context() {
    let cuda = cuda();
    let event = unsafe { cuda.defer(99).unwrap() };
    drop(cuda);
    state(|s| assert!(!s.log.contains(&"release")));
    std::thread::spawn(move || {
        event.wait();
        state(|s| assert_eq!(s.log, ["push", "wait", "destroy event", "pop", "release"]));
    })
    .join()
    .unwrap();
}

#[test]
fn failed_deferred_record_drains_even_partial_external_work() {
    for failure in ["event", "forward event"] {
        let cuda = cuda();
        let mut result = [7u8];
        state(|s| {
            s.pending.push((ptr::null(), result.as_mut_ptr(), 1));
            s.fail = Some(failure);
        });
        assert!(unsafe { cuda.defer(99) }.is_err());
        assert_eq!(result, [0]);
        state(|s| {
            assert!(s.pending.is_empty());
            assert!(s.log.windows(2).any(|w| w == [failure, "drain"]));
            assert_eq!(s.log.contains(&"destroy event"), failure == "forward event");
        });
    }
}

#[test]
fn physical_scrub_preserves_accepted_slots_and_fences_empty_grants() {
    let cuda = cuda();
    let (mut k, mut v) = ([9; 8], [7; 16]);
    let planes = [plane(&mut k, 1), plane(&mut v, 2)];
    unsafe { cuda.clear(99, &planes, &[(6, 2), (1, 1)]).unwrap() };
    assert_eq!(k, [9, 0, 9, 9, 9, 9, 0, 0]);
    assert_eq!(v, [7, 7, 0, 0, 7, 7, 7, 7, 7, 7, 7, 7, 0, 0, 0, 0]);
    state(|s| s.log.clear());
    unsafe { cuda.clear(99, &planes, &[]).unwrap() };
    state(|s| {
        assert_eq!(
            s.log,
            [
                "push",
                "event",
                "forward event",
                "wait",
                "destroy event",
                "pop"
            ]
        )
    });
}

#[test]
fn copy_remaps_both_planes_and_fans_out_only_after_completion() {
    let cuda = cuda();
    let (mut k, mut v) = ([1, 2, 3, 4, 5, 6], [8, 9, 10, 11, 12, 13]);
    let tier = unsafe {
        cuda.tier(&[plane(&mut k, 1), plane(&mut v, 1)], 2, 4)
            .unwrap()
    };
    unsafe {
        assert!(tier.copy(true, &[(0, 3)]).is_err());
        tier.copy(false, &[(2, 3), (0, 1)]).unwrap();
        assert!(tier.copy(true, &[(0, 1), (0, 3)]).is_err());
        tier.copy(true, &[(0, 3), (1, 3), (2, 1)]).unwrap();
    }
    assert_eq!(k, [5, 6, 5, 6, 1, 2]);
    assert_eq!(v, [12, 13, 12, 13, 8, 9]);
    state(|s| {
        assert_eq!(
            s.hosts[0],
            [0, 0, 0, 0, 1, 2, 8, 9, 0, 0, 0, 0, 5, 6, 12, 13]
        );
        for name in ["spill event", "restore event"] {
            assert!(s.log.windows(2).any(|w| w == [name, "wait"]));
        }
    });
}

#[test]
fn staging_matches_host_page_and_transfers_only_granted_slots_in_order() {
    let cuda = cuda();
    let mut k = [1, 2, 3, 4, 5, 6, 7, 8];
    let mut v = std::array::from_fn::<_, 16, _>(|i| 11 + i as u8);
    let planes = [plane(&mut k, 1), plane(&mut v, 2)];
    let stage = unsafe { cuda.staging(&planes, 4).unwrap() };
    state(|s| assert!(s.log.is_empty()));
    let tier = unsafe { cuda.tier(&planes, 4, 1).unwrap() };
    assert_eq!(stage.peer_size(), tier.peer_size());
    let ranges = [(6, 2), (1, 3)];
    unsafe {
        tier.copy(false, &[(1, 0)]).unwrap();
        assert_eq!(
            stage.read_kv(&[(4, 4)]).unwrap(),
            tier.peer_export(0).unwrap()
        );
        let mut snapshot = stage.read_kv(&ranges).unwrap();
        assert_eq!(
            snapshot,
            [7, 8, 23, 24, 25, 26, 2, 3, 4, 13, 14, 15, 16, 17, 18]
        );
        snapshot.iter_mut().for_each(|b| *b += 100);
        stage.write_kv(&ranges, &snapshot).unwrap();
        snapshot.fill(0);
        state(|s| s.log.clear());
        assert_eq!(stage.read_kv(&[(1, 1)]).unwrap(), [102, 113, 114]);
    }
    assert_eq!(k, [1, 102, 103, 104, 5, 6, 107, 108]);
    assert_eq!(
        v,
        [
            11, 12, 113, 114, 115, 116, 117, 118, 19, 20, 21, 22, 123, 124, 125, 126
        ]
    );
    state(|s| {
        assert!(!s.log.contains(&"alloc"));
        assert!(s.pending.is_empty());
        assert_eq!(s.hosts.len(), 3);
    });
    drop(stage);
    drop(tier);
    state(|s| assert!(s.hosts.is_empty()));
}

#[test]
fn staging_rejects_bad_grants_and_payloads_before_allocating_or_enqueuing() {
    let cuda = cuda();
    let mut buf = [3; 16];
    let planes = [plane(&mut buf, 2)];
    unsafe {
        assert!(cuda.staging(&planes, 3).is_err());
        let stage = cuda.staging(&planes, 4).unwrap();
        for bad in [
            &[][..],
            &[(0, 0)],
            &[(1, 1), (8, 1)],
            &[(6, 1), (5, 2)],
            &[(0, 1), (7, usize::MAX)],
            &[(usize::MAX, 1)],
        ] {
            assert!(stage.read_kv(bad).is_err());
        }
        assert!(stage.write_kv(&[(2, 2), (1, 2)], &[5; 8]).is_err());
        for size in [0, 5, 7] {
            assert!(stage.write_kv(&[(7, 1), (2, 2)], &vec![4; size]).is_err());
        }
    }
    state(|s| assert!(s.log.is_empty()));
    assert_eq!(buf, [3; 16]);
}

#[test]
fn staging_drains_failed_submissions_before_reusing_or_freeing_scratch() {
    let cuda = cuda();
    let mut buf = [1, 2, 3, 4];
    let stage = unsafe { cuda.staging(&[plane(&mut buf, 1)], 2).unwrap() };
    state(|s| s.fail = Some("restore"));
    unsafe {
        assert!(stage.write_kv(&[(3, 1), (0, 1)], &[9, 8]).is_err());
        assert_eq!(buf, [1, 2, 3, 9]);
        state(|s| {
            assert!(s.pending.is_empty());
            assert!(s.log.windows(2).any(|w| w == ["restore", "drain"]));
            s.fail = Some("restore event");
        });
        assert!(stage.read_kv(&[(0, 2)]).is_err());
    }
    drop(stage);
    state(|s| {
        assert!(s.pending.is_empty());
        assert!(s.log.windows(2).any(|w| w == ["restore event", "drain"]));
        assert!(s.hosts.is_empty());
    });
}

#[test]
fn peer_snapshot_is_private_and_restores_all_planes_without_an_extra_fence() {
    let cuda = cuda();
    let (mut k, mut v) = ([1, 2, 3, 4], [5, 6, 7, 8, 9, 10, 11, 12]);
    let tier = unsafe {
        cuda.tier(&[plane(&mut k, 1), plane(&mut v, 2)], 2, 3)
            .unwrap()
    };
    unsafe { tier.copy(false, &[(1, 2)]).unwrap() };
    state(|s| s.log.clear());
    let expected = [3, 4, 9, 10, 11, 12];
    assert_eq!(tier.peer_size(), expected.len());
    let mut snapshot = tier.peer_export(2).unwrap();
    tier.peer_import(2, &[0; 6]).unwrap();
    assert_eq!(snapshot, expected);
    tier.peer_import(1, &snapshot).unwrap();
    snapshot.fill(0);
    assert!(tier.peer_export(usize::MAX).is_err());
    assert!(tier.peer_import(3, &expected).is_err());
    assert!(tier.peer_import(0, &[1; 5]).is_err());
    assert!(tier.peer_export(0).is_err());
    assert!(tier.peer_import(1, &[1; 7]).is_err());
    state(|s| assert!(s.log.is_empty()));
    unsafe { tier.copy(true, &[(0, 1), (1, 2)]).unwrap() };
    assert_eq!(k, [3, 4, 0, 0]);
    assert_eq!(v, [9, 10, 11, 12, 0, 0, 0, 0]);
}

#[test]
fn peer_access_observes_per_page_exclusion_through_dma_completion() {
    let cuda = cuda();
    let mut buf = [1, 2, 3, 4];
    let tier = unsafe { cuda.tier(&[plane(&mut buf, 1)], 2, 2).unwrap() };
    tier.peer_import(1, &[5, 6]).unwrap();
    for restore in [false, true] {
        std::thread::scope(|scope| {
            let tier = &tier;
            let (paused, pending) = mpsc::channel();
            let (release, resume) = mpsc::channel();
            let lane = scope.spawn(move || {
                state(|s| s.pause = Some((paused, resume)));
                unsafe { tier.copy(restore, &[(usize::from(restore), 1)]) }
            });
            pending.recv_timeout(Duration::from_secs(5)).unwrap();
            assert!(tier.peer_import(1, &[7, 8]).is_err());
            if restore {
                assert_eq!(tier.peer_export(1).unwrap(), [1, 2]);
            } else {
                assert!(tier.peer_export(1).is_err());
            }
            tier.peer_import(0, &[9, 10]).unwrap();
            assert_eq!(tier.peer_export(0).unwrap(), [9, 10]);
            release.send(()).unwrap();
            lane.join().unwrap().unwrap();
        });
        assert_eq!(tier.peer_export(1).unwrap(), [1, 2]);
    }
    assert_eq!(buf, [1, 2, 1, 2]);
}

#[test]
fn invalid_geometry_or_late_bad_entry_prevents_any_submission() {
    let cuda = cuda();
    let mut buf = [3; 8];
    let p = plane(&mut buf, 1);
    unsafe {
        for bad in [
            Plane {
                address: u64::MAX,
                ..p
            },
            Plane { device: 1, ..p },
            Plane { bytes: 0, ..p },
            Plane { slot_bytes: 3, ..p },
        ] {
            assert!(cuda.clear(99, &[bad], &[(0, 1)]).is_err());
        }
        assert!(cuda.clear(99, &[p, p], &[(0, 1)]).is_err());
        assert!(cuda.clear(99, &[p], &[(0, 1), (7, usize::MAX)]).is_err());
        assert!(cuda.tier(&[p], 3, 1).is_err());
        assert!(cuda.tier(&[p], 4, usize::MAX).is_err());
        state(|s| assert!(s.log.is_empty()));
        let tier = cuda.tier(&[p], 4, 3).unwrap();
        state(|s| s.log.clear());
        for pages in [[(0, 0), (2, 1)], [(0, 1), (1, 1)], [(0, 0), (1, 3)]] {
            assert!(tier.copy(false, &pages).is_err());
        }
        state(|s| assert!(s.log.is_empty()));
    }
}

#[test]
fn partial_spill_revokes_prior_contents_and_drains_before_drop() {
    let cuda = cuda();
    let mut buf = [1, 2, 3, 4];
    let tier = unsafe { cuda.tier(&[plane(&mut buf, 1)], 2, 2).unwrap() };
    unsafe { tier.copy(false, &[(0, 0)]).unwrap() };
    state(|s| {
        s.log.clear();
        s.fail = Some("spill");
    });
    unsafe {
        assert!(tier.copy(false, &[(1, 0), (0, 1)]).is_err());
        assert!(tier.copy(true, &[(0, 0)]).is_err());
        assert!(tier.peer_export(0).is_err());
        assert!(tier.peer_export(1).is_err());
    }
    drop(cuda);
    drop(tier);
    state(|s| {
        assert_eq!(
            s.log,
            [
                "push",
                "event",
                "spill",
                "drain",
                "destroy event",
                "pop",
                "push",
                "destroy stream",
                "destroy stream",
                "free",
                "pop",
                "release"
            ]
        )
    });
}

#[test]
fn failed_stream_creation_unwinds_only_initialized_resources() {
    let cuda = cuda();
    state(|s| s.fail = Some("restore stream"));
    assert!(unsafe { cuda.tier(&[plane(&mut [1; 8], 1)], 4, 1) }.is_err());
    state(|s| {
        assert_eq!(
            s.log,
            [
                "push",
                "alloc",
                "spill stream",
                "restore stream",
                "push",
                "destroy stream",
                "free",
                "pop",
                "pop"
            ]
        )
    });
}

#[test]
fn worker_thread_fences_external_work_and_rejects_capture() {
    let cuda = cuda();
    std::thread::spawn(move || unsafe {
        assert!(cuda.fence(0).is_err());
        state(|s| s.captured = true);
        assert!(cuda.fence(99).is_err());
        state(|s| {
            s.captured = false;
            s.fail = Some("forward event");
        });
        assert!(cuda.fence(99).is_err());
        state(|s| {
            assert_eq!(
                s.log,
                [
                    "push",
                    "pop",
                    "push",
                    "event",
                    "forward event",
                    "drain",
                    "destroy event",
                    "pop"
                ]
            )
        });
        let mut result = [7u8];
        state(|s| {
            s.fail = None;
            s.pending.push((ptr::null(), result.as_mut_ptr(), 1));
        });
        cuda.fence(99).unwrap();
        assert_eq!(result, [0]);
    })
    .join()
    .unwrap();
}

#[test]
fn controller_keeps_tier_live_across_lane_threads() {
    let cuda = cuda();
    let mut buf = [1, 2, 3, 4];
    let tier = unsafe { cuda.tier(&[plane(&mut buf, 1)], 2, 2).unwrap() };
    std::thread::scope(|scope| {
        scope
            .spawn(|| unsafe { tier.copy(false, &[(0, 1)]) })
            .join()
            .unwrap()
            .unwrap();
        scope
            .spawn(|| unsafe { tier.copy(true, &[(1, 1)]) })
            .join()
            .unwrap()
            .unwrap();
    });
    assert_eq!(buf, [1, 2, 1, 2]);
}
