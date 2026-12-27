use std::cell::{Cell, RefCell};
use std::panic::{AssertUnwindSafe, catch_unwind};

use super::*;

fn pools() -> [Vec<Plane>; 2] {
    [0, 1].map(|device| {
        let address = 1000 + device as u64 * 1000;
        vec![
            Plane {
                address,
                bytes: 32,
                slot_bytes: 4,
                device,
            },
            Plane {
                address: address + 32,
                bytes: 64,
                slot_bytes: 8,
                device,
            },
        ]
    })
}

#[test]
fn fragmented_pages_both_directions_copy_exactly_the_selected_slots() {
    let layout = Layout::new(pools()).unwrap();
    for from in [0, 1] {
        let mut bytes = vec![0u8; 2100];
        let mut expected = bytes.clone();
        let source = 1000 + 1000 * from;
        let target = 3000 - source;
        for offset in 0..96 {
            bytes[source + offset] = 1 + offset as u8;
            expected[source + offset] = 1 + offset as u8;
            let slot = if offset < 32 {
                offset / 4
            } else {
                (offset - 32) / 8
            };
            if matches!(slot, 0 | 1 | 2 | 6 | 7) {
                expected[target + offset] = 1 + offset as u8;
            }
        }
        let plan = layout.plan(from, &[6..8, 1..3, 0..1]).unwrap();
        let mut count = 0;
        for [src, dst] in plan {
            assert_eq!((src.device as usize, dst.device as usize), (from, 1 - from));
            assert_eq!(src.bytes, dst.bytes);
            bytes.copy_within(src.address..src.address + src.bytes, dst.address);
            count += 1;
        }
        assert_eq!(bytes, expected);
        assert_eq!(count, 4); // Two nonadjacent runs, two planes.
    }
}

#[test]
fn reject_bad_registrations_before_foreign_calls() {
    assert!(Layout::new([vec![], vec![]]).is_err());
    let mut uneven = pools();
    uneven[1].pop();
    assert!(Layout::new(uneven).is_err());
    let original = pools()[1][1];
    for bad in [
        Plane {
            address: 0,
            ..original
        },
        Plane {
            address: u64::MAX - 63,
            ..original
        },
        Plane {
            address: 2031,
            ..original
        },
        Plane {
            address: 1008,
            ..original
        },
        Plane {
            device: 0,
            ..original
        },
        Plane {
            slot_bytes: 0,
            ..original
        },
        Plane {
            slot_bytes: 3,
            ..original
        },
        Plane {
            bytes: 0,
            ..original
        },
        Plane {
            bytes: 32,
            slot_bytes: 4,
            ..original
        },
    ] {
        let mut input = pools();
        input[1][1] = bad;
        assert!(Layout::new(input).is_err(), "{bad:?}");
    }
    let mut wrong_stride = pools();
    for pool in &mut wrong_stride {
        pool[1].slot_bytes = 4;
    }
    assert!(Layout::new(wrong_stride).is_err());
}

#[derive(Clone, Copy)]
enum Scenario {
    Immediate,
    Delayed,
    PrepareError,
    PostError,
    PollError,
    Unwind,
}

type Events = RefCell<Vec<&'static str>>;

struct Script<'a> {
    events: &'a Events,
    scenario: Scenario,
    polls: Cell<usize>,
}

struct Request<'a>(&'a Events);

impl Drop for Request<'_> {
    fn drop(&mut self) {
        self.0.borrow_mut().push("release request");
    }
}

impl Drop for Script<'_> {
    fn drop(&mut self) {
        self.events.borrow_mut().push("unregister pools");
    }
}

impl<'a> Backend for Script<'a> {
    type Request = Request<'a>;

    fn prepare(&self, pairs: impl Iterator<Item = [Span; 2]>) -> Result<Request<'a>, Error> {
        self.events.borrow_mut().push("prepare");
        assert_eq!(pairs.count(), 2);
        if matches!(self.scenario, Scenario::PrepareError) {
            return Err(Error::Native("prepare", "injected".into()));
        }
        Ok(Request(self.events))
    }

    fn post(&self, _: &Request<'a>) -> Result<Poll<()>, Error> {
        self.events.borrow_mut().push("post");
        match self.scenario {
            Scenario::Immediate => Ok(Poll::Ready(())),
            Scenario::PostError => Err(Error::Native("post", "injected".into())),
            _ => Ok(Poll::Pending),
        }
    }

    fn poll(&self, _: &Request<'a>) -> Result<Poll<()>, Error> {
        self.events.borrow_mut().push("poll");
        self.polls.set(self.polls.get() + 1);
        match self.scenario {
            Scenario::Unwind => panic!("injected unwind"),
            Scenario::PollError => Err(Error::Native("poll", "injected".into())),
            Scenario::Delayed if self.polls.get() < 2 => Ok(Poll::Pending),
            Scenario::Delayed => Ok(Poll::Ready(())),
            _ => panic!("unexpected poll"),
        }
    }
}

fn engine(events: &Events, scenario: Scenario) -> Engine<Script<'_>> {
    Engine::new(
        Layout::new(pools()).unwrap(),
        Script {
            events,
            scenario,
            polls: Cell::new(0),
        },
    )
}

const SLOTS: &[Range<usize>] = &[0..2, 2..5];

#[test]
fn malformed_ranges_never_reach_prepare() {
    let events = Events::default();
    let mut lane = engine(&events, Scenario::Immediate);
    for ranges in [
        vec![],
        vec![0..2, 5..5],
        vec![0..1, 4..usize::MAX],
        vec![5..8, 1..6],
        vec![3..5, 3..4],
        vec![0..1, 7..9],
    ] {
        assert!(matches!(lane.copy(0, &ranges), Err(Error::Invalid(_))));
    }
    assert!(lane.copy(2, SLOTS).is_err());
    assert!(events.borrow().is_empty());
}

#[test]
fn only_confirmed_completion_releases_a_posted_request() {
    for scenario in [Scenario::Immediate, Scenario::Delayed] {
        let events = Events::default();
        let mut lane = engine(&events, scenario);
        lane.copy(0, SLOTS).unwrap();
        let mut expected = vec!["prepare", "post"];
        if matches!(scenario, Scenario::Delayed) {
            expected.extend(["poll", "poll"]);
        }
        expected.push("release request");
        assert_eq!(*events.borrow(), expected);
        lane.copy(1, SLOTS).unwrap();
        drop(lane);
        let log = events.borrow();
        assert_eq!(log.iter().filter(|&&s| s == "release request").count(), 2);
        assert_eq!(log.last(), Some(&"unregister pools"));
    }
}

#[test]
fn failed_prepare_does_not_quarantine_unsubmitted_work() {
    let events = Events::default();
    let mut lane = engine(&events, Scenario::PrepareError);
    assert!(lane.copy(0, SLOTS).is_err());
    drop(lane);
    assert_eq!(*events.borrow(), ["prepare", "unregister pools"]);
}

#[test]
fn ambiguous_submissions_retain_request_and_registrations_even_on_drop() {
    for scenario in [
        Scenario::PostError,
        Scenario::PollError,
        Scenario::Unwind,
        Scenario::Delayed,
    ] {
        let events = Events::default();
        let mut lane = engine(&events, scenario);
        lane.timeout = if matches!(scenario, Scenario::Delayed) {
            Duration::ZERO
        } else {
            Duration::from_secs(30)
        };
        let result = catch_unwind(AssertUnwindSafe(|| lane.copy(0, SLOTS)));
        match scenario {
            Scenario::Unwind => assert!(result.is_err()),
            Scenario::Delayed => assert_eq!(result.unwrap(), Err(Error::TimedOut)),
            _ => assert!(matches!(result.unwrap(), Err(Error::Native(_, _)))),
        }
        assert_eq!(lane.copy(1, SLOTS), Err(Error::Quarantined));
        drop(lane);
        let mut expected = vec!["prepare", "post"];
        if matches!(scenario, Scenario::PollError | Scenario::Unwind) {
            expected.push("poll");
        }
        assert_eq!(*events.borrow(), expected);
    }
}
