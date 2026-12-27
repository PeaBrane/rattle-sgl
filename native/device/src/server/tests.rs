use super::*;
use crate::{Mock, Row, STANDARD, VOCAB, wire::Lane};
use std::sync::mpsc::{self, Receiver};

const WAIT: Duration = Duration::from_secs(3);
const SMALL: Layout = Layout {
    pages: 4,
    width: 2,
    limit: 2,
};

fn config(magic: u32, layout: Layout) -> Vec<u8> {
    words(&[
        magic,
        layout.pages as u32,
        layout.width as u32,
        layout.limit as u32,
    ])
}

fn words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn ids(values: &[u64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn row(rid: u64, ticket: u64, start: u32, pages: &[u32], tokens: &[u32]) -> Vec<u8> {
    [
        ids(&[rid, ticket]),
        words(&[start, pages.len() as u32, tokens.len() as u32]),
        words(pages),
        words(tokens),
    ]
    .concat()
}

fn batch(rows: &[Vec<u8>]) -> Vec<u8> {
    [words(&[rows.len() as u32]), rows.concat()].concat()
}

fn ack(rid: u64, ticket: u64, token: u32) -> Vec<u8> {
    [ids(&[rid, ticket]), words(&[token, 0])].concat()
}

fn grant(rid: u64, ticket: u64, serial: u64, clear: u32, end: u32) -> Vec<u8> {
    [
        words(&[0]),
        ids(&[rid, ticket, serial]),
        words(&[clear, end]),
    ]
    .concat()
}

fn read(link: &mut TcpStream, n: usize) -> Vec<u8> {
    let mut buf = vec![0; n];
    link.read_exact(&mut buf).unwrap();
    buf
}

fn transact(link: &mut TcpStream, frame: &[u8], expected: &[u8]) {
    link.write_all(frame).unwrap();
    assert_eq!(read(link, expected.len()), expected);
}

fn closed(link: &mut TcpStream) {
    match link.read(&mut [0; 1]) {
        Ok(0) => {}
        Err(e) if e.kind() == io::ErrorKind::ConnectionReset => {}
        result => panic!("expected closed link, got {result:?}"),
    }
}

struct Server {
    ports: Vec<u16>,
    done: Receiver<DeviceResult<()>>,
}

impl Server {
    fn new(
        mode: Mode,
        factory: impl FnOnce(Layout) -> Result<Box<dyn Backend>, String> + Send + 'static,
    ) -> Self {
        let listeners = bind(mode, 0).unwrap();
        let ports = listeners
            .iter()
            .map(|l| l.local_addr().unwrap().port())
            .collect();
        let (tx, done) = mpsc::channel();
        thread::spawn(move || {
            let result = guarded(|| start(mode, listeners, factory));
            tx.send(result).unwrap();
        });
        Self { ports, done }
    }

    fn mock(mode: Mode) -> Self {
        Self::new(mode, |layout| Ok(Box::new(Mock::new(layout))))
    }

    fn connect(&self, i: usize) -> TcpStream {
        let link = TcpStream::connect((Ipv4Addr::LOCALHOST, self.ports[i])).unwrap();
        link.set_read_timeout(Some(WAIT)).unwrap();
        link.set_write_timeout(Some(WAIT)).unwrap();
        link
    }

    fn multi(&self, mode: Mode) -> (Vec<TcpStream>, Vec<u8>) {
        let (count, magic, layout) = match mode {
            Mode::Pd => (4, 0x50443101, SMALL),
            Mode::Tier => (3, 0x48433101, STANDARD),
            _ => panic!("not a multi-lane mode"),
        };
        let mut incarnation = Vec::new();
        let mut links = Vec::new();
        for i in 0..count {
            let mut link = self.connect(i);
            let mut frame = config(magic + i as u32, layout);
            if mode == Mode::Tier {
                frame.extend(words(&[512]));
            }
            transact(&mut link, &frame, b"RDY3");
            let stamp = read(&mut link, 16);
            assert_ne!(stamp, [0; 16]);
            if i == 0 {
                incarnation = stamp;
            } else {
                assert_eq!(stamp, incarnation);
            }
            links.push(link);
        }
        (links, incarnation)
    }

    fn finish(self) -> DeviceResult<()> {
        self.done
            .recv_timeout(WAIT)
            .expect("worker did not terminate")
    }
}

#[derive(Debug, Eq, PartialEq)]
enum Op {
    Forward(usize, Vec<usize>),
    Copy(usize, Vec<(usize, usize)>),
    Tier(bool, Vec<(usize, usize)>),
    Clear(Vec<(usize, usize)>),
}

struct Probe<F>(F);

impl<F: Fn(Op) -> Result<Vec<u32>, String> + Send + Sync> Backend for Probe<F> {
    fn forward(&self, device: usize, rows: &[Row], widths: &[usize]) -> Result<Vec<u32>, String> {
        assert_eq!(rows.len(), widths.len());
        (self.0)(Op::Forward(device, widths.to_vec()))
    }

    fn copy(&self, source: usize, ranges: &[(usize, usize)]) -> Result<(), String> {
        (self.0)(Op::Copy(source, ranges.to_vec())).map(drop)
    }

    fn tier(&self, restore: bool, pages: &[(usize, usize)]) -> Result<(), String> {
        (self.0)(Op::Tier(restore, pages.to_vec())).map(drop)
    }

    fn clear(&self, ranges: &[(usize, usize)]) -> Result<(), String> {
        (self.0)(Op::Clear(ranges.to_vec())).map(drop)
    }

    fn eos(&self, token: u32) -> bool {
        token == 151645
    }
}

#[test]
fn compute_fragmented_frames_reserved_pages_and_shared_prefix() {
    let server = Server::mock(Mode::Compute);
    let mut link = server.connect(0);
    let config = config(0x53474c32, SMALL);
    link.write_all(&config[..3]).unwrap();
    let prefix = batch(&[row(1, 101, 0, &[0, 3], &[11, 22])]);
    transact(
        &mut link,
        &[config[3..].to_vec(), prefix].concat(),
        &[b"RDY2".to_vec(), ack(1, 101, 118)].concat(),
    );

    // The second row can write the first row's unused reservation. Both
    // rows read page zero and must echo full-width identities.
    let (rid, ticket) = (1u64 << 32, 1u64 << 40);
    let frame = batch(&[
        row(rid + 2, ticket + 1, 2, &[0, 1, 2], &[33]),
        row(rid + 3, ticket + 2, 2, &[0, 2], &[44]),
    ]);
    transact(
        &mut link,
        &frame,
        &[ack(rid + 2, ticket + 1, 99), ack(rid + 3, ticket + 2, 110)].concat(),
    );
    link.shutdown(Shutdown::Write).unwrap();
    closed(&mut link);
    server.finish().unwrap();
}

fn checksum(tokens: &[u32]) -> u32 {
    let value = tokens
        .iter()
        .fold(17u64, |acc, &t| (257 * acc + t as u64) % 65521);
    97 + (value % 26) as u32
}

#[test]
fn split_round_trip_mirrors_decode_page_for_next_prefill() {
    let server = Server::mock(Mode::Pd);
    let (mut links, _) = server.multi(Mode::Pd);
    let tokens = [11, 22, 33, 44, 55];
    let table = [3, 1, 2];
    let mut request = |lane: usize, ticket, start: usize, end: usize, token| {
        let frame = batch(&[row(8, ticket, start as u32, &table, &tokens[start..end])]);
        transact(&mut links[lane], &frame, &ack(8, ticket, token));
    };
    request(0, 1, 0, 3, checksum(&tokens[..3]));
    request(2, 2, 0, 3, 0);
    request(1, 3, 3, 4, checksum(&tokens[..4]));
    request(3, 4, 2, 4, 0);
    request(0, 5, 4, 5, checksum(&tokens));
    drop(links.remove(2));
    server.finish().unwrap();
    for link in &mut links {
        closed(link);
    }
}

#[test]
fn tier_spill_restore_relocates_prefix() {
    let server = Server::mock(Mode::Tier);
    let (mut links, stamp) = server.multi(Mode::Tier);
    let tokens: Vec<_> = (1..=17).collect();
    transact(
        &mut links[0],
        &batch(&[row(9, 1, 0, &[55], &tokens[..16])]),
        &ack(9, 1, checksum(&tokens[..16])),
    );
    for (lane, ticket, page) in [(1, 2, 55), (2, 3, 12)] {
        let frame = batch(&[[ids(&[9, ticket]), words(&[page, 511])].concat()]);
        transact(&mut links[lane], &frame, &ack(9, ticket, 0));
    }
    transact(
        &mut links[0],
        &batch(&[row(9, 4, 16, &[12, 33], &tokens[16..])]),
        &ack(9, 4, checksum(&tokens)),
    );
    drop(links);
    server.finish().unwrap();

    let next = Server::mock(Mode::Tier);
    let (links, replacement) = next.multi(Mode::Tier);
    assert_ne!(stamp, replacement);
    drop(links);
    next.finish().unwrap();
}

#[test]
fn speculative_packed_outputs_and_authorized_wider_scrub() {
    let (tx, rx) = mpsc::channel();
    let server = Server::new(Mode::Spec, move |_| {
        Ok(Box::new(Probe(move |op| {
            tx.send(op).unwrap();
            Ok(vec![7, 8, 9, 10])
        })))
    });
    let mut link = server.connect(0);
    transact(&mut link, &config(0x53504331, STANDARD), b"SPC1");
    let launch = [
        words(&[2, 2, 0]),
        row(9, 21, 14, &[5, 2], &[1, 2, 3, 4]),
        row(10, 22, 0, &[4], &[5]),
    ]
    .concat();
    let expected = [
        ids(&[9, 21, 0]),
        words(&[3, 7, 8, 9, 0, 0]),
        ids(&[10, 22, 0]),
        words(&[1, 10, 0, 0, 0, 0]),
    ]
    .concat();
    transact(&mut link, &launch, &expected);
    assert_eq!(rx.recv_timeout(WAIT).unwrap(), Op::Forward(0, vec![2, 0]));
    for (serial, start, ranges) in [(23, 17, vec![(33, 1)]), (24, 14, vec![(94, 2), (32, 2)])] {
        let expected = [ids(&[9, 21, serial]), words(&[1, start, 18, 0, 0, 0])].concat();
        transact(&mut link, &grant(9, 21, serial, start, 18), &expected);
        assert_eq!(rx.recv_timeout(WAIT).unwrap(), Op::Clear(ranges));
    }
    link.write_all(&grant(9, 21, 25, 14, 18)).unwrap();
    closed(&mut link);
    assert!(matches!(
        server.finish(),
        Err(Error::Protocol("invalid speculative rollback"))
    ));
    assert!(rx.try_recv().is_err());
}

#[test]
fn malformed_batches_never_reach_the_backend() {
    let unreachable = Probe(|_| panic!("backend should not see this batch"));
    let reject = |lane: Lane, layout, frame: Vec<u8>| {
        let mut reply = Vec::new();
        let result = lane.run(
            &*frame,
            &mut reply,
            layout,
            &unreachable,
            &AtomicBool::new(false),
        );
        assert!(matches!(result, Err(Error::Protocol(_))), "{result:?}");
        assert!(reply.is_empty());
    };
    let write = || row(1, 11, 0, &[0], &[1]);
    let read = || row(2, 12, 2, &[0, 1], &[2]);
    for frame in [
        vec![1],
        words(&[0]),
        words(&[3]),
        words(&[u32::MAX]),
        batch(&[row(0, 11, 0, &[0], &[1])]),
        batch(&[row(1, 0, 0, &[0], &[1])]),
        batch(&[write(), row(1, 12, 0, &[1], &[1])]),
        batch(&[write(), row(2, 11, 0, &[1], &[1])]),
        batch(&[row(1, 11, 0, &[0, 0], &[1])]),
        batch(&[write(), row(2, 12, 0, &[4], &[1])]),
        batch(&[row(1, 11, 0, &[0], &[])]),
        batch(&[row(1, 11, 0, &[0], &[VOCAB])]),
        batch(&[row(1, 11, u32::MAX, &[0], &[1])]),
        batch(&[[ids(&[1, 11]), words(&[0, 1, u32::MAX])].concat()]),
        batch(&[[ids(&[1, 11]), words(&[0, u32::MAX, 1])].concat()]),
        batch(&[write(), read()]),
        batch(&[read(), write()]),
        batch(&[write(), row(2, 12, 0, &[0], &[1])]),
        batch(&[write()])[..31].to_vec(),
    ] {
        reject(Lane::Forward(0), SMALL, frame);
    }
    for (restore, gpu, host) in [(false, 1, 2), (true, 2, 1), (false, 256, 1), (true, 1, 512)] {
        let frame = batch(&[
            [ids(&[1, 2]), words(&[2, 2])].concat(),
            [ids(&[3, 4]), words(&[gpu, host])].concat(),
        ]);
        reject(Lane::Tier { restore }, STANDARD, frame);
    }
    for (draft, n) in [(u32::MAX, 2), (5, 6), (2, 2), (1, 130)] {
        let pages: Vec<_> = (0..10).collect();
        reject(
            Lane::Spec,
            STANDARD,
            [words(&[1, draft]), row(1, 2, 0, &pages, &vec![7; n])].concat(),
        );
    }
}

#[test]
fn speculative_grants_must_match_the_live_launch_and_serial() {
    let tokens = [3, 4, 5, 6];
    let launch = [words(&[1, 2]), row(1, 7, 0, &[0], &tokens)].concat();
    let expected = [
        ids(&[1, 7, 0]),
        words(&[
            3,
            checksum(&tokens[..2]),
            checksum(&tokens[..3]),
            checksum(&tokens),
            0,
            0,
        ]),
    ]
    .concat();
    for invalid in [
        vec![],
        launch.clone(),
        grant(1, 7, 7, 2, 4),
        grant(2, 7, 8, 2, 4),
        grant(1, 6, 8, 2, 4),
        grant(1, 7, 8, 1, 4),
        grant(1, 7, 8, 3, 5),
    ] {
        let mut out = Vec::new();
        let frame = [launch.clone(), invalid].concat();
        let result = Lane::Spec.run(
            &*frame,
            &mut out,
            STANDARD,
            &Mock::new(STANDARD),
            &AtomicBool::new(false),
        );
        assert!(matches!(result, Err(Error::Protocol(_))));
        assert_eq!(out, expected);
    }
    let mut out = Vec::new();
    let frame = [launch.clone(), grant(1, 7, 8, 4, 4), launch].concat();
    let result = Lane::Spec.run(
        &*frame,
        &mut out,
        STANDARD,
        &Mock::new(STANDARD),
        &AtomicBool::new(false),
    );
    assert!(matches!(
        result,
        Err(Error::Protocol("stale speculative launch"))
    ));
    assert_eq!(
        out,
        [expected, ids(&[1, 7, 8]), words(&[1, 4, 4, 0, 0, 0])].concat()
    );
}

#[test]
fn reject_bad_startup_before_dispatch() {
    for cfg in [
        words(&[0x53474c31, 1, 1, 1]),
        words(&[0x53474c32, 0, 2, 1]),
        words(&[0x53474c32, u32::MAX, u32::MAX, 1]),
        words(&[0x53474c32, 1, 1, 9]),
    ] {
        let server = Server::new(Mode::Compute, |_| panic!("invalid layout reached factory"));
        let mut link = server.connect(0);
        link.write_all(&cfg).unwrap();
        closed(&mut link);
        assert!(matches!(server.finish(), Err(Error::Protocol(_))));
    }
    for cfg in [
        words(&[0x48433102, 256, 16, 8, 512]),
        words(&[0x48433101, 256, 16, 8, 511]),
    ] {
        let server = Server::new(Mode::Tier, |_| panic!("invalid layout reached factory"));
        let mut link = server.connect(0);
        link.write_all(&cfg).unwrap();
        closed(&mut link);
        assert!(matches!(server.finish(), Err(Error::Protocol(_))));
    }
    let server = Server::new(Mode::Pd, |_| {
        Ok(Box::new(Probe(|_| panic!("early dispatch"))))
    });
    let mut p = server.connect(0);
    transact(&mut p, &config(0x50443101, SMALL), b"RDY3");
    read(&mut p, 16);
    p.write_all(&batch(&[row(1, 1, 0, &[0], &[1])])).unwrap();
    let mut d = server.connect(1);
    d.write_all(&config(0x50443102, STANDARD)).unwrap();
    closed(&mut d);
    closed(&mut p);
    assert!(matches!(
        server.finish(),
        Err(Error::Protocol("mismatched device layout"))
    ));
}

#[test]
fn startup_disconnect_aborts_pending_accept() {
    let server = Server::mock(Mode::Pd);
    let mut p = server.connect(0);
    transact(&mut p, &config(0x50443101, SMALL), b"RDY3");
    read(&mut p, 16);
    drop(p);
    assert!(matches!(server.finish(), Err(Error::Protocol(_))));
}

#[test]
fn backend_failure_or_panic_closes_all_lanes_without_ack() {
    for panic in [false, true] {
        let server = Server::new(Mode::Tier, move |_| {
            Ok(Box::new(Probe(move |_| {
                assert!(!panic, "injected panic");
                Err("copy failed".to_string())
            })))
        });
        let (mut links, _) = server.multi(Mode::Tier);
        links[0].write_all(&[1, 0]).unwrap();
        links[2]
            .write_all(&batch(&[[ids(&[1, 2]), words(&[0, 0])].concat()]))
            .unwrap();
        for link in &mut links {
            closed(link);
        }
        match server.finish().unwrap_err() {
            Error::Panicked if panic => {}
            Error::Backend(msg) if !panic => assert_eq!(msg, "copy failed"),
            err => panic!("unexpected {err}"),
        }
    }
}

#[test]
fn malformed_predictions_cannot_ack_any_row() {
    for predictions in [vec![4], vec![4, 5, 6], vec![4, VOCAB]] {
        let backend = Probe(|_| Ok(predictions.clone()));
        let frame = batch(&[row(1, 1, 0, &[0], &[9]), row(2, 2, 0, &[1], &[10])]);
        let mut reply = Vec::new();
        let result = Lane::Forward(0).run(
            &*frame,
            &mut reply,
            SMALL,
            &backend,
            &AtomicBool::new(false),
        );
        assert!(matches!(result, Err(Error::Protocol(_))));
        assert!(reply.is_empty());
    }
}

#[test]
fn held_forward_waits_for_completion_while_other_lanes_progress() {
    let (tx, rx) = mpsc::channel();
    let (release, wait) = mpsc::channel();
    let wait = std::sync::Mutex::new(wait);
    let server = Server::new(Mode::Pd, move |_| {
        Ok(Box::new(Probe(move |op| match op {
            Op::Forward(0, _) => {
                tx.send(()).unwrap();
                wait.lock().unwrap().recv_timeout(WAIT).unwrap();
                Ok(vec![151645])
            }
            Op::Forward(1, _) => Ok(vec![19]),
            Op::Copy(0, spans) => {
                assert_eq!(spans, [(7, 1), (2, 2)]);
                Ok(vec![])
            }
            _ => panic!("unexpected operation"),
        })))
    });
    let (mut links, _) = server.multi(Mode::Pd);
    links[0]
        .write_all(&batch(&[row(1, 1, 0, &[0], &[2])]))
        .unwrap();
    rx.recv_timeout(WAIT).unwrap();
    transact(
        &mut links[1],
        &batch(&[row(2, 2, 0, &[2], &[9])]),
        &ack(2, 2, 19),
    );
    transact(
        &mut links[2],
        &batch(&[row(3, 3, 1, &[3, 1], &[7, 8, 9])]),
        &ack(3, 3, 0),
    );
    links[0].set_nonblocking(true).unwrap();
    assert_eq!(
        links[0].peek(&mut [0]).unwrap_err().kind(),
        io::ErrorKind::WouldBlock
    );
    links[0].set_nonblocking(false).unwrap();
    release.send(()).unwrap();
    assert_eq!(
        read(&mut links[0], 24),
        [ids(&[1, 1]), words(&[151645, 1])].concat()
    );
    drop(links);
    server.finish().unwrap();
}

#[test]
fn startup_disconnect_aborts_partial_config_on_another_lane() {
    let server = Server::mock(Mode::Pd);
    let mut p = server.connect(0);
    transact(&mut p, &config(0x50443101, SMALL), b"RDY3");
    read(&mut p, 16);
    let mut d = server.connect(1);
    d.write_all(&words(&[0x50443102])).unwrap();
    drop(p);
    closed(&mut d);
    assert!(matches!(server.finish(), Err(Error::Protocol(_))));
}

#[test]
fn failed_speculative_cleanup_never_returns_a_grant_acknowledgement() {
    let backend = Probe(|op| match op {
        Op::Forward(..) => Ok(vec![7, 8]),
        Op::Clear(_) => Err("clear failed".into()),
        _ => panic!("unexpected operation"),
    });
    let frame = [
        words(&[1, 1]),
        row(10, 1, 0, &[2], &[11, 12]),
        grant(10, 1, 2, 0, 2),
    ]
    .concat();
    let mut out = Vec::new();
    let result = Lane::Spec.run(
        &*frame,
        &mut out,
        STANDARD,
        &backend,
        &AtomicBool::new(false),
    );
    assert!(matches!(result, Err(Error::Backend(_))));
    assert_eq!(out, [ids(&[10, 1, 0]), words(&[2, 7, 8, 0, 0, 0])].concat());
}
