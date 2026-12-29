use super::*;
use crate::Pending;
use std::sync::{Arc, atomic::AtomicUsize, mpsc::Sender};

fn start_pipeline(
    factory: impl FnOnce(Layout) -> Result<Box<dyn Backend>, String> + Send + 'static,
) -> Server {
    Server::spawn(bind_ports(0, 1).unwrap(), move |mut listeners| {
        crate::pipeline::start(listeners.remove(0), factory)
    })
}

fn handshake(server: &Server) -> TcpStream {
    let mut link = server.connect(0);
    transact(&mut link, &config(0x53474c33, SMALL), b"RDY2");
    link
}

fn single(ticket: u64, page: u32) -> Vec<u8> {
    [
        words(&[1, 1]),
        row(ticket, ticket, 0, &[page], &[7]),
        words(&[page * 2]),
    ]
    .concat()
}

#[test]
fn mock_follows_noncontiguous_pages_across_batches() {
    let server = start_pipeline(|layout| Ok(Box::new(Mock::new(layout))));
    let mut link = handshake(&server);
    transact(
        &mut link,
        &[
            words(&[1, 0]),
            row(1, 11, 0, &[2, 0], &[7, 8, 9]),
            words(&[4, 5, 0]),
        ]
        .concat(),
        &ack(1, 11, checksum(&[7, 8, 9])),
    );
    transact(
        &mut link,
        &[words(&[1, 1]), row(1, 12, 3, &[2, 0], &[10]), words(&[1])].concat(),
        &ack(1, 12, checksum(&[7, 8, 9, 10])),
    );
    drop(link);
    server.finish().unwrap();
}

#[test]
fn rejects_sgl2_and_malformed_dispatch_before_backend() {
    let server = start_pipeline(|_| panic!("SGL2 reached factory"));
    let mut link = server.connect(0);
    link.write_all(&config(0x53474c32, SMALL)).unwrap();
    closed(&mut link);
    assert!(matches!(server.finish(), Err(Error::Protocol(_))));

    let one = row(1, 11, 0, &[1], &[7]);
    let two = row(2, 12, 1, &[3, 0], &[8, 9]);
    let prefix = [words(&[2, 0]), one.clone(), words(&[2]), two.clone()].concat();
    for frame in [
        words(&[0, 0]),
        words(&[3, 3]),
        [words(&[1, 0]), one.clone(), words(&[2])].concat(),
        [words(&[1, 2]), one, words(&[2])].concat(),
        [words(&[1, 1]), two, words(&[7, 0])].concat(),
        [prefix.clone(), words(&[7, 1])].concat(),
        [prefix.clone(), words(&[u32::MAX, 0])].concat(),
        [prefix, words(&[7])].concat(),
        [words(&[1, 1]), row(1, 11, 0, &[4], &[7]), words(&[8])].concat(),
        [
            words(&[2, 2]),
            single(1, 0)[8..].to_vec(),
            single(2, 0)[8..].to_vec(),
        ]
        .concat(),
    ] {
        let server = start_pipeline(|_| Ok(Box::new(Probe(|_| panic!("bad dispatch")))));
        let mut link = handshake(&server);
        link.write_all(&frame).unwrap();
        let _ = link.shutdown(Shutdown::Write);
        closed(&mut link);
        assert!(matches!(server.finish(), Err(Error::Protocol(_))));
    }
}

struct Launch {
    ticket: u64,
    order: usize,
    slots: Vec<u32>,
    bucket: usize,
    complete: Sender<Result<Vec<u32>, String>>,
}

struct Deferred {
    issued: Sender<Launch>,
    fenced: Sender<(u64, usize)>,
    sequence: Arc<AtomicUsize>,
}

struct Fence {
    ticket: u64,
    result: Receiver<Result<Vec<u32>, String>>,
    fenced: Sender<(u64, usize)>,
    sequence: Arc<AtomicUsize>,
}

impl Pending for Fence {
    fn wait(self: Box<Self>) -> Result<Vec<u32>, String> {
        let result = self.result.recv_timeout(WAIT).expect("missing completion");
        let order = self.sequence.fetch_add(1, Ordering::SeqCst);
        self.fenced.send((self.ticket, order)).unwrap();
        result
    }
}

impl Backend for Deferred {
    fn submit_forward(&self, plan: &crate::Dispatch) -> Result<Box<dyn Pending>, String> {
        let order = self.sequence.fetch_add(1, Ordering::SeqCst);
        let ticket = plan.rows()[0].ticket;
        let (complete, result) = mpsc::channel();
        self.issued
            .send(Launch {
                ticket,
                order,
                slots: plan.slots().to_vec(),
                bucket: plan.graph_bucket(),
                complete,
            })
            .unwrap();
        Ok(Box::new(Fence {
            ticket,
            result,
            fenced: self.fenced.clone(),
            sequence: self.sequence.clone(),
        }))
    }

    fn forward(&self, _: usize, _: &[Row], _: &[usize]) -> Result<Vec<u32>, String> {
        unreachable!()
    }
    fn copy(&self, _: usize, _: &[(usize, usize)]) -> Result<(), String> {
        unreachable!()
    }
    fn tier(&self, _: bool, _: &[(usize, usize)]) -> Result<(), String> {
        unreachable!()
    }
    fn clear(&self, _: &[(usize, usize)]) -> Result<(), String> {
        unreachable!()
    }
    fn eos(&self, token: u32) -> bool {
        token == 151645
    }
}

fn deferred() -> (Server, TcpStream, Receiver<Launch>, Receiver<(u64, usize)>) {
    let (issued, launches) = mpsc::channel();
    let (fenced, waits) = mpsc::channel();
    let server = start_pipeline(move |_| {
        Ok(Box::new(Deferred {
            issued,
            fenced,
            sequence: Arc::default(),
        }))
    });
    let link = handshake(&server);
    (server, link, launches, waits)
}

#[test]
fn submits_two_before_first_fence_then_replies_in_order_on_half_close() {
    let (server, mut link, launches, waits) = deferred();
    let frames = [
        words(&[1, 0]),
        row(1, 11, 1, &[2, 0], &[7, 9]),
        words(&[5, 0]),
        words(&[2, 2]),
        row(2, 12, 0, &[1], &[8]),
        words(&[2]),
        row(3, 13, 0, &[3], &[10]),
        words(&[6]),
        single(14, 2),
    ]
    .concat();
    link.write_all(&frames).unwrap();
    link.shutdown(Shutdown::Write).unwrap();
    let first = launches.recv_timeout(WAIT).unwrap();
    let second = launches.recv_timeout(WAIT).unwrap();
    assert_eq!(
        (first.ticket, first.slots, first.bucket),
        (11, vec![5, 0], 0)
    );
    assert_eq!(
        (second.ticket, second.slots, second.bucket),
        (12, vec![2, 6], 2)
    );
    second.complete.send(Ok(vec![3, 151645])).unwrap();
    first.complete.send(Ok(vec![2])).unwrap();
    let third = launches.recv_timeout(WAIT).unwrap();
    let (ticket, first_fence) = waits.recv_timeout(WAIT).unwrap();
    assert_eq!((ticket, third.ticket), (11, 14));
    assert!(first.order < second.order && second.order < first_fence);
    assert!(first_fence < third.order);
    third.complete.send(Ok(vec![4])).unwrap();
    let expected = [
        ack(1, 11, 2),
        ack(2, 12, 3),
        ids(&[3, 13]),
        words(&[151645, 1]),
        ack(14, 14, 4),
    ]
    .concat();
    assert_eq!(read(&mut link, expected.len()), expected);
    closed(&mut link);
    server.finish().unwrap();
    assert_eq!(
        waits
            .try_iter()
            .map(|(ticket, _)| ticket)
            .collect::<Vec<_>>(),
        [12, 14]
    );
}

#[test]
fn failed_fence_drains_already_submitted_successor_without_reply() {
    let (server, mut link, launches, waits) = deferred();
    link.write_all(&[single(1, 0), single(2, 1), single(3, 2)].concat())
        .unwrap();
    let first = launches.recv_timeout(WAIT).unwrap();
    let second = launches.recv_timeout(WAIT).unwrap();
    first.complete.send(Err("device failure".into())).unwrap();
    closed(&mut link);
    second.complete.send(Ok(vec![9])).unwrap();
    assert!(matches!(server.finish(), Err(Error::Backend(msg)) if msg == "device failure"));
    assert_eq!(waits.try_iter().collect::<Vec<_>>(), [(1, 2), (2, 3)]);
    assert!(launches.try_recv().is_err());
}

#[test]
fn bad_successor_closes_link_and_still_fences_first_batch() {
    let (server, mut link, launches, waits) = deferred();
    link.write_all(&single(1, 0)).unwrap();
    let first = launches.recv_timeout(WAIT).unwrap();
    link.write_all(&words(&[0])).unwrap();
    closed(&mut link);
    first.complete.send(Ok(vec![8])).unwrap();
    assert!(matches!(server.finish(), Err(Error::Protocol(_))));
    assert_eq!(waits.try_iter().collect::<Vec<_>>(), [(1, 1)]);
}

#[test]
fn invalid_predictions_interrupt_idle_reader() {
    for tokens in [vec![], vec![VOCAB], vec![7, 8]] {
        let (server, mut link, launches, _waits) = deferred();
        link.write_all(&single(1, 0)).unwrap();
        launches
            .recv_timeout(WAIT)
            .unwrap()
            .complete
            .send(Ok(tokens))
            .unwrap();
        closed(&mut link);
        assert!(matches!(server.finish(), Err(Error::Protocol(_))));
    }
}
