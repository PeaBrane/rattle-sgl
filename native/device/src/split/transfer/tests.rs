use super::*;
use crate::Mock;
use std::net::{Ipv4Addr, Shutdown, TcpListener};
use std::sync::{TryLockError, mpsc};

fn session() -> Session {
    Session {
        ready: [42; 20],
        slot_bytes: 4,
        max_ranges: 2,
    }
}

fn pair() -> (TcpStream, TcpStream) {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let a = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let b = listener.accept().unwrap().0;
    for link in [&a, &b] {
        link.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    }
    (a, b)
}

#[test]
fn incompatible_split_hello_fails_before_host_readiness() {
    for field in 0..7 {
        let (client, mut other) = pair();
        let peer = thread::spawn(move || {
            let mut hello = exact::<56>(&mut other).unwrap();
            hello[field * 8] ^= 1;
            other.write_all(&hello).unwrap();
        });
        let result = Session::open(&client, &Mock::new(STANDARD), false);
        assert!(matches!(result, Err(Protocol("mismatched split frame"))));
        peer.join().unwrap();
    }
}

#[test]
fn malformed_or_incomplete_commands_cannot_write_or_acknowledge() {
    let decode = Mock::new(STANDARD);
    let session = session();
    let spans = [(96, 1), (15, 1)];
    let reject = |mut request: &[u8]| {
        let mut reply = Vec::new();
        assert!(
            session
                .respond(&mut request, &mut reply, &decode, 1)
                .is_err()
        );
        assert!(reply.is_empty());
        assert_eq!(decode.read_kv(&spans).unwrap(), [0; 8]);
    };
    let data = [1, 0, 0, 0, 2, 0, 0, 0];
    let mut valid = session.descriptor(1, 0, &spans, 8);
    valid.extend(data);
    for end in 0..valid.len() {
        reject(&valid[..end]);
    }
    let mut stale = valid.clone();
    stale[12] ^= 1;
    reject(&stale);
    for mut request in [
        session.descriptor(2, 0, &spans, 8),
        session.descriptor(1, 3, &spans, 8),
        session.descriptor(1, HOST_EXPORT, &spans, 64),
        session.descriptor(1, HOST_EXPORT, &[(CPU_PAGES, 1)], 64),
        session.descriptor(1, HOST_EXPORT, &[(1, 2)], 64),
        session.descriptor(1, HOST_EXPORT, &[(1, 1)], 4),
        session.descriptor(1, 0, &spans, 7),
        session.descriptor(1, 0, &[(96, 1), (96, 1)], 8),
        session.descriptor(1, 0, &[(15, 2)], 8),
        session.descriptor(1, 0, &[(4096, 2)], 8),
        session.descriptor(1, 0, &[(96, 0)], 0),
        session.descriptor(1, 0, &[], 0),
        session.descriptor(1, 1, &[(96, 1), (64, 1), (32, 1)], 12),
    ] {
        request.extend(data);
        reject(&request);
    }
    let mut reply = Vec::new();
    session
        .respond(&mut &valid[..], &mut reply, &decode, 1)
        .unwrap();
    assert_eq!(decode.read_kv(&spans).unwrap(), data);
    assert_eq!(reply, valid[..valid.len() - 8]);
}

#[test]
fn bad_host_export_receipt_poisoning_prevents_subsequent_gpu_transfers() {
    let prefill = Mock::new(STANDARD);
    let frame = session().descriptor(1, HOST_EXPORT, &[(4, 1)], 64);
    for (status, ack) in [
        (2u32, frame.clone()),
        (0, session().descriptor(2, HOST_EXPORT, &[(4, 1)], 64)),
        (1, session().descriptor(1, HOST_EXPORT, &[(3, 1)], 64)),
        (1, session().descriptor(1, 1, &[(4, 1)], 64)),
        (1, frame[..frame.len() - 1].to_vec()),
    ] {
        let (client, mut decode) = pair();
        let channel = Channel::new(&client, session());
        decode.write_all(&status.to_le_bytes()).unwrap();
        if status == 1 {
            decode.write_all(&[7; 64]).unwrap();
        }
        decode.write_all(&ack).unwrap();
        decode.shutdown(Shutdown::Write).unwrap();
        assert!(channel.export(4).is_err());
        assert!(matches!(
            channel.copy(&prefill, 0, &[(16, 1)]),
            Err(Protocol("failed split channel"))
        ));
    }
}

#[test]
fn queued_gpu_copies_wait_for_the_complete_host_export_receipt() {
    for disconnect in [false, true] {
        let prefill = Mock::new(STANDARD);
        let decode = Mock::new(STANDARD);
        let page = 37u32.to_le_bytes().repeat(STANDARD.width);
        decode.peer_import(4, &page).unwrap();
        prefill.write_kv(&[(16, 1)], &11u32.to_le_bytes()).unwrap();
        decode.write_kv(&[(32, 1)], &23u32.to_le_bytes()).unwrap();
        let (client, mut peer) = pair();
        let channel = Channel::new(&client, session());
        let (started, ready) = mpsc::channel();
        let copy = |source, slot| {
            let blocked = matches!(channel.next.try_lock(), Err(TryLockError::WouldBlock));
            started.send(blocked).unwrap();
            channel.copy(&prefill, source, &[(slot, 1)])
        };
        thread::scope(|scope| {
            let export = scope.spawn(|| channel.export(4));
            let mut response = Vec::new();
            session()
                .respond(&mut peer, &mut response, &decode, 1)
                .unwrap();
            // Deliver the entire snapshot but withhold the last descriptor byte.
            let (last, partial) = response.split_last().unwrap();
            peer.write_all(partial).unwrap();
            let push = scope.spawn(|| copy(0, 16));
            let pull = scope.spawn(|| copy(1, 32));
            for _ in 0..2 {
                assert!(ready.recv_timeout(Duration::from_secs(3)).unwrap());
            }
            assert!(!export.is_finished() && !push.is_finished() && !pull.is_finished());
            peer.set_nonblocking(true).unwrap();
            assert_eq!(
                peer.peek(&mut [0]).unwrap_err().kind(),
                io::ErrorKind::WouldBlock
            );
            peer.set_nonblocking(false).unwrap();

            if disconnect {
                peer.shutdown(Shutdown::Write).unwrap();
                assert!(matches!(
                    export.join().unwrap(),
                    Err(Protocol("truncated split frame"))
                ));
                for copy in [push, pull] {
                    assert!(matches!(
                        copy.join().unwrap(),
                        Err(Protocol("failed split channel"))
                    ));
                }
                client.shutdown(Shutdown::Write).unwrap();
                assert_eq!(peer.read(&mut [0]).unwrap(), 0);
                assert_eq!(prefill.read_kv(&[(32, 1)]).unwrap(), [0; 4]);
                return;
            }

            peer.write_all(&[*last]).unwrap();
            assert_eq!(export.join().unwrap().unwrap(), Some(page));
            // Either direction may acquire the channel first.
            for seq in 2..=3 {
                session()
                    .respond(&mut &peer, &mut &peer, &decode, seq)
                    .unwrap();
            }
            push.join().unwrap().unwrap();
            pull.join().unwrap().unwrap();
            assert_eq!(decode.read_kv(&[(16, 1)]).unwrap(), 11u32.to_le_bytes());
            assert_eq!(prefill.read_kv(&[(32, 1)]).unwrap(), 23u32.to_le_bytes());
        });
    }
}

#[test]
fn wrong_or_truncated_reverse_receipt_poison_both_directions() {
    let prefill = Mock::new(STANDARD);
    let spans = [(70, 1)];
    let mut stale = session().descriptor(1, 1, &spans, 4);
    stale[8] ^= 1;
    for mut ack in [
        stale,
        session().descriptor(2, 1, &spans, 4),
        session().descriptor(1, 0, &spans, 4),
        session().descriptor(1, 1, &[(71, 1)], 4),
        session().descriptor(1, 1, &spans, 4)[..32].to_vec(),
    ] {
        let (client, mut decode) = pair();
        let channel = Channel::new(&client, session());
        let mut response = 21u32.to_le_bytes().to_vec();
        response.append(&mut ack);
        decode.write_all(&response).unwrap();
        decode.shutdown(Shutdown::Write).unwrap();
        assert!(channel.copy(&prefill, 1, &spans).is_err());
        assert_eq!(prefill.read_kv(&spans).unwrap(), [0; 4]);
        assert!(matches!(
            channel.copy(&prefill, 0, &spans),
            Err(Protocol("failed split channel"))
        ));
        assert!(matches!(
            channel.export(4),
            Err(Protocol("failed split channel"))
        ));
    }
}

#[test]
fn losing_decode_after_one_chunk_fails_the_grant_and_queued_reverse_copy() {
    let prefill = Mock::new(STANDARD);
    let spans = [(0, 16), (64, 16), (32, 1)];
    let (client, mut decode) = pair();
    let channel = Channel::new(&client, session());
    thread::scope(|scope| {
        let forward = scope.spawn(|| channel.copy(&prefill, 0, &spans));
        session()
            .respond(&mut &decode, &mut &decode, &Mock::new(STANDARD), 1)
            .unwrap();
        let second = session().descriptor(2, 0, &spans[2..], 4);
        expect(&mut decode, &second).unwrap();
        exact::<4>(&mut decode).unwrap();
        let reverse = scope.spawn(|| channel.copy(&prefill, 1, &[(96, 16)]));
        decode.shutdown(Shutdown::Both).unwrap();
        assert!(forward.join().unwrap().is_err());
        assert!(matches!(
            reverse.join().unwrap(),
            Err(Protocol("failed split channel"))
        ));
    });
}

#[test]
fn bidirectional_gather_scatter_splits_grants_without_copying_neighbor_slots() {
    let prefill = Mock::new(STANDARD);
    let decode = Mock::new(STANDARD);
    let spans = [(97, 3), (14, 2), (48, 1)];
    let data: Vec<_> = (1u32..=6).flat_map(u32::to_le_bytes).collect();
    prefill.write_kv(&spans, &data).unwrap();
    let (a, b) = pair();
    let mut out = &b;
    let mut input = &b;
    let channel = Channel::new(&a, session());
    thread::scope(|scope| {
        scope.spawn(|| {
            for seq in 1..=4 {
                session()
                    .respond(&mut input, &mut out, &decode, seq)
                    .unwrap();
            }
        });
        channel.copy(&prefill, 0, &spans).unwrap();
        assert_eq!(decode.read_kv(&spans).unwrap(), data);
        assert_eq!(
            decode.read_kv(&[(96, 1), (100, 1), (16, 1)]).unwrap(),
            [0; 12]
        );
        let replacement = [31u32; 6]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        decode.write_kv(&spans, &replacement).unwrap();
        channel.copy(&prefill, 1, &spans).unwrap();
        assert_eq!(prefill.read_kv(&spans).unwrap(), replacement);
    });
}
