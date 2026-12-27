use super::*;
use crate::Mock;
use std::net::{Ipv4Addr, Shutdown, TcpListener};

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
        session.descriptor(1, 2, &spans, 8),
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
