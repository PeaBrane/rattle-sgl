use super::*;
use crate::{
    Mock,
    wire::{exact, id, word},
};
use std::{io::Read, net::Shutdown, sync::mpsc, thread};

const WAIT: Duration = Duration::from_secs(5);

fn launch() -> (
    Vec<SocketAddr>,
    mpsc::Receiver<DeviceResult<()>>,
    SocketAddr,
) {
    let private = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let a = TcpStream::connect(private.local_addr().unwrap()).unwrap();
    let b = private.accept().unwrap().0;
    let peer = PeerConfig {
        listener: TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap(),
        donors: BTreeMap::new(),
    };
    let address = peer.listener.local_addr().unwrap();
    let (tx, done) = mpsc::channel();
    let mut addrs = Vec::new();
    for (count, link, config) in [(7, a, Some(peer)), (3, b, None)] {
        let listeners = server::bind_ports(0, count).unwrap();
        addrs.extend(listeners.iter().map(|l| l.local_addr().unwrap()));
        let result = tx.clone();
        thread::spawn(move || {
            let worker = start(listeners, link, config, |layout| {
                Ok(Box::new(Mock::new(layout)))
            });
            result.send(worker).unwrap();
        });
    }
    (addrs, done, address)
}

fn connect(addr: SocketAddr, index: u32) -> TcpStream {
    let mut link = TcpStream::connect(addr).unwrap();
    link.set_read_timeout(Some(WAIT)).unwrap();
    for word in [0x53500201 + index, 256, 16, 8, 512] {
        link.write_all(&word.to_le_bytes()).unwrap();
    }
    link
}

fn connected() -> (Vec<TcpStream>, mpsc::Receiver<DeviceResult<()>>, SocketAddr) {
    let (addrs, done, address) = launch();
    let mut links = Vec::new();
    let mut stamp = [0; 20];
    for (index, addr) in addrs.into_iter().enumerate() {
        let mut link = connect(addr, index as u32);
        let ready = exact::<20>(&mut link).unwrap();
        if index == 0 {
            assert_eq!(&ready[..4], b"RDY3");
            assert_ne!(ready[4..], [0; 16]);
            stamp = ready;
        }
        assert_eq!(ready, stamp);
        links.push(link);
    }
    for link in &mut links[5..7] {
        link.write_all(&[1; 16]).unwrap();
    }
    (links, done, address)
}

#[test]
fn same_incarnation_on_all_ten_lanes_and_idle_decode_restore_loss_stops_prefill() {
    let (mut links, done, _) = connected();
    drop(links.pop());
    for _ in 0..2 {
        done.recv_timeout(WAIT).unwrap().unwrap();
    }
    for link in links {
        match link.peek(&mut [0]) {
            Ok(0) => {}
            Err(e) if e.kind() == std::io::ErrorKind::ConnectionReset => {}
            state => panic!("split lane still live: {state:?}"),
        }
    }
}

fn issue(link: &mut TcpStream, ticket: u64, body: &[u32]) {
    let mut frame = 1u32.to_le_bytes().to_vec();
    frame.extend(1u64.to_le_bytes());
    frame.extend(ticket.to_le_bytes());
    frame.extend(body.iter().flat_map(|v| v.to_le_bytes()));
    link.write_all(&frame).unwrap();
}

fn receipt(link: &mut TcpStream, ticket: u64) -> u32 {
    assert_eq!(id(link).unwrap(), 1);
    assert_eq!(id(link).unwrap(), ticket);
    let token = word(link).unwrap();
    assert_eq!(word(link).unwrap(), 0);
    token
}

#[test]
fn decode_completed_page_survives_local_spill_and_reverse_transfer() {
    let (mut links, done, _) = connected();
    let row = |page, last| {
        let mut words = vec![0, 2, 17, page, 4];
        words.extend([17; 15]);
        words.extend([last, 99]);
        words
    };
    issue(&mut links[0], 1, &row(10, 17));
    let a = receipt(&mut links[0], 1);
    let mut prefix = vec![0, 1, 15, 10];
    prefix.extend([17; 15]);
    issue(&mut links[1], 2, &prefix);
    assert_eq!(receipt(&mut links[1], 2), 0);
    issue(&mut links[7], 3, &[15, 1, 1, 10, 17]);
    receipt(&mut links[7], 3);
    issue(&mut links[0], 4, &row(20, 18));
    let b = receipt(&mut links[0], 4);
    assert_ne!(a, b);

    // Both CPU pools use slot 511 for different pages. Keep an independent
    // P→D grant outstanding while both spill lanes can be active.
    issue(&mut links[8], 5, &[10, 511]);
    issue(&mut links[3], 6, &[20, 511]);
    let mut push = vec![0, 1, 16, 20];
    push.extend([17; 15]);
    push.push(18);
    issue(&mut links[1], 7, &push);
    for (lane, ticket) in [(1, 7), (3, 6), (8, 5)] {
        assert_eq!(receipt(&mut links[lane], ticket), 0);
    }
    issue(&mut links[9], 8, &[30, 511]);
    issue(&mut links[4], 9, &[40, 511]);
    assert_eq!(receipt(&mut links[9], 8), 0);
    assert_eq!(receipt(&mut links[4], 9), 0);

    let mut pull = vec![0, 1, 16, 30];
    pull.extend([17; 16]);
    issue(&mut links[2], 10, &pull);
    assert_eq!(receipt(&mut links[2], 10), 0);
    for (lane, ticket, page, expected) in [
        (7, 11, 30, a),
        (0, 12, 30, a),
        (0, 13, 40, b),
        (7, 14, 20, b),
    ] {
        issue(&mut links[lane], ticket, &[16, 2, 1, page, 5, 99]);
        assert_eq!(receipt(&mut links[lane], ticket), expected);
    }
    drop(links);
    for _ in 0..2 {
        done.recv_timeout(WAIT).unwrap().unwrap();
    }
}

#[test]
fn peer_grant_selects_the_local_cpu_pool_without_exposing_slots_to_the_peer() {
    let (mut links, done, address) = connected();
    for (forward, spill, token, ticket) in [(0, 3, 12u32, 1), (7, 8, 37, 3)] {
        let mut row = vec![0, 1, 16, 5];
        row.extend([token; 16]);
        issue(&mut links[forward], ticket, &row);
        receipt(&mut links[forward], ticket);
        issue(&mut links[spill], ticket + 1, &[5, 511]);
        assert_eq!(receipt(&mut links[spill], ticket + 1), 0);
    }
    for (ticket, slot, token, hit) in [
        (5u64, 512, 37u32, false), // D slot zero is uninitialized.
        (6, 1024, 37, false),
        (7, u64::MAX, 37, false),
        (8, 1023, 37, true),
        (9, 511, 12, true),
    ] {
        let mut request = b"HKVPULL1".to_vec();
        request.extend([1; 16]); // Same epoch and model domain as connected().
        request.extend([1u64, 64, 16, 16].into_iter().flat_map(u64::to_le_bytes));
        request.extend([token; 16].into_iter().flat_map(u32::to_le_bytes));
        let mut peer = TcpStream::connect(address).unwrap();
        peer.set_read_timeout(Some(WAIT)).unwrap();
        peer.write_all(&request).unwrap();
        peer.shutdown(Shutdown::Write).unwrap();
        let local = &mut links[6];
        assert_eq!(exact::<72>(local).unwrap(), request[48..]);
        for field in [ticket, 42, slot] {
            local.write_all(&field.to_le_bytes()).unwrap();
        }
        for field in [ticket, 42, u64::from(hit)] {
            assert_eq!(id(local).unwrap(), field);
        }
        let mut response = Vec::new();
        peer.read_to_end(&mut response).unwrap();
        if !hit {
            assert!(response.is_empty());
            continue;
        }
        let mut state = 17u32;
        for _ in 0..16 {
            state = (state * 257 + token) % 65521;
            request.extend(state.to_le_bytes());
        }
        assert_eq!(response, request);
    }
    drop(links);
    for _ in 0..2 {
        done.recv_timeout(WAIT).unwrap().unwrap();
    }
}

#[test]
fn torn_startup_closes_the_other_worker_waiting_for_its_first_host_lane() {
    let (addrs, done, _) = launch();
    let mut first = connect(addrs[0], 0);
    exact::<20>(&mut first).unwrap();
    let _second = connect(addrs[1], 7);
    for _ in 0..2 {
        assert!(done.recv_timeout(WAIT).unwrap().is_err());
    }
}
