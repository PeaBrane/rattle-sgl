use super::*;
use crate::{Mock, wire::exact};
use std::{sync::mpsc, thread};

const WAIT: Duration = Duration::from_secs(5);

fn launch() -> (Vec<SocketAddr>, mpsc::Receiver<DeviceResult<()>>) {
    let private = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let a = TcpStream::connect(private.local_addr().unwrap()).unwrap();
    let b = private.accept().unwrap().0;
    let peer = PeerConfig {
        listener: TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap(),
        donors: BTreeMap::new(),
    };
    let (tx, done) = mpsc::channel();
    let mut addrs = Vec::new();
    for (count, link, config) in [(7, a, Some(peer)), (1, b, None)] {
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
    (addrs, done)
}

fn connect(addr: SocketAddr, index: u32) -> TcpStream {
    let mut link = TcpStream::connect(addr).unwrap();
    link.set_read_timeout(Some(WAIT)).unwrap();
    for word in [0x53500101 + index, 256, 16, 8, 512] {
        link.write_all(&word.to_le_bytes()).unwrap();
    }
    link
}

#[test]
fn same_incarnation_on_all_eight_lanes_and_idle_decode_loss_stops_prefill() {
    let (addrs, done) = launch();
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
    drop(links.pop());
    for _ in 0..2 {
        done.recv_timeout(WAIT).unwrap().unwrap();
    }
    for link in links {
        match link.peek(&mut [0]) {
            Ok(0) => {}
            Err(e) if e.kind() == std::io::ErrorKind::ConnectionReset => {}
            state => panic!("prefill lane still live: {state:?}"),
        }
    }
}

#[test]
fn torn_startup_closes_the_other_worker_waiting_for_its_first_host_lane() {
    let (addrs, done) = launch();
    let mut first = connect(addrs[0], 0);
    exact::<20>(&mut first).unwrap();
    let _second = connect(addrs[1], 7);
    for _ in 0..2 {
        assert!(done.recv_timeout(WAIT).unwrap().is_err());
    }
}
