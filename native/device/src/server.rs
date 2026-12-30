use crate::{
    Backend, DeviceResult, Error, Layout, Mode,
    peer::{Peer, PeerConfig},
    wire::Config,
};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, BufReader, Read, Write},
    net::{Ipv4Addr, Shutdown, SocketAddr, TcpListener, TcpStream},
    panic::{AssertUnwindSafe, catch_unwind},
    sync::atomic::{AtomicBool, Ordering},
    thread,
    time::{Duration, Instant},
};

pub(super) const STARTUP: Duration = Duration::from_secs(30);

pub(super) fn ready(mode: Mode) -> DeviceResult<Vec<u8>> {
    Ok(match mode {
        Mode::Compute => b"RDY2".to_vec(),
        Mode::Spec => b"SPC1".to_vec(),
        Mode::Tier | Mode::Pd => group_ready()?.to_vec(),
    })
}

fn group_ready() -> DeviceResult<[u8; 20]> {
    // A mix-up detector shared by all lanes, not authentication.
    let mut packet = [0; 20];
    packet[..4].copy_from_slice(b"RDY3");
    File::open("/dev/urandom")?.read_exact(&mut packet[4..])?;
    packet[10] = (packet[10] & 0x0f) | 0x40;
    packet[12] = (packet[12] & 0x3f) | 0x80;
    Ok(packet)
}

/// Establish one TP2 incarnation. The host waits for the leader's ready
/// message before connecting the follower, so load both devices together.
pub fn rank_links<T>(
    port: u16,
    rank_port: u16,
    load: impl FnOnce(Layout) -> Result<T, String>,
) -> Result<([TcpStream; 2], T), String> {
    guarded(|| {
        let listeners = [
            TcpListener::bind((Ipv4Addr::LOCALHOST, port))?,
            TcpListener::bind((Ipv4Addr::LOCALHOST, rank_port))?,
        ];
        announce(&listeners)?;
        let [leader, follower] = listeners;
        let config = |rank: u32| Config {
            magic: 0x54503200 + rank,
            mode: Mode::Compute,
        };
        let ready = group_ready()?;
        let (mut leader, layout) = connect(config(0), leader, &[], None)?;
        if layout != crate::STANDARD {
            return Err(Error::Protocol("invalid TP2 layout"));
        }
        let team = load(layout).map_err(Error::Backend)?;
        leader.write_all(&ready)?;
        leader.set_nonblocking(true)?;
        let (mut follower, peer_layout) = connect(
            config(1),
            follower,
            std::slice::from_ref(&leader),
            Some(STARTUP),
        )?;
        if peer_layout != layout {
            return Err(Error::Protocol("mismatched TP2 layout"));
        }
        follower.write_all(&ready)?;
        leader.set_nonblocking(false)?;
        Ok(([leader, follower], team))
    })
    .map_err(|e| e.to_string())
}

pub(super) fn guarded<T>(f: impl FnOnce() -> DeviceResult<T>) -> DeviceResult<T> {
    catch_unwind(AssertUnwindSafe(f)).map_err(|_| Error::Panicked)?
}

/// Bind loopback, print DEVICE followed by ordered lane ports, and serve a
/// single worker incarnation. Port selects the first lane (0 for ephemeral).
/// The factory must initialize and warm all pools before returning. The
/// host connects serially and waits for each ready message before the next.
pub fn serve(
    mode: Mode,
    port: u16,
    factory: impl FnOnce(Layout) -> Result<Box<dyn Backend>, String>,
) -> Result<(), String> {
    serve_inner(mode, port, None, factory)
}

/// Enable peer exchange for a tier worker on a trusted private network.
/// The extra loopback lanes are pull and export, in that order. The separate
/// peer listener serves raw KV without authentication or encryption.
pub fn serve_peer(
    port: u16,
    listen: SocketAddr,
    donors: BTreeMap<u16, SocketAddr>,
    factory: impl FnOnce(Layout) -> Result<Box<dyn Backend>, String>,
) -> Result<(), String> {
    let listener = TcpListener::bind(listen).map_err(|e| format!("peer listen: {e}"))?;
    let config = PeerConfig { listener, donors };
    serve_inner(Mode::Tier, port, Some(config), factory)
}

fn serve_inner(
    mode: Mode,
    port: u16,
    peer: Option<PeerConfig>,
    factory: impl FnOnce(Layout) -> Result<Box<dyn Backend>, String>,
) -> Result<(), String> {
    guarded(|| {
        let listeners = bind(mode, port, peer.is_some())?;
        announce(&listeners)?;
        start(mode, listeners, peer, factory)
    })
    .map_err(|err| err.to_string())
}

fn bind(mode: Mode, port: u16, peer: bool) -> io::Result<Vec<TcpListener>> {
    let lanes = mode.lanes().len() + if peer { 2 } else { 0 };
    bind_ports(port, lanes)
}

pub(super) fn bind_ports(port: u16, lanes: usize) -> io::Result<Vec<TcpListener>> {
    (0..lanes)
        .map(|i| TcpListener::bind((Ipv4Addr::LOCALHOST, if i == 0 { port } else { 0 })))
        .collect()
}

pub(super) fn announce(listeners: &[TcpListener]) -> io::Result<()> {
    let mut stdout = io::stdout().lock();
    write!(stdout, "DEVICE")?;
    for listener in listeners {
        write!(stdout, " {}", listener.local_addr()?.port())?;
    }
    writeln!(stdout)?;
    stdout.flush()
}

// Check established links during both accept and partial config reads.
// An unpaired local worker may wait indefinitely for its first host.
fn wait_for_lane(peers: &[TcpStream], deadline: Instant) -> DeviceResult<()> {
    for peer in peers {
        match peer.peek(&mut [0]) {
            Ok(0) => return Err(Error::Protocol("lane closed during startup")),
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
            Err(e) => return Err(e.into()),
        }
    }
    if Instant::now() >= deadline {
        return Err(Error::Protocol("timed out waiting for lane"));
    }
    thread::sleep(Duration::from_millis(2));
    Ok(())
}

pub(super) fn accept(
    listener: TcpListener,
    peers: &[TcpStream],
    timeout: Option<Duration>,
) -> DeviceResult<TcpStream> {
    listener.set_nonblocking(timeout.is_some())?;
    let deadline = Instant::now() + timeout.unwrap_or_default();
    loop {
        match listener.accept() {
            Ok((link, _)) => return Ok(link),
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => wait_for_lane(peers, deadline)?,
            Err(e) => return Err(e.into()),
        }
    }
}

pub(super) fn connect(
    expected: Config,
    listener: TcpListener,
    peers: &[TcpStream],
    timeout: Option<Duration>,
) -> DeviceResult<(TcpStream, Layout)> {
    let mut link = accept(listener, peers, timeout)?;
    link.set_nodelay(true)?;
    link.set_nonblocking(true)?;
    let deadline = Instant::now() + STARTUP;
    let mut config = [0; 20];
    let n = if expected.mode == Mode::Tier { 20 } else { 16 };
    let mut got = 0;
    while got < n {
        match link.read(&mut config[got..n]) {
            Ok(0) => return Err(Error::Protocol("truncated lane config")),
            Ok(size) => got += size,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => wait_for_lane(peers, deadline)?,
            Err(e) => return Err(e.into()),
        }
    }
    let layout = expected.read(&mut &config[..n])?;
    link.set_nonblocking(false)?;
    link.set_write_timeout(Some(STARTUP))?;
    Ok((link, layout))
}

fn start(
    mode: Mode,
    listeners: Vec<TcpListener>,
    peer: Option<PeerConfig>,
    factory: impl FnOnce(Layout) -> Result<Box<dyn Backend>, String>,
) -> DeviceResult<()> {
    let ready = ready(mode)?;
    let mut listeners = listeners.into_iter();
    let (mut first, layout) = connect(mode.config(0), listeners.next().unwrap(), &[], None)?;
    let backend = factory(layout).map_err(Error::Backend)?;
    first.write_all(&ready)?;
    first.set_nonblocking(true)?;
    let mut links = vec![first];
    for listener in listeners {
        let (mut link, config) =
            connect(mode.config(links.len()), listener, &links, Some(STARTUP))?;
        if config != layout {
            return Err(Error::Protocol("mismatched device layout"));
        }
        link.write_all(&ready)?;
        link.set_nonblocking(true)?;
        links.push(link);
    }
    for link in &links {
        link.set_nonblocking(false)?;
    }
    let peer = peer
        .map(|cfg| Peer::open(cfg, &links[mode.lanes().len()..], &*backend, STARTUP))
        .transpose()?;
    run(&links, |index, link, stopped| {
        if let Some(lane) = mode.lanes().get(index) {
            return lane.run(BufReader::new(link), link, layout, &*backend, stopped);
        }
        let peer = peer
            .as_ref()
            .ok_or(Error::Protocol("unexpected device lane"))?;
        peer.run(index - mode.lanes().len(), link, &*backend, stopped, |_| {
            Ok(None)
        })
    })
}

pub(super) fn run(
    links: &[TcpStream],
    process: impl Fn(usize, &TcpStream, &AtomicBool) -> DeviceResult<()> + Sync,
) -> DeviceResult<()> {
    let stopped = &AtomicBool::new(false);
    let stop = || {
        let first = !stopped.swap(true, Ordering::AcqRel);
        if first {
            for link in links {
                let _ = link.shutdown(Shutdown::Both);
            }
        }
        first
    };
    thread::scope(|scope| {
        let mut threads = Vec::new();
        let process = &process;
        for (index, link) in links.iter().enumerate() {
            let worker = move || {
                let result = guarded(|| process(index, link, stopped));
                // Interrupt sibling reads/writes *before* waiting for their
                // threads. Never turn a shutdown into a backend success.
                if stop() || !matches!(result, Err(Error::Io(_))) {
                    return result;
                }
                Ok(())
            };
            if links.len() == 1 {
                return worker();
            }
            match thread::Builder::new().spawn_scoped(scope, worker) {
                Ok(handle) => threads.push(handle),
                Err(err) => {
                    stop();
                    return Err(err.into());
                }
            }
        }
        // A sibling's clean EOF must not hide a partially read frame.
        // Prefer an actual backend fault over truncation caused by shutdown.
        let mut outcome = Ok(());
        for handle in threads {
            let result = handle.join().map_err(|_| Error::Panicked)?;
            if outcome.is_ok() || matches!(result, Err(Error::Backend(_) | Error::Panicked)) {
                outcome = result;
            }
        }
        outcome
    })
}

#[cfg(test)]
mod tests;
