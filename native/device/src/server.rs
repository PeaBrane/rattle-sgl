use crate::{Backend, DeviceResult, Error, Layout, Mode};
use std::{
    fs::File,
    io::{self, BufReader, Read, Write},
    net::{Ipv4Addr, Shutdown, TcpListener, TcpStream},
    panic::{AssertUnwindSafe, catch_unwind},
    sync::atomic::{AtomicBool, Ordering},
    thread,
    time::{Duration, Instant},
};

const STARTUP: Duration = Duration::from_secs(30);

fn ready(mode: Mode) -> DeviceResult<Vec<u8>> {
    Ok(match mode {
        Mode::Compute => b"RDY2".to_vec(),
        Mode::Spec => b"SPC1".to_vec(),
        Mode::Tier | Mode::Pd => {
            // A mix-up detector shared by all lanes, not authentication.
            let mut packet = [0; 20];
            packet[..4].copy_from_slice(b"RDY3");
            File::open("/dev/urandom")?.read_exact(&mut packet[4..])?;
            packet[10] = (packet[10] & 0x0f) | 0x40;
            packet[12] = (packet[12] & 0x3f) | 0x80;
            packet.to_vec()
        }
    })
}

fn guarded<T>(f: impl FnOnce() -> DeviceResult<T>) -> DeviceResult<T> {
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
    guarded(|| {
        let listeners = bind(mode, port)?;
        {
            let mut stdout = io::stdout().lock();
            write!(stdout, "DEVICE")?;
            for listener in &listeners {
                write!(stdout, " {}", listener.local_addr()?.port())?;
            }
            writeln!(stdout)?;
            stdout.flush()?;
        }
        start(mode, listeners, factory)
    })
    .map_err(|err| err.to_string())
}

fn bind(mode: Mode, port: u16) -> io::Result<Vec<TcpListener>> {
    (0..mode.lanes().len())
        .map(|i| TcpListener::bind((Ipv4Addr::LOCALHOST, if i == 0 { port } else { 0 })))
        .collect()
}

// Check established links during both accept and partial config reads.
// Only startup polls. The first listener can wait indefinitely for a host.
fn wait_for_lane(peers: &[TcpStream], start: Instant) -> DeviceResult<()> {
    for peer in peers {
        match peer.peek(&mut [0]) {
            Ok(0) => return Err(Error::Protocol("lane closed during startup")),
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
            Err(e) => return Err(e.into()),
        }
    }
    if start.elapsed() >= STARTUP {
        return Err(Error::Protocol("timed out waiting for lane"));
    }
    thread::sleep(Duration::from_millis(2));
    Ok(())
}

fn connect(
    mode: Mode,
    listener: TcpListener,
    peers: &[TcpStream],
) -> DeviceResult<(TcpStream, Layout)> {
    listener.set_nonblocking(!peers.is_empty())?;
    let start = Instant::now();
    let mut link = loop {
        match listener.accept() {
            Ok((link, _)) => break link,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => wait_for_lane(peers, start)?,
            Err(e) => return Err(e.into()),
        }
    };
    link.set_nodelay(true)?;
    link.set_nonblocking(true)?;
    let start = Instant::now();
    let mut config = [0; 20];
    let n = if mode == Mode::Tier { 20 } else { 16 };
    let mut got = 0;
    while got < n {
        match link.read(&mut config[got..n]) {
            Ok(0) => return Err(Error::Protocol("truncated lane config")),
            Ok(size) => got += size,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => wait_for_lane(peers, start)?,
            Err(e) => return Err(e.into()),
        }
    }
    let layout = mode.config(peers.len(), &mut &config[..n])?;
    link.set_nonblocking(false)?;
    link.set_write_timeout(Some(STARTUP))?;
    Ok((link, layout))
}

fn start(
    mode: Mode,
    listeners: Vec<TcpListener>,
    factory: impl FnOnce(Layout) -> Result<Box<dyn Backend>, String>,
) -> DeviceResult<()> {
    let ready = ready(mode)?;
    let mut listeners = listeners.into_iter();
    let (mut first, layout) = connect(mode, listeners.next().unwrap(), &[])?;
    let backend = factory(layout).map_err(Error::Backend)?;
    first.write_all(&ready)?;
    first.set_nonblocking(true)?;
    let mut links = vec![first];
    for listener in listeners {
        let (mut link, config) = connect(mode, listener, &links)?;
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
    run(mode, layout, &links, &*backend)
}

fn run(mode: Mode, layout: Layout, links: &[TcpStream], backend: &dyn Backend) -> DeviceResult<()> {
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
        for (&lane, link) in mode.lanes().iter().zip(links) {
            let worker = move || {
                let result =
                    guarded(|| lane.run(BufReader::new(link), link, layout, backend, stopped));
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
