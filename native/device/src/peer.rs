//! One short-lived TCP connection per host-page pull. Trusted peers only.
//! Request = LE u64 [magic, donor epoch, model domain, encoding, page bytes,
//! page width, token count] + LE u32 exact prefix + FIN. A hit echoes the
//! entire request, then one full host page and FIN. Everything else misses.
//! Neither the source nor destination slot is a peer-supplied address.
use crate::{Backend, CPU_PAGES, DeviceResult, Error::Protocol, STANDARD, VOCAB, wire::id};
use std::{
    collections::BTreeMap,
    io::{self, BufRead, BufReader, Read, Write},
    net::{Shutdown, SocketAddr, TcpListener, TcpStream},
    sync::atomic::{AtomicBool, Ordering},
    thread,
    time::{Duration, Instant},
};

const MAGIC: u64 = u64::from_le_bytes(*b"HKVPULL1");
const TIMEOUT: Duration = Duration::from_secs(1);
const MAX_PREFIX: u64 = 1008;
const KEY_OFFSET: usize = 6 * 8; // Strip metadata, retain count and tokens.

pub(super) struct PeerConfig {
    pub listener: TcpListener,
    pub donors: BTreeMap<u16, SocketAddr>,
}

pub(super) struct Peer {
    config: PeerConfig,
    epoch: u64,
    domain: u64,
    format: u64,
    bytes: usize,
}

fn words<const N: usize>(input: &mut impl Read) -> DeviceResult<[u64; N]> {
    let mut fields = [0; N];
    for field in &mut fields {
        *field = id(input)?;
    }
    Ok(fields)
}

fn encode(fields: &[u64]) -> Vec<u8> {
    fields.iter().flat_map(|n| n.to_le_bytes()).collect()
}

fn prefix(input: &mut impl Read, count: u64) -> DeviceResult<Vec<u8>> {
    if !(STANDARD.width as u64..=MAX_PREFIX).contains(&count)
        || !count.is_multiple_of(STANDARD.width as u64)
    {
        return Err(Protocol("invalid peer prefix length"));
    }
    let mut tokens = vec![0; count as usize * 4];
    input.read_exact(&mut tokens)?;
    if tokens
        .as_chunks::<4>()
        .0
        .iter()
        .any(|&t| u32::from_le_bytes(t) >= VOCAB)
    {
        return Err(Protocol("invalid peer token"));
    }
    Ok(tokens)
}

impl Peer {
    pub fn open(
        config: PeerConfig,
        links: &[TcpStream],
        backend: &dyn Backend,
        startup: Duration,
    ) -> DeviceResult<Self> {
        let identify = |mut link: &TcpStream| {
            link.set_read_timeout(Some(startup))?;
            let identity = words::<2>(&mut link)?;
            link.set_read_timeout(None)?;
            Ok::<_, crate::Error>(identity)
        };
        let [epoch, domain] = identify(&links[0])?;
        if epoch == 0 || domain == 0 || identify(&links[1])? != [epoch, domain] {
            return Err(Protocol("invalid peer lane identity"));
        }
        config.listener.set_nonblocking(true)?;
        Ok(Self {
            config,
            epoch,
            domain,
            format: backend.peer_format(),
            bytes: backend.peer_size(),
        })
    }

    pub fn run(
        &self,
        lane: usize,
        link: &TcpStream,
        backend: &dyn Backend,
        stopped: &AtomicBool,
        decode_export: impl Fn(usize) -> DeviceResult<Option<Vec<u8>>>,
    ) -> DeviceResult<()> {
        match lane {
            0 => self.pull(link, backend, stopped),
            1 => self.listen(link, backend, stopped, decode_export),
            _ => Err(Protocol("invalid peer lane")),
        }
    }

    fn header(&self, epoch: u64, count: u64) -> [u64; 7] {
        [
            MAGIC,
            epoch,
            self.domain,
            self.format,
            self.bytes as u64,
            STANDARD.width as u64,
            count,
        ]
    }

    fn pull(
        &self,
        mut link: &TcpStream,
        backend: &dyn Backend,
        stopped: &AtomicBool,
    ) -> DeviceResult<()> {
        let mut input = BufReader::new(link);
        while !stopped.load(Ordering::Acquire) && !input.fill_buf()?.is_empty() {
            let [ticket, generation, slot, port, epoch, count] = words(&mut input)?;
            let tokens = prefix(&mut input, count)?;
            let ok = ticket != 0
                && generation != 0
                && slot < CPU_PAGES as u64
                && self.fetch(port, epoch, &tokens).is_some_and(|page| {
                    !stopped.load(Ordering::Acquire)
                        && backend.peer_import(slot as usize, &page).is_ok()
                });
            link.write_all(&encode(&[ticket, generation, u64::from(ok)]))?;
        }
        Ok(())
    }

    fn fetch(&self, port: u64, epoch: u64, tokens: &[u8]) -> Option<Vec<u8>> {
        let addr = self.config.donors.get(&u16::try_from(port).ok()?)?;
        if epoch == 0 || self.format == 0 || self.bytes == 0 {
            return None;
        }
        let mut request = encode(&self.header(epoch, (tokens.len() / 4) as u64));
        request.extend_from_slice(tokens);
        let deadline = Instant::now() + TIMEOUT;
        let socket = TcpStream::connect_timeout(addr, TIMEOUT).ok()?;
        let mut net = Connection::new(socket, deadline)?;
        net.write_all(&request).ok()?;
        net.socket.shutdown(Shutdown::Write).ok()?;
        let mut echo = vec![0; request.len()];
        net.read_exact(&mut echo).ok()?;
        if echo != request {
            return None;
        }
        // Only the trusted local backend determines the staging size. Require
        // the whole framed response before touching the unpublished CPU slot.
        let mut page = vec![0; self.bytes];
        net.read_exact(&mut page).ok()?;
        net.finished().then_some(page)
    }

    fn listen(
        &self,
        mut link: &TcpStream,
        backend: &dyn Backend,
        stopped: &AtomicBool,
        decode_export: impl Fn(usize) -> DeviceResult<Option<Vec<u8>>>,
    ) -> DeviceResult<()> {
        link.set_nonblocking(true)?;
        while !stopped.load(Ordering::Acquire) {
            // Detect a closed local export lane even when no peers connect.
            match link.peek(&mut [0]) {
                Ok(0) => break,
                Ok(_) => return Err(Protocol("unsolicited export grant")),
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            }
            let socket = match self.config.listener.accept() {
                Ok((socket, _)) => socket,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(2));
                    continue;
                }
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::Interrupted
                            | io::ErrorKind::ConnectionAborted
                            | io::ErrorKind::ConnectionReset
                            | io::ErrorKind::TimedOut
                    ) =>
                {
                    continue;
                }
                Err(e) => return Err(e.into()),
            };
            let Some(mut net) = Connection::new(socket, Instant::now() + TIMEOUT) else {
                continue;
            };
            let Some(request) = self.request(&mut net) else {
                continue;
            };
            if stopped.load(Ordering::Acquire) {
                break;
            }
            // Local scheduler I/O is fail-stop. A peer disconnect or timeout
            // can only spoil its own transfer, never an outstanding local pin.
            link.set_nonblocking(false)?;
            link.write_all(&request[KEY_OFFSET..])?;
            // An idle scheduler may finish draining before reading a new
            // request. EOF inside an actual grant is still a protocol error.
            if link.peek(&mut [0])? == 0 {
                break;
            }
            let [ticket, generation, slot] = words(&mut link)?;
            if [ticket, generation, slot] == [0; 3] {
                link.set_nonblocking(true)?;
                continue;
            }
            // Only a local grant can select D's host tier. A broken split
            // channel cannot certify quiescence, even for a failed export.
            let page = if ticket == 0 || generation == 0 || slot >= (2 * CPU_PAGES) as u64 {
                None
            } else if slot < CPU_PAGES as u64 {
                backend.peer_export(slot as usize).ok()
            } else {
                decode_export(slot as usize - CPU_PAGES)?
            }
            .filter(|p| p.len() == self.bytes);
            link.write_all(&encode(&[ticket, generation, u64::from(page.is_some())]))?;
            link.set_nonblocking(true)?;
            if let Some(page) = page {
                let _ = net.write_all(&request).and_then(|_| net.write_all(&page));
            }
        }
        Ok(())
    }

    fn request(&self, net: &mut Connection) -> Option<Vec<u8>> {
        let header = words::<7>(net).ok()?;
        let count = header[6];
        if self.bytes == 0 || self.format == 0 || header != self.header(self.epoch, count) {
            return None;
        }
        let tokens = prefix(net, count).ok()?;
        let mut request = encode(&header);
        request.extend_from_slice(&tokens);
        net.finished().then_some(request)
    }
}

// Use one absolute deadline for all nonblocking I/O. Changing SO_RCVTIMEO
// after both FINs can fail on macOS while unread payload remains buffered.
struct Connection {
    socket: TcpStream,
    deadline: Instant,
}

impl Connection {
    fn new(socket: TcpStream, deadline: Instant) -> Option<Self> {
        socket.set_nonblocking(true).ok()?;
        Some(Self { socket, deadline })
    }

    fn attempt(
        &mut self,
        mut op: impl FnMut(&mut TcpStream) -> io::Result<usize>,
    ) -> io::Result<usize> {
        loop {
            let left = self.deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(io::ErrorKind::TimedOut.into());
            }
            match op(&mut self.socket) {
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    thread::sleep(left.min(Duration::from_micros(250)));
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                result => return result,
            }
        }
    }

    fn finished(&mut self) -> bool {
        matches!(self.read(&mut [0]), Ok(0)) && Instant::now() < self.deadline
    }
}

impl Read for Connection {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        self.attempt(|socket| socket.read(bytes))
    }
}

impl Write for Connection {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.attempt(|socket| socket.write(bytes))
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
