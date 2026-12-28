//! One ordered, private loopback connection. A frame is the incarnation,
//! sequence, operation, range count, payload size and (slot, count) pairs.
//! Operations 0 and 1 copy GPU slots. A host export names one D CPU page
//! and replies with a hit word, the page on hit, then the descriptor.
//! The source sends the bytes. Decode echoes the entire descriptor only
//! after fencing its access. Any failed frame poisons the whole batch.
use super::LOAD;
use crate::{
    Backend, CPU_PAGES, DeviceResult, Error,
    Error::Protocol,
    Mode, STANDARD, server,
    wire::{exact, id, word},
};
use std::{
    io::{self, Read, Write},
    net::TcpStream,
    sync::{
        Mutex, MutexGuard,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::Duration,
};

const IO: Duration = Duration::from_secs(120);
const MAX_BYTES: usize = 64 << 20;
const HOST_EXPORT: u32 = 2;
type Span = (usize, usize);

pub(super) struct Session {
    pub ready: [u8; 20],
    slot_bytes: usize,
    max_ranges: usize,
}

impl Session {
    pub fn open(mut link: &TcpStream, backend: &dyn Backend, decode: bool) -> DeviceResult<Self> {
        let format = backend.peer_format();
        let bytes = backend.peer_size();
        if format == 0 || !(1..=MAX_BYTES).contains(&bytes) || !bytes.is_multiple_of(STANDARD.width)
        {
            return Err(Protocol("unsupported split KV format"));
        }
        let fields = [
            u64::from_le_bytes(*b"SPKV0002"),
            format,
            bytes as u64,
            STANDARD.pages as u64,
            STANDARD.width as u64,
            STANDARD.limit as u64,
            CPU_PAGES as u64,
        ];
        link.set_nonblocking(false)?;
        link.set_nodelay(true)?;
        link.set_read_timeout(Some(LOAD))?;
        link.set_write_timeout(Some(IO))?;
        let hello: Vec<_> = fields.into_iter().flat_map(u64::to_le_bytes).collect();
        link.write_all(&hello)?;
        expect(&mut link, &hello)?;
        let ready = if decode {
            let packet = server::ready(Mode::Tier)?;
            link.write_all(&packet)?;
            expect(&mut link, &packet)?;
            packet.try_into().unwrap()
        } else {
            let packet = exact::<20>(&mut link)?;
            if &packet[..4] != b"RDY3" || packet[4..] == [0; 16] {
                return Err(Protocol("invalid split incarnation"));
            }
            link.write_all(&packet)?;
            packet
        };
        link.set_read_timeout((!decode).then_some(IO))?;
        Ok(Self {
            ready,
            slot_bytes: bytes / STANDARD.width,
            max_ranges: STANDARD.pages.min(MAX_BYTES / bytes),
        })
    }

    fn size(&self, spans: &[Span]) -> DeviceResult<usize> {
        let mut seen = [false; STANDARD.pages];
        let mut slots = 0;
        for &(slot, count) in spans {
            let page = slot / STANDARD.width;
            if page >= STANDARD.pages
                || seen[page]
                || count == 0
                || count > STANDARD.width - slot % STANDARD.width
            {
                return Err(Protocol("invalid split KV range"));
            }
            seen[page] = true;
            slots += count;
        }
        Ok(slots * self.slot_bytes)
    }

    fn descriptor(&self, seq: u64, op: u32, spans: &[Span], size: usize) -> Vec<u8> {
        let mut frame = self.ready.to_vec();
        frame.extend(seq.to_le_bytes());
        frame.extend(op.to_le_bytes());
        frame.extend((spans.len() as u32).to_le_bytes());
        frame.extend((size as u64).to_le_bytes());
        for &(slot, count) in spans {
            frame.extend((slot as u32).to_le_bytes());
            frame.extend((count as u32).to_le_bytes());
        }
        frame
    }

    pub fn receive(
        &self,
        link: &TcpStream,
        backend: &dyn Backend,
        stopped: &AtomicBool,
    ) -> DeviceResult<()> {
        let mut seq = 1;
        // Idle sessions have no deadline. Distinguish EOF between frames
        // from truncation of a command, including its first byte.
        while !stopped.load(Ordering::Acquire) && link.peek(&mut [0])? != 0 {
            link.set_read_timeout(Some(IO))?;
            let (mut input, mut output) = (link, link);
            self.respond(&mut input, &mut output, backend, seq)?;
            seq = seq
                .checked_add(1)
                .ok_or(Protocol("split sequence exhausted"))?;
            link.set_read_timeout(None)?;
        }
        Ok(())
    }

    fn respond(
        &self,
        r: &mut impl Read,
        w: &mut impl Write,
        backend: &dyn Backend,
        seq: u64,
    ) -> DeviceResult<()> {
        if exact::<20>(r)? != self.ready || id(r)? != seq {
            return Err(Protocol("stale split transfer"));
        }
        let op = word(r)?;
        let n = word(r)? as usize;
        if op > HOST_EXPORT || !(1..=self.max_ranges).contains(&n) {
            return Err(Protocol("invalid split transfer"));
        }
        let declared = id(r)?;
        let mut spans = Vec::with_capacity(n);
        for _ in 0..n {
            spans.push((word(r)? as usize, word(r)? as usize));
        }
        let size = if op == HOST_EXPORT {
            if n != 1 || spans[0].0 >= CPU_PAGES || spans[0].1 != 1 {
                return Err(Protocol("invalid split host page"));
            }
            self.slot_bytes * STANDARD.width
        } else {
            self.size(&spans)?
        };
        if declared != size as u64 {
            return Err(Protocol("invalid split payload length"));
        }
        if op == HOST_EXPORT {
            let page = backend
                .peer_export(spans[0].0)
                .ok()
                .filter(|p| p.len() == size);
            w.write_all(&u32::from(page.is_some()).to_le_bytes())?;
            if let Some(page) = page {
                w.write_all(&page)?;
            }
        } else if op == 0 {
            let bytes = payload(r, size)?;
            backend.write_kv(&spans, &bytes).map_err(Error::Backend)?;
        } else {
            w.write_all(&snapshot(backend, &spans, size)?)?;
        }
        w.write_all(&self.descriptor(seq, op, &spans, size))?;
        Ok(())
    }
}

fn payload(r: &mut impl Read, size: usize) -> DeviceResult<Vec<u8>> {
    let mut bytes = vec![0; size];
    match r.read_exact(&mut bytes) {
        Ok(()) => Ok(bytes),
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => {
            Err(Protocol("truncated split frame"))
        }
        Err(e) => Err(e.into()),
    }
}

fn expect(r: &mut impl Read, expected: &[u8]) -> DeviceResult<()> {
    if payload(r, expected.len())? != expected {
        return Err(Protocol("mismatched split frame"));
    }
    Ok(())
}

fn snapshot(backend: &dyn Backend, spans: &[Span], size: usize) -> DeviceResult<Vec<u8>> {
    let bytes = backend.read_kv(spans).map_err(Error::Backend)?;
    if bytes.len() != size {
        return Err(Protocol("invalid split snapshot length"));
    }
    Ok(bytes)
}

pub(super) struct Channel<'a> {
    link: &'a TcpStream,
    session: Session,
    next: Mutex<Option<u64>>,
}

impl<'a> Channel<'a> {
    pub fn new(link: &'a TcpStream, session: Session) -> Self {
        Self {
            link,
            session,
            next: Mutex::new(Some(1)),
        }
    }

    fn begin(&self) -> DeviceResult<(MutexGuard<'_, Option<u64>>, u64)> {
        let mut lock = self.next.lock().map_err(|_| Error::Panicked)?;
        // Restore the sequence only after the entire grant has completed.
        // A waiting sibling must never reuse a partially consumed stream.
        let seq = lock.take().ok_or(Protocol("failed split channel"))?;
        Ok((lock, seq))
    }

    pub fn export(&self, slot: usize) -> DeviceResult<Option<Vec<u8>>> {
        let (mut lock, seq) = self.begin()?;
        if slot >= CPU_PAGES {
            return Err(Protocol("invalid split export grant"));
        }
        let size = self.session.slot_bytes * STANDARD.width;
        let frame = self
            .session
            .descriptor(seq, HOST_EXPORT, &[(slot, 1)], size);
        let mut link = self.link;
        link.write_all(&frame)?;
        let page = match word(&mut link)? {
            0 => None,
            1 => Some(payload(&mut link, size)?),
            _ => return Err(Protocol("invalid split export status")),
        };
        expect(&mut link, &frame)?;
        *lock = Some(
            seq.checked_add(1)
                .ok_or(Protocol("split sequence exhausted"))?,
        );
        Ok(page)
    }

    pub fn copy(&self, backend: &dyn Backend, source: usize, spans: &[Span]) -> DeviceResult<()> {
        let (mut lock, mut seq) = self.begin()?;
        if source > 1 || spans.is_empty() {
            return Err(Protocol("invalid split grant"));
        }
        let mut link = self.link;
        for chunk in spans.chunks(self.session.max_ranges) {
            let size = self.session.size(chunk)?;
            let frame = self.session.descriptor(seq, source as u32, chunk, size);
            link.write_all(&frame)?;
            if source == 0 {
                link.write_all(&snapshot(backend, chunk, size)?)?;
                expect(&mut link, &frame)?;
            } else {
                let bytes = payload(&mut link, size)?;
                expect(&mut link, &frame)?;
                backend.write_kv(chunk, &bytes).map_err(Error::Backend)?;
            }
            seq = seq
                .checked_add(1)
                .ok_or(Protocol("split sequence exhausted"))?;
        }
        *lock = Some(seq);
        Ok(())
    }

    pub fn watch(&self, stopped: &AtomicBool) -> DeviceResult<()> {
        // Detect idle decode loss without ever racing a transfer read.
        while !stopped.load(Ordering::Acquire) {
            if let Ok(_guard) = self.next.try_lock() {
                self.link.set_nonblocking(true)?;
                let state = self.link.peek(&mut [0]);
                self.link.set_nonblocking(false)?;
                match state {
                    Ok(0) => break,
                    Ok(_) => return Err(Protocol("unsolicited split response")),
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
                    Err(e) => return Err(e.into()),
                }
            }
            thread::sleep(Duration::from_millis(10));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
