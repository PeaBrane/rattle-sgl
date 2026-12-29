//! SGL3 uses the same single-host lifetime and ordered replies as SGL2.
//! The host still excludes conflicting work across outstanding batches.
use crate::{
    Backend, DeviceResult, Error, Layout, Mode, Pending, Row, server,
    wire::{self, Config},
};
use std::{
    io::{BufRead, BufReader, Write},
    net::{Shutdown, TcpListener, TcpStream},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc::{self, Receiver, SyncSender},
    },
    thread,
};

/// Opt into pipelined compute. The host supplies a graph bucket after the
/// batch count, and one physical slot per input token after each row.
pub fn serve_pipeline(
    port: u16,
    factory: impl FnOnce(Layout) -> Result<Box<dyn Backend>, String>,
) -> Result<(), String> {
    server::guarded(|| {
        let mut listeners = server::bind_ports(port, 1)?;
        server::announce(&listeners)?;
        start(listeners.remove(0), factory)
    })
    .map_err(|err| err.to_string())
}

pub(super) fn start(
    listener: TcpListener,
    factory: impl FnOnce(Layout) -> Result<Box<dyn Backend>, String>,
) -> DeviceResult<()> {
    let config = Config {
        mode: Mode::Compute,
        magic: 0x53474c33,
    };
    let (mut link, layout) = server::connect(config, listener, &[], None)?;
    let backend = factory(layout).map_err(Error::Backend)?;
    link.write_all(&server::ready(Mode::Compute)?)?;
    let pipe = &Pipeline {
        link,
        layout,
        backend: &*backend,
        failed: AtomicBool::new(false),
        fenced: AtomicU64::new(0),
    };
    // A rendezvous allows one batch at the fence and one being submitted.
    // The sender cannot read a third frame until the first reply is done.
    let (tx, rx) = mpsc::sync_channel(0);
    thread::scope(|scope| {
        let reply = thread::Builder::new().spawn_scoped(scope, move || pipe.reply(rx))?;
        let submitted = server::guarded(|| pipe.submit(tx));
        if submitted.is_err() {
            pipe.abort();
        }
        let replied = reply.join().map_err(|_| Error::Panicked)?;
        // Shutdown of the other half can produce a secondary I/O error.
        match replied {
            Ok(()) => {
                let (submissions, peak) = submitted?;
                let fences = pipe.fenced.load(Ordering::Relaxed);
                eprintln!("pipeline submissions={submissions} fences={fences} peak_pending={peak}");
                Ok(())
            }
            Err(Error::Io(_)) if submitted.is_err() => submitted.map(drop),
            err => err,
        }
    })
}

struct Batch {
    rows: Vec<Row>,
    pending: Box<dyn Pending>,
}

struct Pipeline<'a> {
    link: TcpStream,
    layout: Layout,
    backend: &'a dyn Backend,
    failed: AtomicBool,
    fenced: AtomicU64,
}

impl Pipeline<'_> {
    fn abort(&self) {
        self.failed.store(true, Ordering::Release);
        let _ = self.link.shutdown(Shutdown::Both);
    }

    fn submit(&self, tx: SyncSender<Batch>) -> DeviceResult<(u64, u64)> {
        let mut reader = BufReader::new(&self.link);
        let mut submissions = 0;
        let mut peak = 0;
        while !self.failed.load(Ordering::Acquire) && !reader.fill_buf()?.is_empty() {
            let frame = wire::read_dispatch(&mut reader, self.layout)?;
            if self.failed.load(Ordering::Acquire) {
                break;
            }
            let pending = self
                .backend
                .submit_forward(&frame)
                .map_err(Error::Backend)?;
            // Measure outstanding host receipts. This does not measure
            // concurrent GPU kernels on the single execution stream.
            submissions += 1;
            peak = peak.max(submissions - self.fenced.load(Ordering::Relaxed));
            let batch = Batch {
                rows: frame.rows,
                pending,
            };
            if let Err(e) = tx.send(batch) {
                e.0.pending.wait().map_err(Error::Backend)?;
                return Err(Error::Panicked);
            }
        }
        Ok((submissions, peak))
    }

    fn reply(&self, rx: Receiver<Batch>) -> DeviceResult<()> {
        let mut status = Ok(());
        let mut out = Vec::with_capacity(self.layout.limit * 24);
        for batch in rx {
            // Keep receiving and fencing even after failure. A second
            // submission can already own live staging at the rendezvous.
            let result = server::guarded(|| {
                let tokens = batch.pending.wait().map_err(Error::Backend)?;
                self.fenced.fetch_add(1, Ordering::Relaxed);
                if self.failed.load(Ordering::Acquire) {
                    return Ok(());
                }
                out.clear();
                wire::forward_reply(&mut out, self.backend, &batch.rows, tokens)?;
                (&self.link).write_all(&out)?;
                Ok(())
            });
            if result.is_err() && status.is_ok() {
                self.abort();
                status = result;
            }
        }
        status
    }
}
