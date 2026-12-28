//! Two single-GPU executors and one trusted scheduler. Only the prefill
//! process accepts transfer grants. Decode uses the same physical slot IDs.
//! Each worker has its own host tier. The scheduler excludes conflicting
//! accesses across forward, transfer and tier lanes until their receipts.
//! The launcher must select identical weights and KV layouts on both.
mod transfer;

use crate::{
    Backend, DeviceResult, Layout, Mode, STANDARD,
    peer::{Peer, PeerConfig},
    server::{self, STARTUP},
    wire::{Config, Lane},
};
use std::{
    collections::BTreeMap,
    io::{BufReader, Write},
    net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream},
    time::Duration,
};
use transfer::{Channel, Session};

const LOAD: Duration = Duration::from_secs(480);
const PREFILL: [Lane; 5] = [
    Lane::Forward(0),
    Lane::Copy(0),
    Lane::Copy(1),
    Lane::Tier { restore: false },
    Lane::Tier { restore: true },
];
const DECODE_INDEX: usize = PREFILL.len() + 2;

/// Print decode forward, private transfer, decode spill and decode restore.
pub fn serve_decode(
    port: u16,
    factory: impl FnOnce(Layout) -> Result<Box<dyn Backend>, String>,
) -> Result<(), String> {
    server::guarded(|| {
        let mut listeners = server::bind_ports(port, Mode::Tier.lanes().len() + 1)?;
        server::announce(&listeners)?;
        let transfer = server::accept(listeners.remove(1), &[], Some(LOAD))?;
        start(listeners, transfer, None, factory)
    })
    .map_err(|err| err.to_string())
}

/// Print the seven scheduler ports in order: prefill, push, pull, spill,
/// restore, peer import, peer export. Peer exchange requires a private network.
pub fn serve_prefill(
    port: u16,
    decode_port: u16,
    listen: SocketAddr,
    donors: BTreeMap<u16, SocketAddr>,
    factory: impl FnOnce(Layout) -> Result<Box<dyn Backend>, String>,
) -> Result<(), String> {
    let listener = TcpListener::bind(listen).map_err(|e| format!("peer listen: {e}"))?;
    let peer = PeerConfig { listener, donors };
    server::guarded(|| {
        let listeners = server::bind_ports(port, DECODE_INDEX)?;
        let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, decode_port));
        let transfer = TcpStream::connect_timeout(&addr, STARTUP)?;
        server::announce(&listeners)?;
        start(listeners, transfer, Some(peer), factory)
    })
    .map_err(|err| err.to_string())
}

fn start(
    listeners: Vec<TcpListener>,
    transfer: TcpStream,
    peer: Option<PeerConfig>,
    factory: impl FnOnce(Layout) -> Result<Box<dyn Backend>, String>,
) -> DeviceResult<()> {
    // Both workers can load in parallel. Neither waits for a later host
    // config to complete the handshake on an earlier lane.
    let backend = factory(STANDARD).map_err(crate::Error::Backend)?;
    let backend = &*backend;
    let decode = peer.is_none();
    let session = Session::open(&transfer, backend, decode)?;
    transfer.set_nonblocking(true)?;
    let mut links = vec![transfer];
    for (i, listener) in listeners.into_iter().enumerate() {
        let index = if decode { DECODE_INDEX + i } else { i };
        let config = Config {
            magic: 0x53500201 + index as u32,
            mode: Mode::Tier,
        };
        let timeout = if i == 0 { LOAD } else { STARTUP };
        let (mut link, _) = server::connect(config, listener, &links, Some(timeout))?;
        link.write_all(&session.ready)?;
        link.set_nonblocking(true)?;
        links.push(link);
    }
    for link in &links {
        link.set_nonblocking(false)?;
    }
    let Some(config) = peer else {
        return server::run(&links, |i, link, stopped| {
            if i == 0 {
                return session.receive(link, backend, stopped);
            }
            Mode::Tier.lanes()[i - 1].run(BufReader::new(link), link, STANDARD, backend, stopped)
        });
    };
    let peer = Peer::open(config, &links[1 + PREFILL.len()..], backend, STARTUP)?;
    let channel = Channel::new(&links[0], session);
    server::run(&links, |i, link, stopped| {
        if i == 0 {
            return channel.watch(stopped);
        }
        let Some(lane) = PREFILL.get(i - 1) else {
            return peer.run(i - 1 - PREFILL.len(), link, backend, stopped, |slot| {
                channel.export(slot)
            });
        };
        lane.run_with_copy(
            BufReader::new(link),
            link,
            STANDARD,
            backend,
            stopped,
            |source, spans| channel.copy(backend, source, spans),
        )
    })
}

#[cfg(test)]
mod tests;
