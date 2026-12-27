//! A single-use device process. No request policy lives in the model plugin.
#[cfg(feature = "gpu")]
mod gpu;
#[cfg(any(feature = "gpu", test))]
mod pack;

use sgl_device::{Backend, Layout, Mock, Mode};
use std::{collections::BTreeMap, net::SocketAddr, process::ExitCode};

const USAGE: &str =
    "usage: sgl-executor --model mock|DIRECTORY [--mode compute|tier|spec|pd|peer] [--port PORT]
    peer mode only (trusted private network): --peer-listen IP:PORT [--peer HOSTPORT=IP:PORT]...";

fn address(value: &str) -> Result<SocketAddr, String> {
    value
        .parse::<SocketAddr>()
        .ok()
        .filter(|a| a.port() != 0)
        .ok_or_else(|| USAGE.into())
}

#[derive(Default)]
struct Peers {
    listen: Option<SocketAddr>,
    donors: BTreeMap<u16, SocketAddr>,
}

impl Peers {
    fn add(&mut self, value: &str) -> Result<(), String> {
        let (key, addr) = value.split_once('=').ok_or(USAGE)?;
        let port = key.parse::<u16>().map_err(|_| USAGE)?;
        if port == 0 || self.donors.contains_key(&port) {
            return Err("invalid or duplicate peer worker port".into());
        }
        self.donors.insert(port, address(addr)?);
        Ok(())
    }

    fn serve(
        self,
        mode: Mode,
        port: u16,
        factory: impl FnOnce(Layout) -> Result<Box<dyn Backend>, String>,
    ) -> Result<(), String> {
        match self.listen {
            Some(listen) => sgl_device::serve_peer(port, listen, self.donors, factory),
            None => sgl_device::serve(mode, port, factory),
        }
    }
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut mode = Mode::Compute;
    let mut port = 0;
    let mut model = None;
    let mut peer_mode = false;
    let mut peers = Peers::default();
    while let Some(flag) = args.next() {
        let value = args.next().ok_or(USAGE)?;
        match flag.as_str() {
            "--model" if !value.is_empty() => model = Some(value),
            "--port" => port = value.parse().map_err(|_| USAGE)?,
            "--peer-listen" if peers.listen.is_none() => peers.listen = Some(address(&value)?),
            "--peer" => peers.add(&value)?,
            "--mode" => {
                peer_mode = value == "peer";
                mode = match value.as_str() {
                    "compute" => Mode::Compute,
                    "tier" | "peer" => Mode::Tier,
                    "spec" => Mode::Spec,
                    "pd" => Mode::Pd,
                    _ => return Err(USAGE.into()),
                }
            }
            _ => return Err(USAGE.into()),
        }
    }
    if peer_mode != peers.listen.is_some() || (!peer_mode && !peers.donors.is_empty()) {
        return Err(USAGE.into());
    }
    let model = model.ok_or(USAGE)?;
    if model == "mock" {
        return peers.serve(mode, port, |layout| Ok(Box::new(Mock::new(layout))));
    }
    #[cfg(not(feature = "gpu"))]
    return Err("build with --features gpu to load a model".into());
    #[cfg(feature = "gpu")]
    {
        #[cfg(not(feature = "nixl"))]
        if mode == Mode::Pd {
            return Err("PD requires --features nixl".into());
        }
        peers.serve(mode, port, |layout| {
            // A panic can interrupt the plugin between submission and its
            // fence. No unwinding may release live buffers on another lane.
            let report = std::panic::take_hook();
            std::panic::set_hook(Box::new(move |info| {
                report(info);
                std::process::abort();
            }));
            gpu::start(&model, mode, layout)
        })
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(reason) => {
            eprintln!("sgl-executor: {reason}");
            ExitCode::FAILURE
        }
    }
}

#[test]
fn peer_allowlist_requires_unique_worker_ports_and_literal_addresses() {
    let mut peers = Peers::default();
    peers.add("8080=127.0.0.1:9000").unwrap();
    peers.add("8081=[::1]:9001").unwrap();
    for bad in [
        "8080=127.0.0.1:9001",
        "65536=127.0.0.1:9000",
        "0=[::1]:123",
        "8082=localhost:9999",
        "8082=127.0.0.1:0",
        "8082",
    ] {
        assert!(peers.add(bad).is_err(), "{bad}");
    }
    assert_eq!(peers.donors[&8080].port(), 9000);
}
