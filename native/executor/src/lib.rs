//! Single-use native device process. The checked host owns request policy.
#[cfg(feature = "native-gpu")]
mod bridge;
#[cfg(feature = "native-gpu")]
mod forward;
#[cfg(any(feature = "native-gpu", test))]
mod pack;
mod rank;
#[cfg(feature = "native-gpu")]
mod session;

use sgl_device::{Backend, Layout, Mock, Mode};
use std::{collections::BTreeMap, net::SocketAddr};

const USAGE: &str =
    "usage: sgl-executor --model mock|DIRECTORY [--backend native] [--mode compute|pipeline|tier|spec|pd|peer|prefill|decode] [--port PORT]
    sgl-executor --mode tp --port PORT --rank-port PORT --model mock|hybrid-slice
    sgl-executor --probe fp8|linear|experts|packed
    peer and prefill (trusted private network): --peer-listen IP:PORT [--peer HOSTPORT=IP:PORT]...
    prefill also requires --decode-port TRANSFER_PORT";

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
}

enum Worker {
    Local(Mode),
    Pipeline,
    Decode,
    Peer(SocketAddr, BTreeMap<u16, SocketAddr>, Option<u16>),
}

impl Worker {
    fn parse(name: &str, peers: Peers, decode: Option<u16>) -> Result<Self, String> {
        let Peers { listen, donors } = peers;
        match (name, listen, decode) {
            ("peer", Some(addr), None) | ("prefill", Some(addr), Some(1..)) => {
                Ok(Self::Peer(addr, donors, decode))
            }
            (_, None, None) if donors.is_empty() => match name {
                "compute" => Ok(Self::Local(Mode::Compute)),
                "pipeline" => Ok(Self::Pipeline),
                "tier" => Ok(Self::Local(Mode::Tier)),
                "spec" => Ok(Self::Local(Mode::Spec)),
                "pd" => Ok(Self::Local(Mode::Pd)),
                "decode" => Ok(Self::Decode),
                _ => Err(USAGE.into()),
            },
            _ => Err(USAGE.into()),
        }
    }

    #[cfg(any(feature = "native-gpu", test))]
    fn mode(&self) -> Mode {
        match self {
            Self::Local(mode) => *mode,
            Self::Pipeline => Mode::Compute,
            Self::Decode | Self::Peer(..) => Mode::Tier,
        }
    }

    fn serve(
        self,
        port: u16,
        factory: impl FnOnce(Layout) -> Result<Box<dyn Backend>, String>,
    ) -> Result<(), String> {
        match self {
            Self::Local(mode) => sgl_device::serve(mode, port, factory),
            Self::Pipeline => sgl_device::serve_pipeline(port, factory),
            Self::Decode => sgl_device::serve_decode(port, factory),
            Self::Peer(listen, donors, None) => {
                sgl_device::serve_peer(port, listen, donors, factory)
            }
            Self::Peer(listen, donors, Some(decode)) => {
                sgl_device::serve_prefill(port, decode, listen, donors, factory)
            }
        }
    }
}

fn abort_on_panic() {
    // A panic can interrupt submission before the fence. Never unwind
    // past the owners of buffers still reachable from another stream.
    let report = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        report(info);
        std::process::abort();
    }));
}

pub fn run(mut args: impl Iterator<Item = String>) -> Result<(), String> {
    let mut mode = None;
    let mut port = 0;
    let mut rank_port = None;
    let mut model = None;
    let mut native = false;
    let mut decode = None;
    let mut peers = Peers::default();
    while let Some(flag) = args.next() {
        let value = args.next().ok_or(USAGE)?;
        match flag.as_str() {
            "--model" if !value.is_empty() && model.is_none() => model = Some(value),
            "--backend" if !native && value == "native" => native = true,
            #[cfg(feature = "native-gpu")]
            "--probe"
                if model.is_none()
                    && mode.is_none()
                    && port == 0
                    && rank_port.is_none()
                    && !native
                    && decode.is_none()
                    && peers.listen.is_none()
                    && peers.donors.is_empty()
                    && args.next().is_none() =>
            {
                abort_on_panic();
                return match value.as_str() {
                    "fp8" => forward::fp8::probe(),
                    "experts" => forward::experts::probe(),
                    "packed" => forward::packed::probe(),
                    "linear" => forward::linear::probe(),
                    _ => Err(USAGE.into()),
                };
            }
            "--rank-port" if rank_port.is_none() => {
                rank_port = Some(value.parse().map_err(|_| USAGE)?)
            }
            "--port" => port = value.parse().map_err(|_| USAGE)?,
            "--peer-listen" if peers.listen.is_none() => peers.listen = Some(address(&value)?),
            "--peer" => peers.add(&value)?,
            "--mode" if mode.is_none() => mode = Some(value),
            "--decode-port" if decode.is_none() => decode = Some(value.parse().map_err(|_| USAGE)?),
            _ => return Err(USAGE.into()),
        }
    }
    if mode.as_deref() == Some("tp") {
        if peers.listen.is_some() || !peers.donors.is_empty() || decode.is_some() || native {
            return Err(USAGE.into());
        }
        let model = model.ok_or(USAGE)?;
        if model != "mock" {
            abort_on_panic();
        }
        return rank::serve(&model, port, rank_port.ok_or(USAGE)?);
    }
    if rank_port.is_some() {
        return Err(USAGE.into());
    }
    let worker = Worker::parse(mode.as_deref().unwrap_or("compute"), peers, decode)?;
    let model = model.ok_or(USAGE)?;
    if model == "mock" {
        if native {
            return Err("native backend requires a model directory".into());
        }
        return worker.serve(port, |layout| Ok(Box::new(Mock::new(layout))));
    }
    #[cfg(not(feature = "native-gpu"))]
    return Err("build with default features to load a model".into());
    #[cfg(feature = "native-gpu")]
    {
        let mode = worker.mode();
        if mode == Mode::Pd && !cfg!(feature = "nixl") {
            return Err("PD requires --features nixl".into());
        }
        abort_on_panic();
        worker.serve(port, |layout| forward::start(&model, mode, layout))
    }
}

#[test]
fn split_roles_require_distinct_options_and_single_device_backends() {
    let peer = || Peers {
        listen: Some(address("127.0.0.1:9012").unwrap()),
        ..Peers::default()
    };
    assert_eq!(
        Worker::parse("decode", Peers::default(), None)
            .unwrap()
            .mode(),
        Mode::Tier
    );
    assert_eq!(
        Worker::parse("prefill", peer(), Some(100)).unwrap().mode(),
        Mode::Tier
    );
    assert!(Worker::parse("prefill", peer(), None).is_err());
    assert!(Worker::parse("prefill", peer(), Some(0)).is_err());
    assert!(Worker::parse("prefill", Peers::default(), Some(100)).is_err());
    assert!(Worker::parse("decode", peer(), None).is_err());
    assert!(Worker::parse("peer", peer(), Some(100)).is_err());
    assert!(Worker::parse("pd", Peers::default(), Some(100)).is_err());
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
