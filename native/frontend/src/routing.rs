//! Keep the private index pipe synchronized even if a client cancels its lookup.
use crate::cli::{IndexMode, Target};
use crate::client::{Error, Generation, PeerHint};
use anyhow::Result;
use std::fmt::Write;
use std::net::Ipv4Addr;
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{
    AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader,
};
use tokio::net::TcpStream;
use tokio::process::Command;
use tokio::sync::{mpsc, oneshot};
use tokio::time::timeout;
use tokio_util::sync::CancellationToken;

const PAGE_WIDTH: usize = 16;

#[derive(Debug, PartialEq, Eq)]
pub struct Route {
    port: u16,
    id: u64,
    peer: Option<PeerHint>,
}

type Reply = oneshot::Sender<Result<Route, Error>>;
type Query = (String, usize, Reply);

pub enum Hosts {
    Direct(u16),
    Indexed(mpsc::Sender<Query>),
}

impl Hosts {
    pub fn new(target: Target<'_>) -> Result<Self> {
        let (binary, instance, ports, mode) = match target {
            Target::Direct(port) => return Ok(Self::Direct(port)),
            Target::Indexed {
                binary,
                instance,
                ports,
                mode,
            } => (binary, instance, ports, mode),
        };
        let mut child = Command::new(binary)
            .arg(match mode {
                IndexMode::Crtc => "--crtc",
                IndexMode::Peer => "--peer",
                IndexMode::Adaptive => "--adaptive",
            })
            .arg(instance.to_string())
            .arg("250")
            .args(ports.iter().map(u16::to_string))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()?;
        let input = child.stdin.take().unwrap();
        let output = BufReader::new(child.stdout.take().unwrap());
        let (tx, rx) = mpsc::channel(128);
        tokio::spawn(async move {
            pump(rx, input, output, &ports, instance, mode).await;
            let _ = timeout(Duration::from_secs(1), child.wait()).await;
        });
        Ok(Self::Indexed(tx))
    }

    pub async fn ready(&self) -> bool {
        matches!(
            timeout(Duration::from_secs(1), self.probe()).await,
            Ok(Ok(()))
        )
    }

    async fn probe(&self) -> Result<()> {
        let port = match self {
            Self::Direct(port) => *port,
            Self::Indexed(tx) => {
                let (reply, response) = oneshot::channel();
                tx.try_send(("?\n".into(), 0, reply))
                    .map_err(|_| anyhow::anyhow!("index busy"))?;
                response
                    .await?
                    .map_err(|_| anyhow::anyhow!("no route"))?
                    .port
            }
        };
        let mut stream = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).await?;
        stream
            .write_all(b"GET /ready HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .await?;
        let mut response = Vec::new();
        stream.take(128).read_to_end(&mut response).await?;
        anyhow::ensure!(
            response == b"HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n",
            "admission unavailable"
        );
        Ok(())
    }

    pub async fn start(
        &self,
        tokens: &[u32],
        limit: u32,
        cancel: &CancellationToken,
    ) -> Result<Generation, Error> {
        let tx = match self {
            Self::Direct(port) => return Generation::start(*port, tokens, limit).await,
            Self::Indexed(tx) => tx,
        };
        if tokens.is_empty()
            || tokens.len() > 1024
            || tokens.iter().any(|&t| t >= 151936)
            || !(1..=128).contains(&limit)
        {
            return Err(Error::Invalid);
        }
        let mut line = String::new();
        for token in tokens {
            write!(line, "{token} ").unwrap();
        }
        line.push('\n');
        // The final prompt token is reserved for logits.
        let full_pages = (tokens.len() - 1) / PAGE_WIDTH;
        let (reply, response) = oneshot::channel();
        tx.try_send((line, full_pages, reply))
            .map_err(|e| match e {
                mpsc::error::TrySendError::Full(_) => Error::Overloaded,
                mpsc::error::TrySendError::Closed(_) => Error::Unavailable,
            })?;
        let Route { port, id, peer } = response.await.map_err(|_| Error::Unavailable)??;
        // Abort may have arrived while the child was deciding. The outer
        // guard translates this to cancellation and drops any acquired lease.
        if cancel.is_cancelled() {
            return Err(Error::Unavailable);
        }
        // The worker receives all input tokens. No retry after a potentially accepted POST.
        Generation::start_at(port, Some(id), tokens, limit, peer).await
    }
}

fn parse_lookup(
    response: &str,
    ports: &[u16],
    instance: u32,
    prev: u64,
    full_pages: usize,
    mode: IndexMode,
) -> Option<Route> {
    let fields = response
        .split_ascii_whitespace()
        .map(|field| {
            if !field.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            field.parse::<u64>().ok()
        })
        .collect::<Option<Vec<_>>>()?;
    let &[slot, id, target_epoch, seq, gpu, cpu, queue, ref hint @ ..] = fields.as_slice() else {
        return None;
    };
    let full_pages = full_pages as u64;
    if slot >= ports.len() as u64
        || id >> 32 != u64::from(instance)
        || prev.checked_add(1) != Some(id)
        || target_epoch == 0
        || seq == 0
        || queue > 128
        || gpu > full_pages
        || cpu > full_pages - gpu
    {
        return None;
    }
    let peer = match (mode, hint) {
        (IndexMode::Crtc, []) | (IndexMode::Peer | IndexMode::Adaptive, [0, 0, 0, 0]) => None,
        (IndexMode::Peer | IndexMode::Adaptive, &[donor, donor_epoch, from_page, to_page]) => {
            if donor >= ports.len() as u64
                || donor == slot
                || donor_epoch == 0
                || from_page >= to_page
                || to_page > full_pages
            {
                return None;
            }
            Some(PeerHint {
                target_epoch,
                donor_port: ports[donor as usize],
                donor_epoch,
                from_page: from_page as usize,
                to_page: to_page as usize,
            })
        }
        _ => return None,
    };
    Some(Route {
        port: ports[slot as usize],
        id,
        peer,
    })
}

async fn pump(
    mut rx: mpsc::Receiver<Query>,
    mut input: impl AsyncWrite + Unpin,
    mut output: impl AsyncBufRead + Unpin,
    ports: &[u16],
    instance: u32,
    mode: IndexMode,
) {
    let mut prev = u64::from(instance) << 32;
    while let Some((line, full_pages, reply)) = rx.recv().await {
        if reply.is_closed() {
            continue;
        }
        let mut response = String::new();
        let exchange = async {
            input.write_all(line.as_bytes()).await?;
            (&mut output).take(256).read_line(&mut response).await
        };
        if !matches!(timeout(Duration::from_secs(1), exchange).await, Ok(Ok(_)))
            || !response.ends_with('\n')
        {
            break;
        }
        if response == "unavailable\n" {
            let _ = reply.send(Err(Error::Unavailable));
            continue;
        }
        if line == "?\n" {
            let Some(&port) = response
                .strip_prefix("ready ")
                .and_then(|s| s.trim_end().parse::<usize>().ok())
                .and_then(|i| ports.get(i))
            else {
                break;
            };
            // Only generation lookups advance the checked ID sequence.
            let _ = reply.send(Ok(Route {
                port,
                id: 0,
                peer: None,
            }));
            continue;
        }
        let Some(route) = parse_lookup(&response, ports, instance, prev, full_pages, mode) else {
            break;
        };
        // Advance even when the caller went away after writing this lookup.
        prev = route.id;
        let _ = reply.send(Ok(route));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{client::Output, guarded};
    use dynamo_server::EngineErrorCode;
    use std::future::Future;
    use std::pin::Pin;
    use std::task::{Context, Waker};
    use tokio::io::{duplex, split};
    use tokio::net::TcpListener;

    fn assert_pending(future: Pin<&mut impl Future>) {
        assert!(
            future
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        );
    }

    #[tokio::test]
    async fn cancelled_lookup_is_drained_and_bad_ids_close_the_pipe() {
        let (pipe, peer) = duplex(256);
        let (output, input) = split(pipe);
        let (tx, rx) = mpsc::channel(8);
        let task = tokio::spawn(pump(
            rx,
            input,
            BufReader::new(output),
            &[9001, 9002],
            17,
            IndexMode::Crtc,
        ));
        let (source, mut sink) = split(peer);
        let mut queries = BufReader::new(source).lines();
        let base = 17u64 << 32;
        let (pending, cancelled) = oneshot::channel();
        tx.send(("1\n".into(), 0, pending)).await.unwrap();
        assert_eq!(queries.next_line().await.unwrap().as_deref(), Some("1"));
        drop(cancelled);
        let (next, result) = oneshot::channel();
        tx.send(("2\n".into(), 0, next)).await.unwrap();
        sink.write_all(format!("0 {} 4 1 0 0 0\n", base + 1).as_bytes())
            .await
            .unwrap();
        assert_eq!(queries.next_line().await.unwrap().as_deref(), Some("2"));
        sink.write_all(format!("1 {} 4 5 0 0 0\n", base + 2).as_bytes())
            .await
            .unwrap();
        assert_eq!(
            result.await.unwrap().unwrap(),
            Route {
                port: 9002,
                id: base + 2,
                peer: None,
            }
        );
        let (bad, rejected) = oneshot::channel();
        tx.send(("3\n".into(), 0, bad)).await.unwrap();
        assert_eq!(queries.next_line().await.unwrap().as_deref(), Some("3"));
        sink.write_all(format!("1 {} 4 6 0 0 0\n", base + 2).as_bytes())
            .await
            .unwrap();
        assert!(rejected.await.is_err());
        task.await.unwrap();
        assert!(tx.is_closed());
    }

    #[tokio::test]
    async fn crtc_stalled_lookup_bounds_queue_and_recovers_after_unavailable() {
        timeout(Duration::from_secs(5), async {
            let worker = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
            let port = worker.local_addr().unwrap().port();
            let (pipe, peer) = duplex(256);
            let (output, input) = split(pipe);
            let (source, mut sink) = split(peer);
            let mut queries = BufReader::new(source).lines();
            let (tx, rx) = mpsc::channel(2);
            let hosts = Hosts::Indexed(tx);
            let task = tokio::spawn(async move {
                pump(
                    rx,
                    input,
                    BufReader::new(output),
                    &[port],
                    17,
                    IndexMode::Crtc,
                )
                .await;
            });

            let written_stop = CancellationToken::new();
            let queued_stop = CancellationToken::new();
            let keep = CancellationToken::new();
            let mut written = Box::pin(guarded(
                &written_stop,
                5,
                hosts.start(&[11], 1, &written_stop),
            ));
            assert_pending(written.as_mut());
            assert_eq!(queries.next_line().await.unwrap().as_deref(), Some("11 "));

            // Withhold the first reply while both queue slots fill.
            let mut queued = Box::pin(guarded(
                &queued_stop,
                5,
                hosts.start(&[22], 1, &queued_stop),
            ));
            let mut unavailable = Box::pin(hosts.start(&[33], 1, &keep));
            assert_pending(queued.as_mut());
            assert_pending(unavailable.as_mut());
            assert!(matches!(
                hosts.start(&[44], 1, &keep).await,
                Err(Error::Overloaded)
            ));

            written_stop.cancel();
            queued_stop.cancel();
            for result in [written.await, queued.await] {
                assert!(matches!(result, Err(e) if e.code == EngineErrorCode::Cancelled));
            }
            let base = 17u64 << 32;
            sink.write_all(format!("0 {} 4 7 0 0 0\n", base + 1).as_bytes())
                .await
                .unwrap();
            assert_eq!(queries.next_line().await.unwrap().as_deref(), Some("33 "));
            sink.write_all(b"unavailable\n").await.unwrap();
            assert!(matches!(unavailable.await, Err(Error::Unavailable)));

            // The next snapshot represents the replacement worker at the same slot.
            let id = base + 2;
            let replacement = async {
                assert_eq!(queries.next_line().await.unwrap().as_deref(), Some("55 "));
                sink.write_all(format!("0 {id} 5 1 0 0 0\n").as_bytes())
                    .await
                    .unwrap();
                let (socket, _) = worker.accept().await.unwrap();
                let mut request = BufReader::new(socket);
                {
                    let mut head = (&mut request).lines();
                    assert_eq!(
                        head.next_line().await.unwrap().unwrap(),
                        format!("POST /generate/{id} HTTP/1.1")
                    );
                    while !head.next_line().await.unwrap().unwrap().is_empty() {}
                }
                let mut body = [0; 4];
                request.read_exact(&mut body).await.unwrap();
                assert_eq!(&body, b"1 55");
                request.get_mut().write_all(format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\n\r\n\
                     data: {{\"id\":{id},\"token\":65}}\n\n\
                     data: {{\"id\":{id},\"finish_reason\":\"length\"}}\n\ndata: [DONE]\n\n"
                ).as_bytes()).await.unwrap();
            };
            let (generation, ()) = tokio::join!(hosts.start(&[55], 1, &keep), replacement);
            let mut generation = generation.unwrap();
            assert!(matches!(generation.next().await, Ok(Output::Token(65))));
            assert!(matches!(generation.next().await, Ok(Output::Length)));
            drop(hosts);
            task.await.unwrap();
            assert_pending(std::pin::pin!(worker.accept()));
        })
        .await
        .expect("CRTC lookup replay stalled");
    }

    #[test]
    fn crtc_reply_validates_snapshot_diagnostics() {
        let prev = 17u64 << 32;
        let id = prev + 1;
        let parse = |diagnostics: &str| {
            parse_lookup(
                &format!("0 {id} {diagnostics}\n"),
                &[9001],
                17,
                prev,
                1,
                IndexMode::Crtc,
            )
        };
        assert!(parse("1 1 1 0 128").is_some());
        for diagnostics in [
            "0 1 1 0 0",
            "1 0 1 0 0",
            "1 1 1 1 0",
            "1 1 1 0 129",
            "1 1 +1 0 0",
        ] {
            assert!(parse(diagnostics).is_none(), "{diagnostics}");
        }
    }

    #[test]
    fn peer_modes_validate_hints_before_resolving_ports() {
        let prev = 17u64 << 32;
        let id = prev + 1;
        let first_fields = format!("2 {id} 40 3 1 0 0");
        let parse = |mode, hint: &str| {
            parse_lookup(
                &format!("{first_fields} {hint}\n"),
                &[9001, 9002, 9003],
                17,
                prev,
                3,
                mode,
            )
        };
        for mode in [IndexMode::Peer, IndexMode::Adaptive] {
            assert_eq!(
                parse(mode, "0 15 1 3"),
                Some(Route {
                    port: 9003,
                    id,
                    peer: Some(PeerHint {
                        target_epoch: 40,
                        donor_port: 9001,
                        donor_epoch: 15,
                        from_page: 1,
                        to_page: 3,
                    }),
                })
            );
            assert_eq!(
                parse(mode, "0 0 0 0"),
                Some(Route {
                    port: 9003,
                    id,
                    peer: None,
                })
            );
            for hint in [
                "",
                "0 15 1",
                "0 15 1 3 0",
                "3 15 1 3",
                "2 15 1 3",
                "0 0 1 3",
                "1 0 0 0",
                "0 15 1 1",
                "0 15 2 1",
                "0 15 1 4",
                "0 +15 1 3",
                "0 18446744073709551616 1 3",
            ] {
                assert!(parse(mode, hint).is_none(), "{mode:?} {hint}");
            }
        }
        assert!(parse(IndexMode::Crtc, "0 15 1 3").is_none());
    }
}
