//! Keep the private index pipe synchronized even if a client cancels its lookup.
use crate::cli::Target;
use crate::client::{Error, Generation};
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

type Reply = oneshot::Sender<Result<(u16, u64), Error>>;

pub enum Hosts {
    Direct(u16),
    Indexed(mpsc::Sender<(String, Reply)>),
}

impl Hosts {
    pub fn new(target: Target<'_>) -> Result<Self> {
        let (binary, instance, ports, crtc) = match target {
            Target::Direct(port) => return Ok(Self::Direct(port)),
            Target::Indexed {
                binary,
                instance,
                ports,
                crtc,
            } => (binary, instance, ports, crtc),
        };
        let mut child = Command::new(binary)
            .arg(if crtc { "--crtc" } else { "--live" })
            .arg(instance.to_string())
            .arg("250")
            .args(ports.iter().map(u16::to_string))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()?;
        let input = child.stdin.take().unwrap();
        let output = BufReader::new(child.stdout.take().unwrap());
        let (tx, rx) = mpsc::channel::<(String, Reply)>(128);
        tokio::spawn(async move {
            pump(rx, input, output, &ports, instance).await;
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
                tx.try_send(("?\n".into(), reply))
                    .map_err(|_| anyhow::anyhow!("index busy"))?;
                let (port, _) = response.await?.map_err(|_| anyhow::anyhow!("no route"))?;
                port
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
        let (reply, response) = oneshot::channel();
        tx.try_send((line, reply)).map_err(|e| match e {
            mpsc::error::TrySendError::Full(_) => Error::Overloaded,
            mpsc::error::TrySendError::Closed(_) => Error::Unavailable,
        })?;
        let (port, id) = response.await.map_err(|_| Error::Unavailable)??;
        // Abort may have arrived while the child was deciding. The outer
        // guard translates this to cancellation and drops any acquired lease.
        if cancel.is_cancelled() {
            return Err(Error::Unavailable);
        }
        // The worker receives all input tokens. No retry after a potentially accepted POST.
        Generation::start_at(port, Some(id), tokens, limit).await
    }
}

async fn pump(
    mut rx: mpsc::Receiver<(String, Reply)>,
    mut input: impl AsyncWrite + Unpin,
    mut output: impl AsyncBufRead + Unpin,
    ports: &[u16],
    instance: u32,
) {
    let mut prev = u64::from(instance) << 32;
    while let Some((line, reply)) = rx.recv().await {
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
            let _ = reply.send(Ok((port, 0)));
            continue;
        }
        let Ok(fields) = response
            .split_ascii_whitespace()
            .map(str::parse::<u64>)
            .collect::<Result<Vec<_>, _>>()
        else {
            break;
        };
        let &[slot, id, _, _, _, _, _] = fields.as_slice() else {
            break;
        };
        // Advance even when the caller went away after writing this lookup.
        if slot >= ports.len() as u64
            || id >> 32 != u64::from(instance)
            || prev.checked_add(1) != Some(id)
        {
            break;
        }
        prev = id;
        let _ = reply.send(Ok((ports[slot as usize], id)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{duplex, split};

    #[tokio::test]
    async fn cancelled_lookup_is_drained_and_bad_ids_close_the_pipe() {
        let (pipe, peer) = duplex(256);
        let (output, input) = split(pipe);
        let (tx, rx) = mpsc::channel(8);
        let task = tokio::spawn(pump(rx, input, BufReader::new(output), &[9001, 9002], 17));
        let (source, mut sink) = split(peer);
        let mut queries = BufReader::new(source).lines();
        let base = 17u64 << 32;
        let (pending, cancelled) = oneshot::channel();
        tx.send(("1\n".into(), pending)).await.unwrap();
        assert_eq!(queries.next_line().await.unwrap().as_deref(), Some("1"));
        drop(cancelled);
        let (next, result) = oneshot::channel();
        tx.send(("2\n".into(), next)).await.unwrap();
        sink.write_all(format!("0 {} 4 1 0 0 0\n", base + 1).as_bytes())
            .await
            .unwrap();
        assert_eq!(queries.next_line().await.unwrap().as_deref(), Some("2"));
        sink.write_all(format!("1 {} 4 5 0 0 0\n", base + 2).as_bytes())
            .await
            .unwrap();
        assert_eq!(result.await.unwrap().unwrap(), (9002, base + 2));
        let (bad, rejected) = oneshot::channel();
        tx.send(("3\n".into(), bad)).await.unwrap();
        assert_eq!(queries.next_line().await.unwrap().as_deref(), Some("3"));
        sink.write_all(format!("1 {} 4 6 0 0 0\n", base + 2).as_bytes())
            .await
            .unwrap();
        assert!(rejected.await.is_err());
        task.await.unwrap();
        assert!(tx.is_closed());
    }
}
