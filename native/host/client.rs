//! One socket per generation. Dropping it asks the host to stop publication.
//! Physical retirement still waits for a matching device completion.
use serde::Deserialize;
use std::fmt::Write as _;
use std::net::Ipv4Addr;
use std::sync::atomic::{AtomicU64, Ordering};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader, Take};
use tokio::net::TcpStream;

#[derive(Debug)]
pub enum Error {
    Invalid,
    Overloaded,
    Unavailable,
    Protocol,
}

static NEXT: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PeerHint {
    pub target_epoch: u64,
    pub donor_port: u16,
    pub donor_epoch: u64,
    pub from_page: usize,
    pub to_page: usize,
}

pub struct Generation {
    id: u64,
    lease: Lease,
    limit: u32,
    pub count: u32,
}

pub enum Output {
    Token(u32),
    Stop,
    Length,
    Cancelled,
}

impl Generation {
    pub async fn start(port: u16, tokens: &[u32], limit: u32) -> Result<Self, Error> {
        Self::start_at(port, None, tokens, limit, None).await
    }

    pub async fn start_at(
        port: u16,
        assigned: Option<u64>,
        tokens: &[u32],
        limit: u32,
        peer: Option<PeerHint>,
    ) -> Result<Self, Error> {
        if tokens.is_empty()
            || tokens.len() > 1024
            || tokens.iter().any(|&id| id >= 151936)
            || !(1..=128).contains(&limit)
        {
            return Err(Error::Invalid);
        }
        let id = match assigned {
            Some(id) if id >> 32 != 0 => id,
            Some(_) => return Err(Error::Invalid),
            None => NEXT
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
                .map_err(|_| Error::Unavailable)?,
        };
        let mut body = match peer {
            Some(PeerHint {
                target_epoch,
                donor_port,
                donor_epoch,
                from_page,
                to_page,
            }) => {
                format!(
                    "peer {target_epoch} {donor_port} {donor_epoch} {from_page} {to_page} {limit}"
                )
            }
            None => limit.to_string(),
        };
        for token in tokens {
            write!(body, " {token}").unwrap();
        }
        let lease = open(port, id, body).await?;
        Ok(Self {
            id,
            lease,
            limit,
            count: 0,
        })
    }
    pub async fn next(&mut self) -> Result<Output, Error> {
        let frame = next_frame(&mut self.lease, self.id).await?;
        if let Some(token) = frame.token {
            if token >= 151936 || self.count == self.limit {
                return Err(Error::Protocol);
            }
            self.count += 1;
            return Ok(Output::Token(token));
        }
        match frame.finish_reason.as_deref() {
            Some("stop") => Ok(Output::Stop),
            Some("length") if self.count == self.limit => Ok(Output::Length),
            Some("cancelled" | "slow_client") => Ok(Output::Cancelled),
            _ => Err(Error::Protocol),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Frame {
    id: u64,
    token: Option<u32>,
    finish_reason: Option<String>,
}

type Lease = BufReader<Take<TcpStream>>;

// Private protocol from src/wire.rt. One response per socket, no chunk encoding.
// A complete 128-token response fits under 16 KiB, including headers and trailer.
async fn line(lease: &mut Lease) -> Result<String, Error> {
    let mut data = String::new();
    lease
        .read_line(&mut data)
        .await
        .map_err(|_| Error::Protocol)?;
    if !data.ends_with('\n') || data.len() > 512 {
        return Err(Error::Protocol);
    }
    Ok(data)
}

async fn open(port: u16, id: u64, body: String) -> Result<Lease, Error> {
    let mut socket = TcpStream::connect((Ipv4Addr::LOCALHOST, port))
        .await
        .map_err(|_| Error::Unavailable)?;
    let request = format!(
        "POST /generate/{id} HTTP/1.1\r\nHost: localhost:{port}\r\n\
        Content-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    socket
        .write_all(request.as_bytes())
        .await
        .map_err(|_| Error::Protocol)?;
    let mut lease = BufReader::new(socket.take(16 * 1024));
    match line(&mut lease).await?.split_whitespace().nth(1) {
        Some("200") => {}
        Some("429") => return Err(Error::Overloaded),
        Some("503") => return Err(Error::Unavailable),
        Some("400") => return Err(Error::Invalid),
        _ => return Err(Error::Protocol),
    }
    let mut is_sse = false;
    loop {
        let header = line(&mut lease).await?;
        if header == "\r\n" {
            break;
        }
        is_sse |= header.starts_with("Content-Type: text/event-stream;");
    }
    if !is_sse {
        return Err(Error::Protocol);
    }
    Ok(lease)
}

async fn next_frame(lease: &mut Lease, id: u64) -> Result<Frame, Error> {
    let data = line(lease).await?;
    let json = data.strip_prefix("data: ").ok_or(Error::Protocol)?;
    let frame: Frame = serde_json::from_str(json).map_err(|_| Error::Protocol)?;
    if frame.id != id
        || line(lease).await? != "\n"
        || frame.token.is_some() == frame.finish_reason.is_some()
    {
        return Err(Error::Protocol);
    }
    if frame.finish_reason.is_some()
        && (line(lease).await? != "data: [DONE]\n" || line(lease).await? != "\n")
    {
        return Err(Error::Protocol);
    }
    Ok(frame)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use tokio::net::TcpListener;
    use tokio::time::timeout;

    #[tokio::test]
    async fn peer_prefix_changes_only_the_generation_body() {
        let hint = PeerHint {
            target_epoch: 8,
            donor_port: 9002,
            donor_epoch: 9,
            from_page: 0,
            to_page: 1,
        };
        let id = (17u64 << 32) + 1;
        for (peer, prefix) in [(None, ""), (Some(hint), "peer 8 9002 9 0 1 ")] {
            let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
            let port = listener.local_addr().unwrap().port();
            let body = format!("{prefix}2{}", " 109".repeat(17));
            let server = tokio::spawn(async move {
                let (mut socket, _) = listener.accept().await.unwrap();
                let expected = format!(
                    "POST /generate/{id} HTTP/1.1\r\nHost: localhost:{port}\r\n\
                     Content-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let mut request = vec![0; expected.len()];
                socket.read_exact(&mut request).await.unwrap();
                assert_eq!(request.as_slice(), expected.as_bytes());
                socket
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\n\r\n")
                    .await
                    .unwrap();
            });
            let _generation = timeout(
                Duration::from_secs(2),
                Generation::start_at(port, Some(id), &[109; 17], 2, peer),
            )
            .await
            .unwrap()
            .unwrap();
            server.await.unwrap();
        }
    }
}
