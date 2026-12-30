//! Two sockets, one ordered TP2 script. No rank may run ahead of its peer.
use sgl_device::{Backend, Layout, Mock, Row, TP_VOCAB, rank_links, read_rows_for_rank};
use std::{
    io::{BufRead, BufReader, ErrorKind, Read, Write},
    net::{Shutdown, TcpStream},
    sync::mpsc::{Receiver, sync_channel},
    thread,
    time::Duration,
};

const PREPARE: u32 = 0;
const READY: u32 = 1;
const PERMIT: u32 = 2;
const DONE: u32 = 3;
const FINISH: u32 = 5;
const RELEASE: u32 = 6;
const COMMIT: u32 = 1;
const ABORT: u32 = 2;
const ACTIVE: Duration = Duration::from_secs(120);

type Predictions = [Vec<(u32, bool)>; 2];

/// Both devices share one immutable script prepared without a launch.
/// Permit runs one ordinal on both ranks. Every return must fence all
/// accesses or quarantine the group. Abort must discard both outputs.
pub(crate) trait Team {
    fn prepare(&mut self, rows: &[Row]) -> Result<u32, String>;
    fn permit(&mut self, ordinal: u32, rows: &[Row]) -> Result<(), String>;
    fn finish(&mut self, commit: bool, rows: &[Row]) -> Result<Predictions, String>;
}

struct Checksums {
    model: Mock,
    predictions: Predictions,
}

impl Team for Checksums {
    fn prepare(&mut self, _: &[Row]) -> Result<u32, String> {
        Ok(2)
    }

    fn permit(&mut self, ordinal: u32, rows: &[Row]) -> Result<(), String> {
        if ordinal == 0 {
            let widths = vec![0; rows.len()];
            for (rank, out) in self.predictions.iter_mut().enumerate() {
                let tokens = self.model.forward(rank, rows, &widths)?;
                *out = tokens.into_iter().map(|t| (t, self.model.eos(t))).collect();
            }
        } else if ordinal != 1 || self.predictions[0] != self.predictions[1] {
            return Err("TP2 checksum disagreement".into());
        }
        Ok(())
    }

    fn finish(&mut self, commit: bool, _: &[Row]) -> Result<Predictions, String> {
        let predictions = std::mem::take(&mut self.predictions);
        Ok(if commit {
            predictions
        } else {
            Predictions::default()
        })
    }
}

fn load(model: &str, layout: Layout) -> Result<Box<dyn Team>, String> {
    if model == "mock" {
        return Ok(Box::new(Checksums {
            model: Mock::new(layout),
            predictions: Predictions::default(),
        }));
    }
    #[cfg(feature = "native-gpu")]
    return crate::forward::tp::rank_team(model, layout);
    #[cfg(not(feature = "native-gpu"))]
    Err("TP2 requires native-gpu or --model mock".into())
}

#[derive(PartialEq)]
enum Command {
    Prepare(u64, Vec<Row>),
    Permit(u64, u32),
    Finish(u64, u32),
}

fn field<const N: usize>(input: &mut impl Read) -> Result<[u8; N], String> {
    let mut bytes = [0; N];
    input
        .read_exact(&mut bytes)
        .map_err(|e| format!("TP2 frame: {e}"))?;
    Ok(bytes)
}

fn read_command(input: &mut impl BufRead) -> Result<Option<Command>, String> {
    // Idle links can wait indefinitely. Once a frame starts, partial reads
    // time out even if neither peer has sent a complete command yet.
    loop {
        match input.fill_buf() {
            Ok([]) => return Ok(None),
            Ok(_) => break,
            Err(e) if matches!(e.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) => continue,
            Err(e) => return Err(e.to_string()),
        }
    }
    let seq = u64::from_le_bytes(field(input)?);
    let op = u32::from_le_bytes(field(input)?);
    let arg = u32::from_le_bytes(field(input)?);
    Ok(Some(match op {
        PREPARE => Command::Prepare(seq, read_rows_for_rank(input, arg as usize)?),
        PERMIT => Command::Permit(seq, arg),
        FINISH if matches!(arg, COMMIT | ABORT) => Command::Finish(seq, arg),
        _ => return Err("invalid TP2 command".into()),
    }))
}

type Input = (usize, Result<Option<Command>, String>);

fn paired(input: &Receiver<Input>, idle: bool) -> Result<Option<Command>, String> {
    let (rank, first) = if idle {
        input.recv().map_err(|e| e.to_string())?
    } else {
        input.recv_timeout(ACTIVE).map_err(|e| e.to_string())?
    };
    let first = first?;
    if !idle && first.is_none() {
        return Err("TP2 disconnect during plan".into());
    }
    let timeout = if first.is_none() {
        Duration::from_secs(1)
    } else {
        ACTIVE
    };
    let (peer, second) = input.recv_timeout(timeout).map_err(|e| e.to_string())?;
    if rank == peer || first != second? {
        return Err("TP2 rank commands disagree".into());
    }
    Ok(first)
}

fn packet(out: &mut Vec<u8>, seq: u64, rid: u64, value: u64, code: u32, flags: u32) {
    out.extend_from_slice(&seq.to_le_bytes());
    out.extend_from_slice(&rid.to_le_bytes());
    out.extend_from_slice(&value.to_le_bytes());
    out.extend_from_slice(&code.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
}

fn report(
    links: &[TcpStream; 2],
    seq: u64,
    code: u32,
    value: u32,
    rows: &[Row],
    predictions: &[(u32, bool)],
) -> Result<(), String> {
    let mut out = Vec::with_capacity(32 * (rows.len() + 1));
    for (rank, mut link) in links.iter().enumerate() {
        let flags = 2 * rank as u32;
        out.clear();
        for (row, &(token, eos)) in rows.iter().zip(predictions) {
            packet(
                &mut out,
                seq,
                row.rid,
                row.ticket,
                token,
                flags | u32::from(eos),
            );
        }
        packet(&mut out, seq, 0, u64::from(value), code, flags | 1);
        link.write_all(&out)
            .map_err(|e| format!("TP2 reply: {e}"))?;
    }
    Ok(())
}

fn run(links: &[TcpStream; 2], input: &Receiver<Input>, team: &mut dyn Team) -> Result<(), String> {
    let mut last_seq = 0u64;
    let mut last_ticket = 0;
    while let Some(command) = paired(input, true)? {
        let Command::Prepare(seq, rows) = command else {
            return Err("TP2 expected prepare".into());
        };
        if last_seq.checked_add(1) != Some(seq) || rows.iter().any(|r| r.ticket <= last_ticket) {
            return Err("stale TP2 plan or ticket".into());
        }
        let count = team.prepare(&rows)?;
        if count == 0 {
            return Err("empty TP2 script".into());
        }
        report(links, seq, READY, count, &[], &[])?;
        let mut next = 0;
        let decision = loop {
            match paired(input, false)? {
                Some(Command::Permit(s, i)) if s == seq && i == next && i < count => {
                    team.permit(i, &rows)?;
                    report(links, seq, DONE, i, &[], &[])?;
                    next += 1;
                }
                Some(Command::Finish(s, d)) if s == seq && (d == ABORT || next == count) => {
                    break d;
                }
                _ => return Err("out-of-order TP2 command".into()),
            }
        };
        let [leader, follower] = team.finish(decision == COMMIT, &rows)?;
        let expected = if decision == COMMIT { rows.len() } else { 0 };
        if leader.len() != expected || leader != follower || leader.iter().any(|p| p.0 >= TP_VOCAB)
        {
            return Err("invalid or inconsistent TP2 outputs".into());
        }
        report(links, seq, RELEASE, decision, &rows, &leader)?;
        last_seq = seq;
        last_ticket = rows.iter().map(|r| r.ticket).max().unwrap();
    }
    Ok(())
}

pub fn serve(model: &str, port: u16, rank_port: u16) -> Result<(), String> {
    let (links, mut team) = rank_links(port, rank_port, |layout| load(model, layout))?;
    // Read independently so a broken rank can interrupt a stalled sibling.
    // Only the coordinator executes device work, after exact pair agreement.
    thread::scope(|scope| {
        let (tx, rx) = sync_channel(0);
        let result = (|| {
            for (rank, link) in links.iter().enumerate() {
                link.set_read_timeout(Some(ACTIVE))
                    .map_err(|e| e.to_string())?;
                let sender = tx.clone();
                thread::Builder::new()
                    .spawn_scoped(scope, move || {
                        let mut input = BufReader::new(link);
                        loop {
                            let command = read_command(&mut input);
                            let end = !matches!(command, Ok(Some(_)));
                            if sender.send((rank, command)).is_err() || end {
                                break;
                            }
                        }
                    })
                    .map_err(|e| e.to_string())?;
            }
            drop(tx);
            run(&links, &rx, &mut *team)
        })();
        for link in &links {
            let _ = link.shutdown(Shutdown::Both);
        }
        result
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{Ipv4Addr, TcpListener};

    struct Fault {
        fail_permit: bool,
    }

    impl Team for Fault {
        fn prepare(&mut self, _: &[Row]) -> Result<u32, String> {
            Ok(1)
        }

        fn permit(&mut self, _: u32, _: &[Row]) -> Result<(), String> {
            if self.fail_permit {
                return Err("collective failed".into());
            }
            Ok(())
        }

        fn finish(&mut self, _: bool, _: &[Row]) -> Result<Predictions, String> {
            Ok([vec![(1, false), (2, false)], vec![(1, false), (2, true)]])
        }
    }

    #[test]
    fn backend_failure_withholds_done_and_late_disagreement_withholds_every_prediction() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        for fail_permit in [true, false] {
            let mut readers =
                [(); 2].map(|_| TcpStream::connect(listener.local_addr().unwrap()).unwrap());
            let links = [(); 2].map(|_| listener.accept().unwrap().0);
            let (send, input) = sync_channel(6);
            let row = |i| Row {
                rid: i,
                ticket: i,
                pages: vec![i as usize],
                start: 0,
                tokens: vec![123],
            };
            for rank in 0..2 {
                send.send((rank, Ok(Some(Command::Prepare(1, vec![row(1), row(2)])))))
                    .unwrap();
            }
            for rank in 0..2 {
                send.send((rank, Ok(Some(Command::Permit(1, 0))))).unwrap();
            }
            for rank in 0..2 {
                send.send((rank, Ok(Some(Command::Finish(1, COMMIT)))))
                    .unwrap();
            }
            drop(send);
            let err = run(&links, &input, &mut Fault { fail_permit }).unwrap_err();
            drop(links);
            assert!(err.contains(if fail_permit {
                "collective failed"
            } else {
                "inconsistent"
            }));
            for reader in &mut readers {
                let mut bytes = Vec::new();
                reader.read_to_end(&mut bytes).unwrap();
                let expected = if fail_permit {
                    &[READY][..]
                } else {
                    &[READY, DONE][..]
                };
                assert_eq!(bytes.len(), 32 * expected.len());
                for (packet, code) in bytes.as_chunks::<32>().0.iter().zip(expected) {
                    assert_eq!(&packet[24..28], &code.to_le_bytes());
                }
            }
        }
    }
}
