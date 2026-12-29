//! Each turn has private pipes. Never reuse a controller after an ambiguous reply.
use std::{path::Path, process::Stdio, time::Duration};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
    time::timeout,
};

use crate::Error;

#[derive(Clone, Copy)]
pub enum Batch {
    First,
    Second,
}

#[derive(Clone, Copy)]
pub enum Input {
    Start(u8),
    Planned(Batch, usize),
    Receipt(usize),
    Reasoning,
    ReasoningDone,
    Delta,
    Finish,
    Steer,
    Stop,
    SteerDrained,
    StopDrained,
    Failure,
}

#[derive(Clone, Copy)]
pub enum Action {
    Refused,
    Plan(Batch),
    Dispatch(usize),
    Answer,
    DrainSteer,
    DrainStop,
    Commit,
    Publish,
    Wait,
    Failed,
    Stopped,
}

#[derive(Clone, Copy)]
pub struct Grant {
    pub epoch: u8,
    pub action: Action,
}

impl Input {
    fn frame(self) -> (u8, usize) {
        match self {
            Self::Start(rounds) => (1, rounds.into()),
            Self::Planned(Batch::First, count) => (2, count),
            Self::Receipt(slot) => (3, slot),
            Self::Delta => (4, 0),
            Self::Finish => (5, 0),
            Self::Steer => (6, 0),
            Self::Stop => (7, 0),
            Self::SteerDrained | Self::StopDrained => (8, 0),
            Self::Planned(Batch::Second, count) => (9, count),
            Self::Failure => (10, 0),
            Self::Reasoning => (11, 0),
            Self::ReasoningDone => (12, 0),
        }
    }

    // Bind the reply to the current input. Only a refused steer is recoverable.
    fn decode(self, epoch: u8, line: &str) -> Result<Grant, Error> {
        let (generation, code) = line
            .strip_prefix("A ")
            .and_then(|s| s.strip_suffix('\n'))
            .and_then(|s| s.split_once(' '))
            .ok_or(Error::Controller)?;
        let action = match (self, code) {
            (Self::Steer, "0") => Action::Refused,
            (Self::Start(1..=2) | Self::SteerDrained, "1") => Action::Plan(Batch::First),
            (Self::Planned(Batch::First, 1..=4), "2") => Action::Dispatch(0),
            (Self::Start(0) | Self::SteerDrained | Self::Planned(_, 0) | Self::Receipt(_), "3") => {
                Action::Answer
            }
            (Self::Steer, "4") => Action::DrainSteer,
            (Self::Stop, "5") => Action::DrainStop,
            (Self::Finish, "6") => Action::Commit,
            (Self::Reasoning | Self::ReasoningDone | Self::Delta, "7") => Action::Publish,
            (Self::Receipt(_), "8") => Action::Wait,
            (Self::Receipt(0..=3), "9") => Action::Plan(Batch::Second),
            (Self::Failure, "10") => Action::Failed,
            (Self::StopDrained, "11") => Action::Stopped,
            (Self::Planned(Batch::Second, 1..=4), "12") => Action::Dispatch(4),
            _ => return Err(Error::Controller),
        };
        let restart = matches!(self, Self::SteerDrained);
        let epoch = epoch
            .checked_add(u8::from(restart))
            .ok_or(Error::Controller)?;
        if epoch > 4 || generation != epoch.to_string() {
            return Err(Error::Controller);
        }
        Ok(Grant { epoch, action })
    }
}

pub struct Controller {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
}

impl Controller {
    pub fn start(path: &Path) -> Result<Self, Error> {
        let mut child = Command::new(path)
            .env_clear()
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .map_err(|_| Error::Controller)?;
        Ok(Self {
            input: child.stdin.take().ok_or(Error::Controller)?,
            output: BufReader::new(child.stdout.take().ok_or(Error::Controller)?),
            child,
        })
    }

    pub async fn react(&mut self, epoch: u8, input: Input) -> Result<Grant, Error> {
        timeout(Duration::from_secs(2), self.exchange(epoch, input))
            .await
            .map_err(|_| Error::Controller)?
    }

    async fn exchange(&mut self, epoch: u8, input: Input) -> Result<Grant, Error> {
        let (op, value) = input.frame();
        let line = format!("{epoch} {op} {value}\n");
        self.input
            .write_all(line.as_bytes())
            .await
            .map_err(|_| Error::Controller)?;
        let mut reply = String::new();
        (&mut self.output)
            .take(32)
            .read_line(&mut reply)
            .await
            .map_err(|_| Error::Controller)?;
        input.decode(epoch, &reply)
    }

    pub async fn close(mut self) {
        drop(self.input);
        if timeout(Duration::from_secs(1), self.child.wait())
            .await
            .is_err()
        {
            let _ = self.child.kill().await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_or_misbound_replies_cannot_start_work() {
        for (input, reply) in [
            (Input::Start(1), "1 1 1\n"), // old phase acknowledgement
            (Input::Start(1), "A 1 1"),
            (Input::SteerDrained, "A 1 1\n"),
            (Input::SteerDrained, "A 1 11\n"),
            (Input::StopDrained, "A 2 3\n"),
            (Input::Planned(Batch::Second, 1), "A 1 2\n"),
            (Input::Receipt(4), "A 1 9\n"),
            (Input::Delta, "A 2 7\n"),
        ] {
            assert!(matches!(input.decode(1, reply), Err(Error::Controller)));
        }
    }
}
