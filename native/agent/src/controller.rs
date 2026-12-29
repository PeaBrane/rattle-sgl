//! Each turn has private pipes. Never reuse a controller after an ambiguous reply.
use std::{path::Path, process::Stdio, time::Duration};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
    time::timeout,
};

use crate::Error;

#[derive(Clone, Copy)]
pub enum Op {
    Begin = 1,
    Plan,
    Tool,
    Publish,
    Finish,
    Steer,
    Stop,
    Quiescent,
    FollowUp,
    Failure,
}

pub struct Controller {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    epoch: u32,
    phase: u32,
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
            epoch: 1,
            phase: 0,
        })
    }

    pub async fn step(&mut self, op: Op, value: usize, expected: u32) -> Result<(), Error> {
        if !self.attempt(op, value, expected).await? {
            return Err(Error::Controller);
        }
        Ok(())
    }

    pub async fn attempt(&mut self, op: Op, value: usize, expected: u32) -> Result<bool, Error> {
        timeout(Duration::from_secs(2), self.exchange(op, value, expected))
            .await
            .map_err(|_| Error::Controller)?
    }

    async fn exchange(&mut self, op: Op, value: usize, expected: u32) -> Result<bool, Error> {
        let line = format!("{} {} {}\n", self.epoch, op as u8, value);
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
        if reply == format!("0 {} {}\n", self.epoch, self.phase) {
            return Ok(false);
        }
        let next = self.epoch + u32::from(matches!(op, Op::Quiescent) && self.phase == 4);
        if reply != format!("1 {next} {expected}\n") {
            return Err(Error::Controller);
        }
        self.epoch = next;
        self.phase = expected;
        Ok(true)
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
