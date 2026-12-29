use std::{path::PathBuf, time::Duration};

use async_trait::async_trait;
use futures_util::{StreamExt, future::join_all};
use serde_json::{Value, json};
use tokio::{
    sync::mpsc,
    time::{Instant, sleep_until},
};

use crate::{
    History,
    controller::{Action, Controller, Grant, Input},
    provider::{Call, Chunk, ProviderClient},
};

pub struct Config {
    pub controller: PathBuf,
    pub base_url: String,
    pub model: String,
    pub timeout: Duration,
    pub max_tokens: u32,
    pub plan_tokens: u32,
    pub max_context_bytes: usize,
    pub plan_extra: Value,
    pub answer_extra: Value,
    pub bearer: Option<String>,
    pub max_tool_rounds: u8,
}

pub enum Command {
    Steer(String),
    Stop,
}

#[derive(Debug)]
pub enum Event {
    Started,
    Planning,
    Tools(usize),
    Tool(usize, bool),
    Answering,
    Reasoning(String),
    ReasoningDone,
    Delta(String),
    SteerAccepted,
    SteerApplied,
    SteerRejected,
    Stopped,
    Length,
    Done,
}

#[derive(Debug, PartialEq)]
pub enum Error {
    Config,
    Controller,
    Context,
    Provider,
    Tools,
    Empty,
    Timeout,
    Disconnected,
}

impl Error {
    pub fn code(&self) -> &'static str {
        match self {
            Self::Config => "config",
            Self::Controller => "controller",
            Self::Context => "context",
            Self::Provider => "provider",
            Self::Tools => "tools",
            Self::Empty => "empty",
            Self::Timeout => "timeout",
            Self::Disconnected => "disconnected",
        }
    }
}

/// Dispatch only allowlisted operations. A dropped future must detach the turn from
/// every result and cancel any local work it owns. External side effects are not reversible.
#[async_trait]
pub trait Tools: Send + Sync {
    fn definitions(&self) -> Vec<Value>;

    async fn call(&self, _name: &str, _arguments: Value) -> Result<String, ()> {
        Err(())
    }

    /// Results correspond to input indices regardless of completion order.
    async fn batch(&self, calls: &[Call]) -> Vec<Result<String, ()>> {
        join_all(
            calls
                .iter()
                .map(|call| self.call(&call.name, call.arguments.clone())),
        )
        .await
    }
}

enum Interrupt {
    Steer(String),
    Stop,
    Fail(Error),
}

impl From<Error> for Interrupt {
    fn from(error: Error) -> Self {
        Self::Fail(error)
    }
}

struct Turn<'a> {
    config: &'a Config,
    tools: &'a dyn Tools,
    provider: ProviderClient,
    control: Controller,
    commands: &'a mut mpsc::Receiver<Command>,
    emit: &'a mut (dyn FnMut(Event) -> bool + Send),
    deadline: Instant,
}

impl Turn<'_> {
    fn send(&mut self, event: Event) -> Result<(), Error> {
        (self.emit)(event).then_some(()).ok_or(Error::Disconnected)
    }

    /// Only cancel provider/tool futures. A partially consumed pipe reply would
    /// otherwise be mistaken for the next operation's permission.
    async fn wait<T>(
        &mut self,
        epoch: u8,
        future: impl Future<Output = T>,
    ) -> Result<T, Interrupt> {
        tokio::pin!(future);
        loop {
            tokio::select! {
                biased;
                _ = sleep_until(self.deadline) => return Err(Error::Timeout.into()),
                Some(command) = self.commands.recv() => match command {
                    Command::Stop => {
                        self.control.react(epoch, Input::Stop).await?;
                        return Err(Interrupt::Stop);
                    }
                    Command::Steer(text) => {
                        if text.trim().is_empty()
                            || text.len() > self.config.max_context_bytes
                            || matches!(self.control.react(epoch, Input::Steer).await?.action, Action::Refused)
                        {
                            self.send(Event::SteerRejected)?;
                            continue;
                        }
                        if self.send(Event::SteerAccepted).is_err() {
                            self.control.react(epoch, Input::Stop).await?;
                            return Err(Interrupt::Stop);
                        }
                        return Err(Interrupt::Steer(text));
                    }
                },
                result = &mut future => return Ok(result),
            }
        }
    }

    async fn generate(
        &mut self,
        epoch: u8,
        history: &mut History,
        definitions: &[Value],
    ) -> Result<(Vec<Call>, String, bool), Interrupt> {
        history
            .compact(self.config.max_context_bytes)
            .map_err(|_| Error::Context)?;
        let provider = self.provider.clone();
        let stream = provider.stream(self.config, history.messages(), definitions);
        tokio::pin!(stream);
        let mut text = String::new();
        loop {
            let chunk = self
                .wait(epoch, stream.next())
                .await?
                .ok_or(Error::Provider)??;
            match chunk {
                Chunk::Planning => self.send(Event::Planning)?,
                Chunk::Text(delta) => {
                    self.control.react(epoch, Input::Delta).await?;
                    text.push_str(&delta);
                    self.send(Event::Delta(delta))?;
                }
                Chunk::Reasoning(delta) => {
                    self.control.react(epoch, Input::Reasoning).await?;
                    self.send(Event::Reasoning(delta))?;
                }
                Chunk::ReasoningDone => {
                    self.control.react(epoch, Input::ReasoningDone).await?;
                    self.send(Event::ReasoningDone)?;
                }
                Chunk::End { calls, limited } => return Ok((calls, text, limited)),
            }
        }
    }

    async fn join(
        &mut self,
        epoch: u8,
        history: &mut History,
        calls: &[Call],
        base: usize,
    ) -> Result<Grant, Interrupt> {
        let entries: Vec<_> = calls
            .iter()
            .map(|call| {
                json!({
                    "type":"function","id":call.id,
                    "function":{"name":call.name,"arguments":call.arguments.to_string()}
                })
            })
            .collect();
        history.push(json!({"role":"assistant","content":null,"tool_calls":entries}));
        history
            .compact(self.config.max_context_bytes)
            .map_err(|_| Error::Context)?;
        self.send(Event::Tools(calls.len()))?;
        let tools = self.tools;
        let results = self.wait(epoch, tools.batch(calls)).await?;
        if results.len() != calls.len() {
            return Err(Error::Tools.into());
        }
        let mut next = None;
        for (index, (call, result)) in calls.iter().zip(results).enumerate() {
            let grant = self
                .control
                .react(epoch, Input::Receipt(base + index))
                .await?;
            if matches!(grant.action, Action::Wait) != (index + 1 < calls.len()) {
                return Err(Error::Controller.into());
            }
            next = Some(grant);
            let ok = result.is_ok();
            let content = result.unwrap_or_else(|_| {
                r#"{"error":"tool failed (invalid arguments, overflow or unavailable)"}"#.into()
            });
            if content.len() > 65536 {
                return Err(Error::Tools.into());
            }
            history.push(json!({"role":"tool","tool_call_id":call.id,"content":content}));
            self.send(Event::Tool(index, ok))?;
        }
        next.ok_or(Error::Controller.into())
    }

    /// Interpret one controller grant at a time. The originating epoch travels
    /// with the operation until its stream or tool future has been dropped.
    async fn drive(
        &mut self,
        mut grant: Grant,
        mut history: History,
        definitions: &[Value],
    ) -> Result<History, Interrupt> {
        history
            .compact(self.config.max_context_bytes)
            .map_err(|_| Error::Context)?;
        if grant.epoch != 1 {
            self.send(Event::SteerApplied)?;
        }
        let epoch = grant.epoch;
        let mut calls = Vec::new();
        loop {
            grant = match grant.action {
                Action::Plan(batch) => {
                    if definitions.is_empty() {
                        return Err(Error::Controller.into());
                    }
                    (calls, _, _) = self.generate(epoch, &mut history, definitions).await?;
                    self.control
                        .react(epoch, Input::Planned(batch, calls.len()))
                        .await?
                }
                Action::Dispatch(base) => self.join(epoch, &mut history, &calls, base).await?,
                Action::Answer => {
                    self.send(Event::Answering)?;
                    let (_, text, limited) = self.generate(epoch, &mut history, &[]).await?;
                    if text.trim().is_empty() {
                        return Err(Error::Empty.into());
                    }
                    if limited {
                        self.send(Event::Length)?;
                    }
                    history.push(json!({"role":"assistant","content":text}));
                    history
                        .compact(self.config.max_context_bytes)
                        .map_err(|_| Error::Context)?;
                    self.control.react(epoch, Input::Finish).await?
                }
                Action::Commit => return Ok(history),
                _ => return Err(Error::Controller.into()),
            };
        }
    }

    async fn stopped(&mut self, epoch: u8) -> Result<Option<History>, Error> {
        self.control.react(epoch, Input::StopDrained).await?;
        self.send(Event::Stopped)?;
        Ok(None)
    }

    async fn run(
        &mut self,
        history: &History,
        mut prompt: String,
    ) -> Result<Option<History>, Error> {
        self.send(Event::Started)?;
        let definitions = if self.config.max_tool_rounds > 0 {
            self.tools.definitions()
        } else {
            vec![]
        };
        let rounds = if definitions.is_empty() {
            0
        } else {
            self.config.max_tool_rounds
        };
        let mut grant = self.control.react(1, Input::Start(rounds)).await?;
        loop {
            let epoch = grant.epoch;
            let mut working = history.fork();
            working.push(json!({"role":"user","content":prompt}));
            // Returning from drive drops the sole provider stream or tool future.
            // Drained means local detachment. The server owns GPU retirement.
            match self.drive(grant, working, &definitions).await {
                Ok(updated) => {
                    self.send(Event::Done)?;
                    return Ok(Some(updated));
                }
                Err(Interrupt::Fail(error)) => {
                    if error != Error::Controller {
                        self.control.react(epoch, Input::Failure).await?;
                    }
                    return Err(error);
                }
                Err(Interrupt::Stop) => return self.stopped(epoch).await,
                Err(Interrupt::Steer(correction)) => {
                    // Stop can supersede an accepted steer before it takes effect.
                    // DrainSteer fences duplicate steers. Check again after each
                    // rejection without yielding or letting a flood starve the turn.
                    for _ in 0..self.commands.max_capacity() {
                        match self.commands.try_recv() {
                            Ok(Command::Stop) => {
                                self.control.react(epoch, Input::Stop).await?;
                                return self.stopped(epoch).await;
                            }
                            Ok(Command::Steer(_)) => self.send(Event::SteerRejected)?,
                            Err(_) => break,
                        }
                    }
                    grant = self.control.react(epoch, Input::SteerDrained).await?;
                    prompt.push_str("\n\nCorrection: ");
                    prompt.push_str(&correction);
                }
            }
        }
    }
}

/// Every turn owns a new command channel. Never route late input to a subsequent turn.
/// The callback must be nonblocking. False disconnects the consumer.
pub async fn run_turn(
    config: &Config,
    history: &History,
    prompt: String,
    tools: &dyn Tools,
    commands: &mut mpsc::Receiver<Command>,
    mut emit: impl FnMut(Event) -> bool + Send,
) -> Result<Option<History>, Error> {
    if !(1..=8192).contains(&config.max_tokens)
        || !(1..=2048).contains(&config.plan_tokens)
        || !(1..=1048576).contains(&config.max_context_bytes)
        || config.max_tool_rounds > 2
        || !(1..=600000).contains(&config.timeout.as_millis())
        || config.model.trim().is_empty()
        || prompt.trim().is_empty()
        || prompt.len() > config.max_context_bytes
    {
        return Err(Error::Config);
    }
    let mut turn = Turn {
        config,
        tools,
        commands,
        emit: &mut emit,
        deadline: Instant::now() + config.timeout,
        provider: ProviderClient::new(&config.base_url)?,
        control: Controller::start(&config.controller)?,
    };
    let result = turn.run(history, prompt).await;
    turn.control.close().await;
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::sync::Notify;

    struct Reordered(Notify);
    #[async_trait]
    impl Tools for Reordered {
        fn definitions(&self) -> Vec<Value> {
            vec![]
        }
        async fn call(&self, name: &str, _: Value) -> Result<String, ()> {
            if name == "slow" {
                self.0.notified().await;
                return Ok("first".to_owned());
            }
            self.0.notify_one();
            Err(())
        }
    }

    #[tokio::test]
    async fn later_failure_does_not_cancel_or_overtake_earlier_result() {
        let calls = ["slow", "fast"].map(|name| Call {
            id: format!("id-{name}"),
            name: name.to_owned(),
            arguments: json!({}),
        });
        let tools = Reordered(Notify::new());
        let results = tokio::time::timeout(Duration::from_secs(1), tools.batch(&calls))
            .await
            .unwrap();
        assert_eq!(results, [Ok("first".to_owned()), Err(())]);
    }
}
