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
    controller::{Controller, Op},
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
    async fn wait<T>(&mut self, future: impl Future<Output = T>) -> Result<T, Interrupt> {
        tokio::pin!(future);
        loop {
            tokio::select! {
                biased;
                _ = sleep_until(self.deadline) => return Err(Error::Timeout.into()),
                Some(command) = self.commands.recv() => match command {
                    Command::Stop => {
                        self.control.step(Op::Stop, 0, 5).await?;
                        return Err(Interrupt::Stop);
                    }
                    Command::Steer(text) => {
                        if text.trim().is_empty()
                            || text.len() > self.config.max_context_bytes
                            || !self.control.attempt(Op::Steer, 0, 4).await?
                        {
                            self.send(Event::SteerRejected)?;
                            continue;
                        }
                        if self.send(Event::SteerAccepted).is_err() {
                            self.control.step(Op::Stop, 0, 5).await?;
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
            let chunk = self.wait(stream.next()).await?.ok_or(Error::Provider)??;
            match chunk {
                Chunk::Planning => self.send(Event::Planning)?,
                Chunk::Text(delta) => {
                    self.control.step(Op::Publish, 0, 3).await?;
                    text.push_str(&delta);
                    self.send(Event::Delta(delta))?;
                }
                Chunk::Reasoning(delta) => {
                    self.control.step(Op::Publish, 0, 3).await?;
                    self.send(Event::Reasoning(delta))?;
                }
                Chunk::ReasoningDone => self.send(Event::ReasoningDone)?,
                Chunk::End { calls, limited } => return Ok((calls, text, limited)),
            }
        }
    }

    async fn join(
        &mut self,
        history: &mut History,
        calls: &[Call],
        round: usize,
    ) -> Result<(), Interrupt> {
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
        let results = self.wait(tools.batch(calls)).await?;
        if results.len() != calls.len() {
            return Err(Error::Tools.into());
        }
        for (index, (call, result)) in calls.iter().zip(results).enumerate() {
            self.control
                .step(
                    Op::Tool,
                    4 * round + index,
                    if index + 1 == calls.len() { 3 } else { 2 },
                )
                .await?;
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
        Ok(())
    }

    async fn epoch(
        &mut self,
        mut history: History,
        definitions: &[Value],
        steered: bool,
    ) -> Result<History, Interrupt> {
        history
            .compact(self.config.max_context_bytes)
            .map_err(|_| Error::Context)?;
        if steered {
            self.send(Event::SteerApplied)?;
        }
        if !definitions.is_empty() {
            for round in 0..self.config.max_tool_rounds as usize {
                if round > 0 {
                    self.control.step(Op::FollowUp, 0, 1).await?;
                }
                let (calls, _, _) = self.generate(&mut history, definitions).await?;
                self.control
                    .step(Op::Plan, calls.len(), if calls.is_empty() { 3 } else { 2 })
                    .await?;
                if calls.is_empty() {
                    break;
                }
                self.join(&mut history, &calls, round).await?;
            }
        }
        self.send(Event::Answering)?;
        let (_, text, limited) = self.generate(&mut history, &[]).await?;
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
        Ok(history)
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
        let plan = !definitions.is_empty();
        let mut steered = false;
        loop {
            self.control
                .step(Op::Begin, usize::from(plan), if plan { 1 } else { 3 })
                .await?;
            let mut working = history.fork();
            working.push(json!({"role":"user","content":prompt}));
            // Return from epoch drops the sole provider stream or batch future before
            // local quiescence. Device work remains owned by the inference service.
            match self.epoch(working, &definitions, steered).await {
                Ok(updated) => {
                    self.control.step(Op::Finish, 0, 6).await?;
                    self.send(Event::Done)?;
                    return Ok(Some(updated));
                }
                Err(Interrupt::Fail(error)) => {
                    if error != Error::Controller {
                        self.control.step(Op::Failure, 0, 6).await?;
                    }
                    return Err(error);
                }
                Err(Interrupt::Stop) => {
                    self.control.step(Op::Quiescent, 0, 6).await?;
                    self.send(Event::Stopped)?;
                    return Ok(None);
                }
                Err(Interrupt::Steer(correction)) => {
                    // Stop can supersede an accepted steer before it takes effect.
                    for _ in 0..self.commands.len() {
                        match self.commands.try_recv() {
                            Ok(Command::Stop) => {
                                self.control.step(Op::Stop, 0, 5).await?;
                                self.control.step(Op::Quiescent, 0, 6).await?;
                                self.send(Event::Stopped)?;
                                return Ok(None);
                            }
                            Ok(Command::Steer(_)) => self.send(Event::SteerRejected)?,
                            Err(_) => break,
                        }
                    }
                    self.control.step(Op::Quiescent, 0, 0).await?;
                    prompt.push_str("\n\nCorrection: ");
                    prompt.push_str(&correction);
                    steered = true;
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
