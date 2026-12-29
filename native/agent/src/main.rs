use std::{
    collections::{HashMap, VecDeque},
    io::{self, BufRead, Read, Write},
    path::PathBuf,
    process::ExitCode,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use clap::Parser;
use rattle_agent::{Command, Config, Event, History, Tools, run_turn};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot};

#[derive(Parser)]
#[command(
    about = "Stream an answer or start a local agent session",
    after_help = "Interactive commands: /steer TEXT, /stop, /fork NAME, /switch NAME, /quit"
)]
struct Args {
    #[arg(long)]
    controller: PathBuf,
    /// OpenAI-compatible API base including /v1
    #[arg(long)]
    base_url: String,
    #[arg(long)]
    model: String,
    /// Environment variable containing an optional provider bearer token
    #[arg(long)]
    api_key_env: Option<String>,
    /// Run once instead of accepting lines from stdin
    #[arg(long)]
    prompt: Option<String>,
    #[arg(long, default_value_t = 60000)]
    timeout_ms: u64,
    #[arg(long, default_value_t = 512)]
    max_tokens: u32,
    #[arg(long, default_value_t = 256)]
    plan_tokens: u32,
    #[arg(long, default_value_t = 65536)]
    max_context_bytes: usize,
    #[arg(long)]
    no_tools: bool,
}

struct Calculator;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Expression {
    op: String,
    a: i64,
    b: i64,
}

#[async_trait]
impl Tools for Calculator {
    fn definitions(&self) -> Vec<Value> {
        vec![json!({
            "type":"function","function":{
                "name":"calculator","description":"Evaluate a signed 64-bit integer expression.",
                "parameters":{
                    "type":"object","additionalProperties":false,
                    "properties":{
                        "op":{"type":"string","enum":["add","subtract","multiply"]},
                        "a":{"type":"integer"},"b":{"type":"integer"}
                    },"required":["op","a","b"]
                }
            }
        })]
    }

    async fn call(&self, name: &str, arguments: Value) -> Result<String, ()> {
        if name != "calculator" {
            return Err(());
        }
        let Expression { op, a, b } = serde_json::from_value(arguments).map_err(|_| ())?;
        let result = match op.as_str() {
            "add" => a.checked_add(b),
            "subtract" => a.checked_sub(b),
            "multiply" => a.checked_mul(b),
            _ => None,
        }
        .ok_or(())?;
        Ok(result.to_string())
    }
}

type Sink = (mpsc::Sender<String>, oneshot::Receiver<bool>);

fn writer(mut stream: impl Write + Send + 'static) -> Sink {
    let (tx, mut rx) = mpsc::channel::<String>(128);
    let (done, closed) = oneshot::channel();
    std::thread::spawn(move || {
        while let Some(text) = rx.blocking_recv() {
            if stream
                .write_all(text.as_bytes())
                .and_then(|_| stream.flush())
                .is_err()
            {
                let _ = done.send(false);
                return;
            }
        }
        let _ = done.send(true);
    });
    (tx, closed)
}

struct Output {
    stdout: Sink,
    stderr: Sink,
    failed: AtomicBool,
}

impl Output {
    fn send(&self, sink: &Sink, text: String) {
        if sink.0.try_send(text).is_err() {
            self.failed.store(true, Ordering::Relaxed);
        }
    }

    fn status(&self, line: impl AsRef<str>) {
        self.send(&self.stderr, format!("{}\n", line.as_ref()));
    }

    fn failed(&self) -> bool {
        self.failed.load(Ordering::Relaxed)
    }

    async fn finish(self) -> bool {
        let (out, stdout) = self.stdout;
        let (err, stderr) = self.stderr;
        drop((out, err));
        let drained = async { stdout.await == Ok(true) && stderr.await == Ok(true) };
        matches!(
            tokio::time::timeout(Duration::from_millis(500), drained).await,
            Ok(true)
        ) && !self.failed.into_inner()
    }

    fn publish(&self) -> impl FnMut(Event) -> bool + Send {
        let mut partial = false;
        move |event| {
            if partial && matches!(event, Event::SteerAccepted | Event::Done | Event::Stopped) {
                self.send(&self.stdout, "\n".into());
                partial = false;
            }
            match event {
                Event::Started => self.status("started"),
                Event::Planning => self.status("planning"),
                Event::Tools(n) => self.status(format!("tools {n}")),
                Event::Tool(i, ok) => {
                    self.status(format!("tool {i} {}", if ok { "ok" } else { "failed" }))
                }
                Event::Answering => self.status("answering"),
                Event::Reasoning(_) | Event::ReasoningDone => {}
                Event::Delta(mut text) => {
                    text.retain(|c| !c.is_control() || matches!(c, '\n' | '\t'));
                    partial = true;
                    self.send(&self.stdout, text);
                }
                Event::SteerAccepted => self.status("steer accepted"),
                Event::SteerApplied => self.status("steer applied"),
                Event::SteerRejected => self.status("steer rejected"),
                Event::Length => self.status("length"),
                // Idle commands become valid only once the controller exits.
                Event::Done | Event::Stopped => {}
            }
            !self.failed()
        }
    }
}

struct Line {
    turn: u64,
    text: Option<String>,
}

impl Line {
    fn for_turn(&self, active: u64) -> Option<&str> {
        let text = self.text.as_deref()?.trim();
        if text.starts_with('/') && text != "/quit" && self.turn != active {
            return None;
        }
        Some(text)
    }
}

fn read_lines(mut input: impl BufRead, active: &AtomicU64, tx: mpsc::Sender<Line>) {
    const LIMIT: u64 = 65537;
    loop {
        let mut text = String::new();
        let n = input.by_ref().take(LIMIT).read_line(&mut text);
        // Tag completed input before a full queue or the next turn can delay dispatch.
        let turn = active.load(Ordering::Acquire);
        match n {
            Ok(0) => break,
            Ok(n) if (n as u64) < LIMIT => {
                if tx
                    .blocking_send(Line {
                        turn,
                        text: Some(text),
                    })
                    .is_err()
                {
                    break;
                }
            }
            _ => {
                let _ = tx.blocking_send(Line { turn, text: None });
                break;
            }
        }
    }
}

fn input(active: Arc<AtomicU64>) -> mpsc::Receiver<Line> {
    let (tx, rx) = mpsc::channel(8);
    std::thread::spawn(move || read_lines(io::stdin().lock(), &active, tx));
    rx
}
fn branch(
    out: &Output,
    line: &str,
    current: &mut String,
    histories: &mut HashMap<String, History>,
) {
    let Some((command, name)) = line.split_once(' ') else {
        out.status("unknown command");
        return;
    };
    if name.is_empty()
        || name.len() > 32
        || !name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
    {
        out.status("invalid branch");
        return;
    }
    match command {
        "/fork" if histories.len() < 16 && !histories.contains_key(name) => {
            histories.insert(name.into(), histories[current].fork());
        }
        "/switch" if histories.contains_key(name) => {}
        _ => {
            out.status("command rejected");
            return;
        }
    }
    *current = name.into();
    out.status(format!("branch {name}"));
}

async fn interactive(config: &Config, out: &Output) {
    let active = Arc::new(AtomicU64::new(0));
    let mut lines = input(active.clone());
    let mut queued = VecDeque::<String>::new();
    let mut histories = HashMap::from([("main".to_string(), History::default())]);
    let mut current = "main".to_string();
    out.status("ready");
    for turn_id in 1..=u64::MAX {
        if out.failed() {
            return;
        }
        let prompt = if let Some(prompt) = queued.pop_front() {
            prompt
        } else {
            let Some(line) = lines.recv().await else {
                break;
            };
            let Some(text) = line.for_turn(0) else {
                out.status("command rejected");
                continue;
            };
            match text {
                "" => continue,
                "/quit" => break,
                command if command.starts_with('/') => {
                    branch(out, command, &mut current, &mut histories);
                    continue;
                }
                text => text.to_string(),
            }
        };
        let (tx, mut commands) = mpsc::channel(8);
        active.store(turn_id, Ordering::Release);
        let history = histories[&current].fork();
        let turn = run_turn(
            config,
            &history,
            prompt,
            &Calculator,
            &mut commands,
            out.publish(),
        );
        tokio::pin!(turn);
        let mut quitting = false;
        let mut stopping = false;
        loop {
            tokio::select! {
                biased;
                result = &mut turn => {
                    active.store(0, Ordering::Release);
                    match result {
                        Ok(Some(updated)) => {
                            histories.insert(current.clone(), updated);
                            out.status("done");
                        }
                        Ok(None) => out.status("stopped"),
                        Err(error) => out.status(format!("error {}",error.code())),
                    }
                    if quitting { return; }
                    break;
                }
                Some(line) = lines.recv(), if !quitting => {
                    let Some(text) = line.for_turn(turn_id) else {
                        out.status("command rejected");
                        continue;
                    };
                    match text {
                        "" => {}
                        cmd @ ("/stop" | "/quit") => {
                            quitting = cmd == "/quit";
                            if !stopping { let _ = tx.try_send(Command::Stop); }
                            stopping = true;
                        }
                        cmd if cmd.starts_with("/steer ") && !stopping && tx.capacity() > 1 => {
                            let _ = tx.try_send(Command::Steer(cmd[7..].to_string()));
                        }
                        cmd if cmd.starts_with('/') => out.status("command rejected"),
                        text if queued.len() < 8 => {
                            queued.push_back(text.to_string());
                            out.status("queued");
                        }
                        _ => out.status("queue full"),
                    }
                }
            }
        }
    }
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> ExitCode {
    let args = Args::parse();
    let out = Output {
        stdout: writer(io::stdout()),
        stderr: writer(io::stderr()),
        failed: AtomicBool::new(false),
    };
    let code = run(args, &out).await;
    if out.finish().await {
        code
    } else {
        ExitCode::FAILURE
    }
}

async fn run(args: Args, out: &Output) -> ExitCode {
    let bearer = if let Some(name) = args.api_key_env {
        let Ok(token) = std::env::var(name) else {
            out.status("error missing provider key");
            return ExitCode::FAILURE;
        };
        if token.is_empty() || !token.bytes().all(|c| c.is_ascii_graphic()) {
            out.status("error invalid provider key");
            return ExitCode::FAILURE;
        }
        Some(token)
    } else {
        None
    };
    let config = Config {
        controller: args.controller,
        base_url: args.base_url,
        model: args.model,
        max_tokens: args.max_tokens,
        plan_tokens: args.plan_tokens,
        max_context_bytes: args.max_context_bytes,
        plan_extra: Value::Null,
        answer_extra: Value::Null,
        bearer,
        timeout: Duration::from_millis(args.timeout_ms),
        max_tool_rounds: if args.no_tools { 0 } else { 2 },
    };
    if let Some(prompt) = args.prompt {
        let (_tx, mut rx) = mpsc::channel(1);
        if let Err(error) = run_turn(
            &config,
            &History::default(),
            prompt,
            &Calculator,
            &mut rx,
            out.publish(),
        )
        .await
        {
            out.status(format!("error {}", error.code()));
            return ExitCode::FAILURE;
        }
        out.status("done");
    } else {
        interactive(&config, out).await;
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queued_controls_cannot_target_the_next_prompt() {
        let active = AtomicU64::new(1);
        let (tx, mut lines) = mpsc::channel(8);
        read_lines(
            &b"second\n/stop\n/steer old\n/quit\n"[..],
            &active,
            tx.clone(),
        );
        active.store(2, Ordering::Release);
        read_lines(&b"/steer new\n/stop\n"[..], &active, tx);
        let mut next = || lines.try_recv().unwrap().for_turn(2).map(str::to_owned);
        assert_eq!(next().as_deref(), Some("second"));
        assert_eq!(next(), None);
        assert_eq!(next(), None);
        assert_eq!(next().as_deref(), Some("/quit"));
        assert_eq!(next().as_deref(), Some("/steer new"));
        assert_eq!(next().as_deref(), Some("/stop"));
    }

    #[tokio::test]
    async fn a_stalled_writer_bounds_buffering_and_shutdown() {
        struct Blocked(std::sync::mpsc::Receiver<()>);
        impl Write for Blocked {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                let _ = self.0.recv_timeout(Duration::from_secs(3));
                Ok(bytes.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let (release, stall) = std::sync::mpsc::channel();
        let output = Output {
            stdout: writer(Blocked(stall)),
            stderr: writer(io::sink()),
            failed: AtomicBool::new(false),
        };
        {
            let mut publish = output.publish();
            assert!(publish(Event::Delta("first".into())));
            assert!((0..130).any(|_| !publish(Event::Delta("more".into()))));
        }
        assert!(
            !tokio::time::timeout(Duration::from_secs(1), output.finish())
                .await
                .unwrap()
        );
        drop(release);
    }
}
