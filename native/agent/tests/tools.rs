//! Run with RATTLE_AGENT_CONTROLLER pointing to the protocol binary.
use std::{
    future::pending,
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

use async_trait::async_trait;
use rattle_agent::{Command, Config, Event, History, Tools, run_turn};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::TcpListener,
    sync::mpsc,
    time::timeout,
};

struct InFlight<'a>(&'a AtomicBool);

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

struct Stalled {
    input: mpsc::Sender<Command>,
    dropped: AtomicBool,
    stop: bool,
}

#[async_trait]
impl Tools for Stalled {
    fn definitions(&self) -> Vec<Value> {
        vec![json!({"type":"function","function":{"name":"stall"}})]
    }

    async fn call(&self, _: &str, arguments: Value) -> Result<String, ()> {
        if let Some(result) = arguments["result"].as_str() {
            return Ok(result.to_owned());
        }
        let _guard = InFlight(&self.dropped);
        self.input
            .try_send(Command::Steer("corrected".into()))
            .unwrap();
        if self.stop {
            self.input
                .try_send(Command::Steer("duplicate".into()))
                .unwrap();
        }
        pending().await
    }
}

async fn response(listener: &TcpListener, delta: Value, reason: &str) -> Value {
    let (socket, _) = listener.accept().await.unwrap();
    let mut reader = BufReader::new(socket);
    let mut length = None;
    let mut bearer = false;
    loop {
        let mut line = String::new();
        assert_ne!(reader.read_line(&mut line).await.unwrap(), 0);
        if line == "\r\n" {
            break;
        }
        if let Some((key, value)) = line.split_once(':') {
            if key.eq_ignore_ascii_case("content-length") {
                length = Some(value.trim().parse::<usize>().unwrap());
            }
            if key.eq_ignore_ascii_case("authorization") {
                bearer = value.trim() == "Bearer synthetic-fixture";
            }
        }
    }
    assert!(bearer);
    let mut body = vec![0u8; length.unwrap()];
    reader.read_exact(&mut body).await.unwrap();
    let event = json!({"choices":[{"index":0,"delta":delta,"finish_reason":reason}]});
    let output = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {event}\n\ndata: [DONE]\n\n"
    );
    reader.get_mut().write_all(output.as_bytes()).await.unwrap();
    serde_json::from_slice(&body).unwrap()
}

async fn interrupt(stop: bool, after_committed_batch: bool) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let config = Config {
        controller: std::env::var_os("RATTLE_AGENT_CONTROLLER").unwrap().into(),
        base_url: format!("http://{}/v1", listener.local_addr().unwrap()),
        bearer: Some("synthetic-fixture".into()),
        timeout: Duration::from_secs(3),
        model: "fixture".into(),
        plan_tokens: 32,
        max_tokens: 64,
        max_context_bytes: 4096,
        max_tool_rounds: 2,
        plan_extra: Value::Null,
        answer_extra: Value::Null,
    };
    let (input, mut commands) = mpsc::channel(2);
    let tools = Stalled {
        input,
        dropped: AtomicBool::new(false),
        stop,
    };
    let provider = async {
        let stalled = json!({
            "index":0,"type":"function","id":"stalled",
            "function":{"name":"stall","arguments":"{}"}
        });
        let request = if after_committed_batch {
            let completed = json!({
                "index":0,"type":"function","id":"completed",
                "function":{"name":"stall","arguments":r#"{"result":"old result"}"#}
            });
            let first = response(&listener, json!({"tool_calls":[completed]}), "tool_calls").await;
            assert_eq!(first["max_tokens"], 32);
            let request = response(&listener, json!({"tool_calls":[stalled]}), "tool_calls").await;
            let messages = request["messages"].as_array().unwrap();
            assert_eq!(messages.len(), 3);
            assert_eq!(messages[1]["tool_calls"][0]["id"], "completed");
            assert_eq!(
                messages[2],
                json!({"role":"tool","tool_call_id":"completed","content":"old result"})
            );
            request
        } else {
            response(&listener, json!({"tool_calls":[stalled]}), "tool_calls").await
        };
        assert_eq!(request["max_tokens"], 32);
        if stop {
            return;
        }
        let replaced = response(&listener, json!({}), "stop").await;
        assert!(tools.dropped.load(Ordering::SeqCst));
        let messages = replaced["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 1);
        assert!(
            messages[0]["content"]
                .as_str()
                .unwrap()
                .contains("corrected")
        );
        let answer = response(&listener, json!({"content":"new"}), "stop").await;
        assert_eq!(answer["messages"], replaced["messages"]);
        assert_eq!(answer["max_tokens"], 64);
    };
    let mut events = Vec::new();
    let history = History::default();
    let run = run_turn(
        &config,
        &history,
        "original".into(),
        &tools,
        &mut commands,
        |event| {
            // Queue Stop after the drain started, precisely when the duplicate
            // was rejected. A snapshot of the original queue length misses it.
            if stop && matches!(event, Event::SteerRejected) {
                tools.input.try_send(Command::Stop).unwrap();
            }
            if matches!(event, Event::SteerApplied | Event::Stopped) {
                assert!(tools.dropped.load(Ordering::SeqCst));
            }
            events.push(event);
            true
        },
    );
    let (result, ()) = timeout(Duration::from_secs(5), async {
        tokio::join!(run, provider)
    })
    .await
    .unwrap();
    assert!(tools.dropped.load(Ordering::SeqCst));
    assert!(history.messages().is_empty());
    if after_committed_batch {
        assert!(matches!(
            events.as_slice(),
            [
                Event::Started,
                Event::Planning,
                Event::Tools(1),
                Event::Tool(0, true),
                Event::Planning,
                Event::Tools(1),
                Event::SteerAccepted,
                Event::SteerApplied,
                Event::Planning,
                Event::Answering,
                Event::Delta(text),
                Event::Done
            ] if text == "new"
        ));
    } else {
        assert!(!events.iter().any(|e| matches!(e, Event::Tool(..))));
    }
    if stop {
        assert!(result.unwrap().is_none());
        assert!(matches!(
            events.as_slice(),
            [
                ..,
                Event::SteerAccepted,
                Event::SteerRejected,
                Event::Stopped
            ]
        ));
    } else {
        let updated = result.unwrap().unwrap();
        assert_eq!(updated.messages().len(), 2);
        assert_eq!(
            updated.messages()[1],
            json!({"role":"assistant","content":"new"})
        );
        assert!(matches!(
            events.as_slice(),
            [
                ..,
                Event::SteerAccepted,
                Event::SteerApplied,
                Event::Planning,
                Event::Answering,
                Event::Delta(_),
                Event::Done
            ]
        ));
    }
}

#[tokio::test]
#[ignore = "requires RATTLE_AGENT_CONTROLLER"]
async fn steer_drops_stalled_tool_before_new_epoch() {
    interrupt(false, false).await;
}

#[tokio::test]
#[ignore = "requires RATTLE_AGENT_CONTROLLER"]
async fn steer_during_second_tool_batch_discards_first_batch_history() {
    interrupt(false, true).await;
}

#[tokio::test]
#[ignore = "requires RATTLE_AGENT_CONTROLLER"]
async fn stop_supersedes_steer_during_tool_drain() {
    interrupt(true, false).await;
}

#[tokio::test]
#[ignore = "requires RATTLE_AGENT_CONTROLLER"]
async fn terminal_status_allows_immediate_fork_and_switch() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mut child = tokio::process::Command::new(env!("CARGO_BIN_EXE_rattle-agent"))
        .arg("--controller")
        .arg(std::env::var_os("RATTLE_AGENT_CONTROLLER").unwrap())
        .arg("--base-url")
        .arg(format!("http://{}/v1", listener.local_addr().unwrap()))
        .args([
            "--model",
            "fixture",
            "--no-tools",
            "--api-key-env",
            "AGENT_FIXTURE",
        ])
        .env_clear()
        .env("AGENT_FIXTURE", "synthetic-fixture")
        .stdin(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let mut status = BufReader::new(child.stderr.take().unwrap()).lines();
    let mut input = child.stdin.take().unwrap();
    timeout(Duration::from_secs(5), async {
        assert_eq!(status.next_line().await.unwrap().unwrap(), "ready");
        for (cmd, branch, prompt, expected) in [
            ("", "main", "first", 1),
            ("/fork next\n", "next", "branch", 3),
            ("/switch main\n", "main", "back", 3),
        ] {
            if !cmd.is_empty() {
                input.write_all(cmd.as_bytes()).await.unwrap();
                assert_eq!(
                    status.next_line().await.unwrap().unwrap(),
                    format!("branch {branch}")
                );
            }
            input
                .write_all(format!("{prompt}\n").as_bytes())
                .await
                .unwrap();
            let request = response(&listener, json!({"content":"ok"}), "stop").await;
            let messages = request["messages"].as_array().unwrap();
            assert_eq!(messages.len(), expected);
            assert_eq!(messages.last().unwrap()["content"], prompt);
            if expected > 1 {
                assert_eq!(messages[0]["content"], "first");
            }
            for want in ["started", "answering", "done"] {
                assert_eq!(status.next_line().await.unwrap().unwrap(), want);
            }
        }
        input.write_all(b"/quit\n").await.unwrap();
        let output = child.wait_with_output().await.unwrap();
        assert!(output.status.success());
        assert_eq!(output.stdout, b"ok\nok\nok\n");
    })
    .await
    .unwrap();
}
