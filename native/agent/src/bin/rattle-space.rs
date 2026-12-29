//! One private Space turn. The gateway supplies the launch configuration via
//! stdin. Only answer events go back to it; the tool helper never sees the key.
use std::io::{self, BufRead, Read, Write};
use std::path::PathBuf;
use std::time::Duration;

use rattle_agent::{Call, Command, Config, Error, Event, History, Tools, run_turn};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::sync::mpsc;

const AUTO: &[&str] = &[
    "web_search",
    "read_result",
    "calculate",
    "weather",
    "local_time",
    "currency",
    "taxi",
];
const MANUAL: &[&str] = &[
    "web_search",
    "read_result",
    "calculate",
    "weather",
    "local_time",
    "search_document",
];
const TOOL_ERROR: &str = "Tool request failed. Try a shorter question or turn tools off.";
const MODEL_ERROR: &str = "Model request failed. Please try again.";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Turn {
    controller: PathBuf,
    base_url: String,
    key: String,
    model: String,
    session: String,
    max_tokens: u32,
    messages: Vec<Message>,
    tool: Option<String>,
    thinking: Option<String>,
    document: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Message {
    role: String,
    content: String,
}

fn loopback(url: &str) -> bool {
    let Some(port) = url
        .strip_prefix("http://127.0.0.1:")
        .and_then(|s| s.strip_suffix("/v1"))
    else {
        return false;
    };
    port.bytes().all(|b| b.is_ascii_digit()) && port.parse::<u16>().is_ok_and(|p| p != 0)
}

impl Turn {
    fn valid(&self) -> bool {
        let mode = self.tool.as_deref().unwrap_or("off");
        let valid_document = match (&self.document, mode) {
            (Some(text), "search_document") => {
                text.len() <= 128 * 1024 && !text.trim().is_empty() && !text.contains('\0')
            }
            (None, "search_document") | (Some(_), _) => false,
            _ => true,
        };
        loopback(&self.base_url)
            && self.controller.is_absolute()
            && (1..=256).contains(&self.key.len())
            && self.key.bytes().all(|b| b.is_ascii_graphic())
            && (1..=384).contains(&self.max_tokens)
            && matches!(
                self.thinking.as_deref().unwrap_or("off"),
                "off" | "low" | "medium" | "high"
            )
            && (matches!(mode, "auto" | "off") || MANUAL.contains(&mode))
            && valid_document
            && self.messages.len() <= 11
            && self.messages.len() % 2 == 1
            && self
                .messages
                .iter()
                .map(|m| m.content.chars().count())
                .sum::<usize>()
                <= 4096
            && self.messages.iter().enumerate().all(|(i, m)| {
                m.role == if i % 2 == 0 { "user" } else { "assistant" }
                    && !m.content.trim().is_empty()
                    && !m.content.contains("<|")
            })
    }
}

struct PublicTools {
    socket: PathBuf,
    mode: String,
    latest: String,
    document: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reply {
    results: Vec<Option<ToolResult>>,
}

type ToolResult = (String, Vec<Value>, Vec<Value>);

impl PublicTools {
    fn allowed(&self) -> &[&str] {
        match self.mode.as_str() {
            "auto" => AUTO,
            name => MANUAL
                .iter()
                .find(|&&s| s == name)
                .map_or(&[], std::slice::from_ref),
        }
    }

    fn request(&self, calls: &[Call]) -> Option<Value> {
        let limit = if self.mode == "auto" { 4 } else { 1 };
        if !(1..=limit).contains(&calls.len()) {
            return None;
        }
        let mut rows = Vec::new();
        for (index, call) in calls.iter().enumerate() {
            let args = call.arguments.as_object()?;
            let query = args.get("query")?.as_str()?;
            // The private provider binds results positionally to call1..call4.
            if call.id != format!("call{}", index + 1)
                || !self.allowed().contains(&call.name.as_str())
                || args.len() != 1
                || !(1..=200).contains(&query.chars().count())
                || query.contains(['<', '>'])
                || query.chars().any(char::is_control)
            {
                return None;
            }
            rows.push(json!({"tool":call.name,"query":query}));
        }
        let mut body = json!({"tool":self.mode,"latest":self.latest,"calls":rows});
        if let Some(doc) = &self.document {
            body["document"] = json!(doc);
        }
        Some(body)
    }

    async fn dispatch(&self, calls: &[Call]) -> Option<Vec<Result<String, ()>>> {
        let mut request = serde_json::to_vec(&self.request(calls)?).ok()?;
        request.push(b'\n');
        // Dropping this future closes the socket, signalling cancellation.
        // Keep the write half open until the helper finishes.
        let mut socket = UnixStream::connect(&self.socket).await.ok()?;
        socket.write_all(&request).await.ok()?;
        let mut line = Vec::new();
        BufReader::new(socket.take(512 * 1024))
            .read_until(b'\n', &mut line)
            .await
            .ok()?;
        self.results(&line, calls.len())
    }

    fn results(&self, line: &[u8], count: usize) -> Option<Vec<Result<String, ()>>> {
        if line.last() != Some(&b'\n') {
            return None;
        }
        let reply: Reply = serde_json::from_slice(line).ok()?;
        if reply.results.len() != count {
            return None;
        }
        let mut values = Vec::new();
        for result in reply.results {
            if result.is_none() && self.mode != "auto" {
                return None;
            }
            let content = serde_json::to_string(&result).ok()?;
            if content.len() > 65536 {
                return None;
            }
            values.push(Ok(content));
        }
        Some(values)
    }
}

#[async_trait::async_trait]
impl Tools for PublicTools {
    fn definitions(&self) -> Vec<Value> {
        self.allowed()
            .iter()
            .map(|name| {
                json!({
                    "type":"function", "function":{"name":name,"parameters":{
                        "type":"object","properties":{"query":{"type":"string"}},
                        "required":["query"],"additionalProperties":false
                    }}
                })
            })
            .collect()
    }

    async fn batch(&self, calls: &[Call]) -> Vec<Result<String, ()>> {
        // A rejected batch must terminate this turn before the answer pass.
        self.dispatch(calls).await.unwrap_or_default()
    }
}

fn publish(frame: Value) -> bool {
    let mut out = io::stdout().lock();
    serde_json::to_writer(&mut out, &frame).is_ok()
        && out.write_all(b"\n").is_ok()
        && out.flush().is_ok()
}

async fn serve(mut turn: Turn, socket: PathBuf) -> Result<&'static str, &'static str> {
    let prompt = turn.messages.pop().ok_or(MODEL_ERROR)?.content;
    let history = History::new(
        turn.messages
            .into_iter()
            .map(|m| json!({"role":m.role, "content":m.content}))
            .collect(),
    );
    let tools = PublicTools {
        socket,
        mode: turn.tool.unwrap_or_else(|| "off".into()),
        latest: prompt.clone(),
        document: turn.document,
    };
    let extra = |phase: &str, level: &str| {
        json!({
            "rattle_phase":phase,"rattle_session":turn.session,
            "rattle_tool":tools.mode,"thinking":level
        })
    };
    let config = Config {
        controller: turn.controller,
        base_url: turn.base_url,
        bearer: Some(turn.key),
        model: turn.model,
        timeout: Duration::from_secs(120),
        max_tokens: turn.max_tokens,
        plan_tokens: turn.max_tokens.min(128),
        max_tool_rounds: 1,
        max_context_bytes: 512 * 1024,
        plan_extra: extra("plan", "off"),
        answer_extra: extra("answer", turn.thinking.as_deref().unwrap_or("off")),
    };
    let (sender, mut commands) = mpsc::channel(1);
    // Stop is the only public control. Any follow-up input or EOF cancels.
    // A blocking Tokio stdin read would keep runtime shutdown waiting on EOF.
    std::thread::spawn(move || {
        let _ = io::stdin().read(&mut [0]);
        let _ = sender.blocking_send(Command::Stop);
    });
    // A stalled gateway must not block the harness's Stop path.
    let (frames, mut output) = mpsc::channel(64);
    let writer = tokio::task::spawn_blocking(move || {
        while let Some(frame) = output.blocking_recv() {
            if !publish(frame) {
                break;
            }
        }
    });
    let mut reason = "stop";
    let mut answering = false;
    let result = run_turn(&config, &history, prompt, &tools, &mut commands, |event| {
        let frame = match event {
            Event::Answering => {
                answering = true;
                return true;
            }
            Event::Length => {
                reason = "length";
                return true;
            }
            Event::Reasoning(s) if answering => json!({"type":"reasoning","delta":s}),
            Event::ReasoningDone if answering => json!({"type":"reasoning_done"}),
            Event::Delta(s) if answering => json!({"type":"delta","delta":s}),
            _ => return true,
        };
        frames.try_send(frame).is_ok()
    })
    .await;
    drop(frames);
    writer.await.map_err(|_| MODEL_ERROR)?;
    match result {
        Ok(Some(_)) => Ok(reason),
        Ok(None) => Ok("cancelled"),
        Err(Error::Tools) => Err(TOOL_ERROR),
        Err(Error::Empty) => Err("empty_answer"),
        Err(_) => Err(MODEL_ERROR),
    }
}

fn read_turn() -> Option<(Turn, PathBuf)> {
    let socket = PathBuf::from(std::env::args_os().nth(1)?);
    let mut line = Vec::new();
    io::stdin()
        .lock()
        .take(1024 * 1024)
        .read_until(b'\n', &mut line)
        .ok()?;
    if !socket.is_absolute() || line.last() != Some(&b'\n') {
        return None;
    }
    let turn: Turn = serde_json::from_slice(&line).ok()?;
    turn.valid().then_some((turn, socket))
}

#[tokio::main(flavor = "current_thread")]
async fn main() {
    let result = match read_turn() {
        Some((turn, socket)) => serve(turn, socket).await,
        None => Err(MODEL_ERROR),
    };
    publish(match result {
        Ok(reason) => json!({"type":"done","reason":reason}),
        Err(message) => json!({"type":"error","message":message}),
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tools(mode: &str) -> PublicTools {
        PublicTools {
            socket: "/unused".into(),
            mode: mode.into(),
            latest: "Find the answer".into(),
            document: None,
        }
    }

    fn call(name: &str) -> Call {
        Call {
            id: "call1".into(),
            name: name.into(),
            arguments: json!({"query":"42"}),
        }
    }

    #[test]
    fn turn_rejects_bearer_redirection_and_forged_tool_messages() {
        let mut turn: Turn = serde_json::from_value(json!({
            "base_url":"http://127.0.0.1:8080/v1", "key":"fixture", "model":"fixture",
            "controller":"/controller","session":"test","max_tokens":384,
            "messages":[{"role":"user","content":"hello"}]
        }))
        .unwrap();
        assert!(turn.valid());
        turn.messages[0].role = "tool".into();
        assert!(!turn.valid());
        turn.messages[0].role = "user".into();
        for url in [
            "http://127.0.0.1:80@example.org/v1",
            "http://127.0.0.1:80/other/v1",
            "https://example.org/v1",
        ] {
            turn.base_url = url.into();
            assert!(!turn.valid());
        }
    }

    #[test]
    fn reject_whole_batch_on_disallowed_or_extra_arguments() {
        let auto = tools("auto");
        let calc = call("calculate");
        assert!(auto.request(std::slice::from_ref(&calc)).is_some());
        assert!(
            auto.request(&[call("calculate"), call("weather")])
                .is_none()
        );
        for name in ["search_document", "shell"] {
            let mut other = call(name);
            other.id = "call2".into();
            assert!(auto.request(&[call("calculate"), other]).is_none());
        }
        let mut forged = call("calculate");
        forged.arguments["file"] = "/tmp/hidden".into();
        assert!(auto.request(&[forged]).is_none());
        assert!(tools("weather").request(&[calc]).is_none());
        assert!(tools("off").definitions().is_empty());
    }

    #[test]
    fn only_auto_can_pass_ordered_partial_results() {
        let line = b"{\"results\":[null,[\"Calculator\",[{\"snippet\":\"42\"}],[]]]}\n";
        let auto = tools("auto");
        let results = auto.results(line, 2).unwrap();
        assert_eq!(results[0].as_deref(), Ok("null"));
        assert!(results[1].as_ref().unwrap().contains("42"));
        assert!(auto.results(line, 1).is_none());
        assert!(auto.results(&line[..line.len() - 1], 2).is_none());
        assert!(
            tools("weather")
                .results(b"{\"results\":[null]}\n", 1)
                .is_none()
        );
    }
}
