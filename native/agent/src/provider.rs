//! OpenAI-compatible chat SSE. Buffer tool deltas until a matching finish and [DONE].
use async_stream::try_stream;
use futures_util::Stream;
use reqwest::{Client, Url, redirect::Policy};
use serde::{
    Deserialize, Deserializer,
    de::{Error as _, MapAccess, Visitor},
};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet};

use crate::{Config, Error, Error::Provider};

#[derive(Clone)]
pub struct ProviderClient {
    client: Client,
    url: Url,
}

pub struct Call {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

// Both adapters use scalar parameters. Reject duplicate keys before Value can
// overwrite them and present a different operation to a tool than the wire did.
struct Arguments;

impl<'de> Visitor<'de> for Arguments {
    type Value = Value;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a flat tool argument object")
    }

    fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Value, M::Error> {
        let mut args = serde_json::Map::new();
        while let Some((key, value)) = map.next_entry::<String, Value>()? {
            if value.is_array() || value.is_object() || args.insert(key, value).is_some() {
                return Err(M::Error::custom("nested or repeated argument"));
            }
        }
        Ok(Value::Object(args))
    }
}

pub enum Chunk {
    Planning,
    Reasoning(String),
    ReasoningDone,
    Text(String),
    End { calls: Vec<Call>, limited: bool },
}

impl ProviderClient {
    pub fn new(base_url: &str) -> Result<Self, Error> {
        let url = Url::parse(&format!(
            "{}/chat/completions",
            base_url.trim_end_matches('/')
        ))
        .map_err(|_| Error::Config)?;
        if !matches!(url.scheme(), "http" | "https")
            || !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
        {
            return Err(Error::Config);
        }
        let client = Client::builder()
            .no_proxy()
            .redirect(Policy::none())
            .build()
            .map_err(|_| Provider)?;
        Ok(Self { client, url })
    }

    pub fn stream(
        &self,
        config: &Config,
        messages: &[Value],
        tools: &[Value],
    ) -> impl Stream<Item = Result<Chunk, Error>> + Send {
        try_stream! {
            let plan = !tools.is_empty();
            let (extra,limit) = if plan {(&config.plan_extra,config.plan_tokens)} else {(&config.answer_extra,config.max_tokens)};
            let mut body = json!({"model":config.model,"messages":messages,"stream":true,
                "max_tokens":limit,"temperature":0});
            if plan {
                body["tools"] = json!(tools);
                body["tool_choice"] = "auto".into();
            }
            if let Some(extra) = extra.as_object() {
                for (key,value) in extra {
                    if matches!(key.as_str(),"messages"|"model"|"tools"|"tool_choice"|"max_tokens"|"stream"|"n") {
                        Err(Error::Config)?;
                    }
                    body[key] = value.clone();
                }
            } else if !extra.is_null() {
                Err(Error::Config)?;
            }
            let mut request = self.client.post(self.url.clone()).json(&body);
            if let Some(token) = &config.bearer {
                request = request.bearer_auth(token);
            }
            let mut response = request.send().await.map_err(|_|Provider)?;
            if !response.status().is_success() {Err(Provider)?;}
            let mut parser = Parser::default();
            let mut sse = Sse::default();
            while let Some(chunk) = response.chunk().await.map_err(|_|Provider)? {
                for &byte in &chunk {
                    let Some(data) = sse.push(byte)? else {continue};
                    if data == b"[DONE]" {
                        yield parser.end(tools)?;
                        return;
                    }
                    for event in parser.frame(&data, plan)? {yield event;}
                }
            }
            Err(Provider)?;
        }
    }
}

#[derive(Default)]
struct Sse {
    line: Vec<u8>,
    data: Vec<u8>,
    total: usize,
}

impl Sse {
    fn push(&mut self, byte: u8) -> Result<Option<Vec<u8>>, Error> {
        self.total += 1;
        if self.total > 4 * 1024 * 1024 || self.line.len() + self.data.len() > 65536 {
            return Err(Provider);
        }
        if byte != b'\n' {
            self.line.push(byte);
            return Ok(None);
        }
        if self.line.last() == Some(&b'\r') {
            self.line.pop();
        }
        if self.line.is_empty() && !self.data.is_empty() {
            return Ok(Some(std::mem::take(&mut self.data)));
        }
        if let Some(data) = self.line.strip_prefix(b"data:") {
            if !self.data.is_empty() {
                self.data.push(b'\n');
            }
            self.data
                .extend_from_slice(data.strip_prefix(b" ").unwrap_or(data));
        }
        self.line.clear();
        Ok(None)
    }
}

#[derive(Deserialize)]
struct Frame {
    id: Option<String>,
    choices: Vec<Choice>,
    error: Option<Value>,
    usage: Option<Value>,
}

#[derive(Deserialize)]
struct Choice {
    #[serde(default)]
    index: usize,
    delta: Delta,
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct Delta {
    role: Option<String>,
    content: Option<String>,
    #[serde(alias = "reasoning")]
    reasoning_content: Option<String>,
    #[serde(default)]
    rattle_reasoning_done: bool,
    tool_calls: Option<Vec<Fragment>>,
    function_call: Option<Value>,
}

#[derive(Deserialize)]
struct Fragment {
    index: usize,
    id: Option<String>,
    #[serde(rename = "type")]
    kind: Option<String>,
    function: Function,
}

#[derive(Deserialize)]
struct Function {
    name: Option<String>,
    arguments: Option<String>,
}

#[derive(Default)]
struct Pending {
    id: Option<String>,
    name: Option<String>,
    arguments: String,
}

#[derive(Default)]
struct Parser {
    id: Option<String>,
    finish: Option<String>,
    calls: BTreeMap<usize, Pending>,
    started: bool,
    reasoning_closed: bool,
}

impl Parser {
    fn frame(&mut self, data: &[u8], plan: bool) -> Result<Vec<Chunk>, Error> {
        let frame: Frame = serde_json::from_slice(data).map_err(|_| Provider)?;
        if frame.error.is_some() {
            return Err(Provider);
        }
        if let Some(id) = frame.id {
            if id.is_empty() || self.id.as_ref().is_some_and(|prior| prior != &id) {
                return Err(Provider);
            }
            self.id = Some(id);
        }
        let mut choices = frame.choices.into_iter();
        let Some(choice) = choices.next() else {
            return frame.usage.map(|_| vec![]).ok_or(Provider);
        };
        let delta = choice.delta;
        if choices.next().is_some()
            || choice.index != 0
            || self.finish.is_some()
            || delta
                .role
                .as_deref()
                .is_some_and(|role| role != "assistant")
            || delta.function_call.is_some()
        {
            return Err(Provider);
        }
        self.finish = choice.finish_reason;
        let mut chunks = Vec::new();
        if plan && !self.started {
            chunks.push(Chunk::Planning);
        }
        self.started = true;
        for fragment in delta.tool_calls.unwrap_or_default() {
            if !plan
                || fragment.index >= 4
                || fragment.kind.as_deref().is_some_and(|k| k != "function")
            {
                return Err(Provider);
            }
            let slot = self.calls.entry(fragment.index).or_default();
            if let Some(id) = fragment.id.filter(|id| !id.is_empty())
                && (id.len() > 256 || slot.id.replace(id).is_some())
            {
                return Err(Provider);
            }
            if let Some(name) = fragment.function.name.filter(|name| !name.is_empty())
                && (name.len() > 128 || slot.name.replace(name).is_some())
            {
                return Err(Provider);
            }
            if let Some(args) = fragment.function.arguments {
                slot.arguments.push_str(&args);
                if slot.arguments.len() > 16384 {
                    return Err(Provider);
                }
            }
        }
        if !plan {
            if let Some(reasoning) = delta.reasoning_content.filter(|s| !s.is_empty()) {
                if self.reasoning_closed {
                    return Err(Provider);
                }
                chunks.push(Chunk::Reasoning(reasoning));
            }
            if delta.rattle_reasoning_done {
                self.reasoning_closed = true;
                chunks.push(Chunk::ReasoningDone);
            }
            if let Some(text) = delta.content.filter(|s| !s.is_empty()) {
                self.reasoning_closed = true;
                chunks.push(Chunk::Text(text));
            }
        }
        Ok(chunks)
    }

    fn end(self, tools: &[Value]) -> Result<Chunk, Error> {
        let limited = match self.finish.as_deref() {
            Some("stop") if self.calls.is_empty() => false,
            Some("length") if self.calls.is_empty() => true,
            Some("tool_calls") if !self.calls.is_empty() => false,
            _ => return Err(Provider),
        };
        let mut calls = Vec::new();
        let mut seen = HashSet::new();
        for (index, pending) in self.calls {
            let id = pending.id.ok_or(Provider)?;
            let name = pending.name.ok_or(Provider)?;
            if index != calls.len()
                || !seen.insert(id.clone())
                || !tools.iter().any(|tool| tool["function"]["name"] == name)
            {
                return Err(Provider);
            }
            let mut json = serde_json::Deserializer::from_str(&pending.arguments);
            let arguments = json.deserialize_map(Arguments).map_err(|_| Provider)?;
            json.end().map_err(|_| Provider)?;
            calls.push(Call {
                id,
                name,
                arguments,
            });
        }
        Ok(Chunk::End { calls, limited })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(delta: Value, finish: Value) -> Vec<u8> {
        serde_json::to_vec(&json!({"choices":[{"index":0,"delta":delta,"finish_reason":finish}]}))
            .unwrap()
    }

    #[test]
    fn crlf_comments_multiline_and_split_utf8_are_one_frame() {
        let mut sse = Sse::default();
        let mut events = Vec::new();
        for byte in ": heartbeat\r\ndata: {\"content\":\r\ndata: \"京都\"}\r\n\r\n".bytes() {
            if let Some(data) = sse.push(byte).unwrap() {
                events.push(serde_json::from_slice::<Value>(&data).unwrap());
            }
        }
        assert_eq!(events, [json!({"content":"京都"})]);
    }

    #[test]
    fn reasoning_stays_separate_and_cannot_resume_after_close() {
        let mut parser = Parser::default();
        let mixed = frame(
            json!({"reasoning_content":"a","rattle_reasoning_done":true,"content":"b"}),
            Value::Null,
        );
        assert!(matches!(&parser.frame(&mixed,false).unwrap()[..],
            [Chunk::Reasoning(a),Chunk::ReasoningDone,Chunk::Text(b)] if a=="a" && b=="b"));
        let late = frame(json!({"reasoning_content":"c"}), Value::Null);
        assert!(parser.frame(&late, false).is_err());
        let mut planner = Parser::default();
        assert!(matches!(
            &planner.frame(&mixed, true).unwrap()[..],
            [Chunk::Planning]
        ));
    }

    fn call(index: usize, name: &str, args: &str) -> Value {
        json!({"index":index,"id":format!("id-{index}"),"type":"function",
            "function":{"name":name,"arguments":args}})
    }

    #[test]
    fn reject_ambiguous_or_uncommitted_batches_as_a_unit() {
        let tools = [json!({"function":{"name":"search"}})];
        let good = call(0, "search", r#"{"q":"safe"}"#);
        for bad in [
            call(1, "search", r#"{"q":"x","\u0071":"y"}"#),
            call(1, "search", "{} {}"),
            call(1, "search", "[]"),
            call(1, "search", r#"{"q":{"x":"y"}}"#),
            call(1, "other", "{}"),
            call(2, "search", "{}"),
            call(4, "search", "{}"),
        ] {
            let mut parser = Parser::default();
            let data = frame(json!({"tool_calls":[good,bad]}), json!("tool_calls"));
            assert!(parser.frame(&data, true).is_err() || parser.end(&tools).is_err());
        }
        for finish in [Value::Null, json!("length"), json!("stop")] {
            let mut parser = Parser::default();
            let data = frame(json!({"tool_calls":[good]}), finish);
            parser.frame(&data, true).unwrap();
            assert!(parser.end(&tools).is_err());
            assert!(Parser::default().frame(&data, false).is_err());
        }
    }
}
