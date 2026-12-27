//! Request-local adapter for Qwen3's JSON tool envelopes (Hermes, not Qwen3-Coder XML).
//! Dynamo's HTTP projection assigns IDs on *any* ToolCall and ignores abandonment.
//! Only replay a validated sequence of original deltas after a successful Rattle stop.
mod envelopes;

use anyhow::{Context, Result, ensure};
use dynamo_parsers_v2::{
    MalformedToolCallPolicy, Tool, ToolCallPolicy, UnifiedParser, UnifiedParserEvent as Event,
    UnifiedParserInit, UnifiedParserOutput as Output, create_unified_parser_for_family,
    register_unified_parser,
};

pub fn register() -> Result<String> {
    const FAMILY: &str = "rattle_hermes";
    // Fail at startup rather than falling back to raw text on a missing grammar.
    let mut probe = create(&[])?;
    probe.initialize_request(UnifiedParserInit::default())?;
    ensure!(
        register_unified_parser(FAMILY, create).is_none(),
        "duplicate tool parser"
    );
    Ok(FAMILY.to_owned())
}

fn create(tools: &[Tool]) -> Result<Box<dyn UnifiedParser>> {
    Ok(Box::new(Turn {
        inner: create_unified_parser_for_family("hermes", tools)?,
        offered: tools
            .iter()
            .filter(|t| t.strict != Some(true))
            .map(|t| t.name.clone())
            .collect(),
        pending: Output::default(),
        source: String::new(),
        rejected: false,
    }))
}

struct Turn {
    inner: Box<dyn UnifiedParser>,
    offered: Vec<String>,
    pending: Output,
    source: String,
    rejected: bool,
}

impl Turn {
    fn stage(&mut self, fresh: Output, visible: &mut Output) {
        for event in fresh.events {
            match event {
                Event::Text(text) if self.pending.is_empty() => visible.push_text(text),
                Event::Reasoning(text) if self.pending.is_empty() => visible.push_reasoning(text),
                other => self.pending.events.push(other),
            }
        }
    }

    fn finish_turn(&mut self, eos: bool) -> Result<Output> {
        ensure!(!self.rejected, "malformed model output");
        // Hermes finish_at_eos can repair a missing closing tag. Require the actual tag.
        let tail = self.inner.finish()?;
        let mut visible = Output::default();
        self.stage(tail, &mut visible);
        let mut pending = std::mem::take(&mut self.pending);
        if eos && !pending.is_empty() {
            validate(&pending, &self.offered, &self.source)?;
            visible.append(&mut pending);
        }
        Ok(visible)
    }
}

impl UnifiedParser for Turn {
    fn preserve_special_tokens(&self) -> bool {
        self.inner.preserve_special_tokens()
    }

    fn initialize_request(&mut self, init: UnifiedParserInit) -> Result<()> {
        self.inner.initialize_request(init)?;
        self.inner.set_tool_call_policy(ToolCallPolicy {
            malformed: MalformedToolCallPolicy::Reject,
            ..Default::default()
        })
    }

    fn parse_into(&mut self, delta: &str, output: &mut Output) -> Result<()> {
        if self.rejected {
            return Ok(());
        }
        self.source.push_str(delta);
        let mut fresh = Output::default();
        if self.inner.parse_into(delta, &mut fresh).is_err() {
            // The HTTP pipeline echoes the raw delta on step errors. Quarantine instead.
            self.pending.events.clear();
            self.rejected = true;
            return Ok(());
        }
        self.stage(fresh, output);
        Ok(())
    }

    fn finish(&mut self) -> Result<Output> {
        self.finish_turn(false)
    }

    fn finish_at_eos(&mut self) -> Result<Output> {
        self.finish_turn(true)
    }

    fn reset(&mut self) -> String {
        self.pending.events.clear();
        self.source.clear();
        self.rejected = false;
        self.inner.reset()
    }
}

fn validate(pending: &Output, offered: &[String], source: &str) -> Result<()> {
    let calls = envelopes::parse_batch(source).context("invalid Qwen3 tool envelopes")?;
    let mut index = 0;
    let mut remaining = None;
    for event in &pending.events {
        match event {
            Event::ToolCall(delta) => {
                ensure!(delta.tool_index == index, "out-of-order tool call");
                let raw = if let Some(rest) = remaining {
                    ensure!(delta.name.is_none(), "duplicate tool name");
                    rest
                } else {
                    let call = calls.get(index).context("unexpected extra tool call")?;
                    ensure!(
                        delta.name.as_ref() == Some(&call.name) && offered.contains(&call.name),
                        "tool unavailable or name mismatch"
                    );
                    call.arguments.get()
                };
                let rest = raw
                    .strip_prefix(delta.arguments.as_str())
                    .context("tool argument mismatch")?;
                if delta.complete {
                    ensure!(rest.is_empty(), "incomplete tool arguments");
                    index += 1;
                    remaining = None;
                } else {
                    remaining = Some(rest);
                }
            }
            Event::Text(_) | Event::Reasoning(_) if remaining.is_none() => {}
            _ => anyhow::bail!("abandoned or interrupted tool call"),
        }
    }
    ensure!(
        index == calls.len() && remaining.is_none(),
        "missing tool completion"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const CALL: &str =
        r#"<tool_call>{"name":"lookup","arguments":{"x":"雪", "n":1e3}}</tool_call>"#;

    fn parser() -> Box<dyn UnifiedParser> {
        let mut parser = create(&[Tool {
            name: "lookup".into(),
            description: None,
            parameters: json!({"type": "object"}),
            strict: None,
        }])
        .unwrap();
        parser
            .initialize_request(UnifiedParserInit::default())
            .unwrap();
        parser
    }

    fn feed(p: &mut dyn UnifiedParser, chunks: &[&str]) -> Output {
        let mut visible = Output::default();
        for delta in chunks {
            p.parse_into(delta, &mut visible).unwrap();
            assert!(
                visible
                    .events
                    .iter()
                    .all(|event| matches!(event, Event::Text(_) | Event::Reasoning(_)))
            );
        }
        visible
    }

    #[test]
    fn split_markers_and_raw_arguments() {
        let text = format!("<think>京都</think>answer{CALL}\n{CALL}");
        for (i, _) in text.char_indices() {
            let mut p = parser();
            let visible = feed(p.as_mut(), &[&text[..i], &text[i..]]);
            assert!(
                visible.events.contains(&Event::Reasoning("京都".into())),
                "{i}: {visible:?}"
            );
            assert!(
                visible.events.contains(&Event::Text("answer".into())),
                "{i}: {visible:?}"
            );
            let done = p.finish_at_eos().unwrap();
            let raw = done.tool_arguments_raw();
            assert_eq!(raw.len(), 2);
            assert_eq!(raw[&0], r#"{"x":"雪", "n":1e3}"#);
            assert_eq!(raw[&1], raw[&0]);
            assert!(p.finish_at_eos().is_err());
        }
    }

    #[test]
    fn no_partial_batch_on_invalid_second_call() {
        for invalid in [
            CALL.replace("lookup", "other"),
            CALL.replace("</tool_call>", ""),
            "<tool_".into(),
            "postscript".into(),
            "<tool_call>{INVALID}</tool_call>".into(),
            "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"x\":".into(),
        ] {
            let mut p = parser();
            feed(p.as_mut(), &[CALL, &invalid]);
            assert!(p.finish_at_eos().is_err(), "{invalid}");
        }
    }

    #[test]
    fn no_repaired_or_ambiguous_second_call() {
        for body in [
            r#"{"name":"lookup"}"#,
            r#"{"name":"lookup","parameters":{}}"#,
            r#"{"name":"lookup","arguments":{},"id":"fake"}"#,
            r#"{"name":"lookup","arguments":{},"arguments":{}}"#,
            r#"{"name":"lookup","arguments":{"x":1,"x":2}}"#,
            r#"{"name":"lookup","arguments":{"items":[{"x":1,"\u0078":2}]}}"#,
            r#"{"name":"lookup","arguments":{"\u003cthink>":true}}"#,
            r#"{"name":"lookup","arguments":{"items":["\u003c/tool_call>"]}}"#,
            r#"{"name":"lookup","arguments":{"x":"\u003c|im_end|>"}}"#,
            r#"{"name":"lookup","arguments":{"x":"\ufffd"}}"#,
        ] {
            let mut p = parser();
            feed(p.as_mut(), &[CALL, "<tool_call>", body, "</tool_call>"]);
            assert!(p.finish_at_eos().is_err(), "{body}");
        }
    }

    #[test]
    fn staged_deltas_must_match_each_raw_call() {
        let args = r#"{ "items": [null, -1, true, {"x":1}, {"x":"\u96ea"}] }"#;
        let second =
            format!("<tool_call>\n{{\"name\":\"lookup\", \"arguments\": {args} }}\n</tool_call>");
        let mut p = parser();
        feed(p.as_mut(), &[CALL, &second]);
        let staged = p.finish_at_eos().unwrap();
        assert_eq!(staged.tool_arguments_raw()[&1], args);

        let offered = ["lookup".into(), "other".into()];
        let source = format!("{CALL}{second}");
        for changed in [
            source.replacen("lookup", "other", 1),
            source.replace("1e3", "1000"),
            source.replace("-1", "-12"),
            format!("{source}{CALL}"),
            CALL.to_owned(),
        ] {
            assert!(validate(&staged, &offered, &changed).is_err(), "{changed}");
        }
    }

    #[test]
    fn length_and_reset_never_release_calls() {
        let mut p = parser();
        feed(p.as_mut(), &[CALL]);
        assert!(p.finish().unwrap().tool_arguments_raw().is_empty());
        p.reset();
        p.initialize_request(UnifiedParserInit::default()).unwrap();
        feed(p.as_mut(), &[CALL, "<tool_"]);
        p.reset();
        p.initialize_request(UnifiedParserInit::default()).unwrap();
        feed(p.as_mut(), &["next"]);
        assert!(p.finish_at_eos().unwrap().tool_arguments_raw().is_empty());
    }
}
