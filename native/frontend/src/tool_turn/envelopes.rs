//! Conservative Qwen3 framing policy on top of Hermes. Require a suffix of
//! explicit calls, not a recovered call, a quoted nested marker or a tool
//! invocation inside reasoning. Hermes owns the JSON grammar and deltas.
const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";

fn clear(s: &str) -> bool {
    !["<think", "</think", "<tool", "</tool", "<|", "\u{fffd}"]
        .iter()
        .any(|reserved| s.contains(reserved))
}

pub fn matches_batch(source: &str, count: usize) -> bool {
    let mut answer = source.trim_start();
    if let Some(after) = answer.strip_prefix("<think>") {
        let Some((thought, rest)) = after.split_once("</think>") else {
            return false;
        };
        if !clear(thought) {
            return false;
        }
        answer = rest;
    }
    let Some(start) = answer.find(OPEN) else {
        return false;
    };
    if count == 0 || !clear(&answer[..start]) {
        return false;
    }
    let mut suffix = &answer[start..];
    for _ in 0..count {
        let Some((body, rest)) = suffix.strip_prefix(OPEN).and_then(|s| s.split_once(CLOSE)) else {
            return false;
        };
        if body.trim().is_empty() || !clear(body) {
            return false;
        }
        suffix = rest.trim_start();
    }
    suffix.is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;

    const CALL: &str = r#"<tool_call>{"name":"f","arguments":{"q":"雪"}}</tool_call>"#;

    #[test]
    fn every_truncated_second_envelope_fails_as_one_or_two() {
        let first = format!(" <think>京都</think>ok{CALL}\n");
        assert!(matches_batch(&first, 1));
        for (i, _) in CALL.char_indices().skip(1) {
            let partial = format!("{first}{}", &CALL[..i]);
            assert!(!matches_batch(&partial, 1), "silent drop at {i}");
            assert!(!matches_batch(&partial, 2), "implicit repair at {i}");
        }
        let full = format!("{first}{CALL}");
        assert!(matches_batch(&full, 2));
        assert!(!matches_batch(&full, 1));
        assert!(!matches_batch(&full, 3));
    }

    #[test]
    fn no_hidden_or_ambiguous_tool_calls() {
        for text in [
            format!("<think>{CALL}</think>"),
            format!("<think>{CALL}"),
            format!("{CALL}after"),
            format!("{CALL}</tool_call>"),
            format!("<|im_start|>{CALL}"),
            CALL.replace("雪", "<tool_call>"),
            CALL.replace("雪", "\u{fffd}"),
        ] {
            assert!(!matches_batch(&text, 1), "{text}");
        }
    }
}
