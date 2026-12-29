use std::collections::HashSet;
use std::fmt;
use std::io::{self, Write};
use std::sync::Arc;

use serde_json::Value;

#[derive(Debug)]
pub enum ContextError {
    InvalidMessage { index: usize, reason: &'static str },
    TooLarge { limit: usize, required: usize },
    Measure(serde_json::Error),
}

impl fmt::Display for ContextError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMessage { index, reason } => {
                write!(f, "invalid history message {index} ({reason})")
            }
            Self::TooLarge { limit, required } => {
                write!(
                    f,
                    "required history uses {required} JSON bytes, limit {limit}"
                )
            }
            Self::Measure(error) => write!(f, "could not measure history ({error})"),
        }
    }
}

impl std::error::Error for ContextError {}

#[derive(Default)]
pub struct History {
    messages: Arc<Vec<Value>>,
}

impl History {
    pub fn new(messages: Vec<Value>) -> Self {
        Self {
            messages: Arc::new(messages),
        }
    }

    pub fn fork(&self) -> Self {
        Self {
            messages: Arc::clone(&self.messages),
        }
    }

    pub fn push(&mut self, message: Value) {
        Arc::make_mut(&mut self.messages).push(message);
    }

    pub fn messages(&self) -> &[Value] {
        &self.messages
    }

    /// Keep instructions and a suffix of whole user turns within the JSON byte budget.
    /// The newest turn is mandatory, including calls that still need tool results.
    pub fn compact(&mut self, max_bytes: usize) -> Result<(), ContextError> {
        let start = retained_start(&self.messages, max_bytes)?;
        if self.messages[..start].iter().all(is_instruction) {
            return Ok(());
        }

        let keep = |index, message: &Value| index >= start || is_instruction(message);
        if let Some(messages) = Arc::get_mut(&mut self.messages) {
            let mut index = 0;
            messages.retain(|message| {
                let retain = keep(index, message);
                index += 1;
                retain
            });
        } else {
            self.messages = Arc::new(
                self.messages
                    .iter()
                    .enumerate()
                    .filter(|(index, message)| keep(*index, message))
                    .map(|(_, message)| message.clone())
                    .collect(),
            );
        }
        Ok(())
    }
}

fn role(message: &Value) -> Option<&str> {
    message.get("role").and_then(Value::as_str)
}

fn is_instruction(message: &Value) -> bool {
    matches!(role(message), Some("system" | "developer"))
}

#[derive(Default)]
struct ByteCount(usize);

impl Write for ByteCount {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0 = self.0.saturating_add(bytes.len());
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

// Each message contributes its encoded length plus a separator. Remove the
// last separator for nonempty arrays and account for both brackets.
fn array_size(weight: usize) -> usize {
    weight.saturating_sub(1).saturating_add(2)
}

struct Turn {
    start: usize,
    weight: usize,
}

fn retained_start(messages: &[Value], max_bytes: usize) -> Result<usize, ContextError> {
    let mut turns: Vec<Turn> = Vec::new();
    let mut instruction_weight = 0usize;
    let mut pending = HashSet::new();

    for (index, message) in messages.iter().enumerate() {
        let invalid = |reason| ContextError::InvalidMessage { index, reason };
        let mut size = ByteCount::default();
        serde_json::to_writer(&mut size, message).map_err(ContextError::Measure)?;
        let weight = size.0.saturating_add(1);

        let message_role = role(message);
        if matches!(message_role, Some("system" | "developer")) {
            instruction_weight = instruction_weight.saturating_add(weight);
            continue;
        }
        if !pending.is_empty() && message_role != Some("tool") {
            return Err(invalid("expected results for pending tool calls"));
        }
        if message_role == Some("user") {
            turns.push(Turn {
                start: index,
                weight,
            });
            continue;
        }

        let turn = turns
            .last_mut()
            .ok_or_else(|| invalid("missing user turn"))?;
        match message_role {
            Some("assistant") => read_calls(message, &mut pending).map_err(invalid)?,
            Some("tool") => {
                let id = message.get("tool_call_id").and_then(Value::as_str);
                if !id.is_some_and(|id| pending.remove(id)) {
                    return Err(invalid("tool result has no pending call"));
                }
            }
            _ => return Err(invalid("expected a supported message role")),
        }
        turn.weight = turn.weight.saturating_add(weight);
    }

    let mut start = messages.len();
    let mut used = instruction_weight;
    if let Some(turn) = turns.pop() {
        start = turn.start;
        used = used.saturating_add(turn.weight);
    }
    let required = array_size(used);
    if required > max_bytes {
        return Err(ContextError::TooLarge {
            limit: max_bytes,
            required,
        });
    }

    for turn in turns.into_iter().rev() {
        let candidate = used.saturating_add(turn.weight);
        if array_size(candidate) > max_bytes {
            break;
        }
        start = turn.start;
        used = candidate;
    }
    Ok(start)
}

fn read_calls<'a>(message: &'a Value, pending: &mut HashSet<&'a str>) -> Result<(), &'static str> {
    let Some(calls) = message.get("tool_calls").filter(|calls| !calls.is_null()) else {
        return Ok(());
    };
    for call in calls.as_array().ok_or("tool_calls must be an array")? {
        let id = call
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
            .ok_or("tool call needs a nonempty ID")?;
        if !pending.insert(id) {
            return Err("duplicate tool call ID");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{ContextError, History};
    use serde_json::{Value, json};

    fn message(role: &str, text: &str) -> Value {
        json!({"role": role, "content": text})
    }

    fn calls() -> Value {
        json!({"role": "assistant", "content": null, "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "left", "arguments": "{}"}},
            {"id": "b", "type": "function", "function": {"name": "right", "arguments": "{}"}}
        ]})
    }

    fn result(id: &str) -> Value {
        json!({"role": "tool", "tool_call_id": id, "content": "ok"})
    }

    fn size(messages: &[Value]) -> usize {
        serde_json::to_vec(messages).unwrap().len()
    }

    #[test]
    fn compacts_whole_turns_preserving_instructions_and_pending_calls() {
        let instructions = message("system", "Act carefully.");
        let older_user = message("user", &"large ".repeat(128));
        let later_instruction = message("developer", "Keep answers short.");
        let older_answer = message("assistant", "Old answer.");
        let retained = vec![
            instructions.clone(),
            later_instruction.clone(),
            message("user", "Recent finished turn"),
            calls(),
            result("b"),
            result("a"),
            message("assistant", "Both tools succeeded."),
            message("user", "雪\n\"Follow up\""),
            calls(),
            result("a"),
        ];
        let mut full = vec![
            instructions,
            older_user,
            later_instruction,
            calls(),
            result("a"),
            result("b"),
            older_answer,
        ];
        full.extend_from_slice(&retained[2..]);
        let mut history = History::new(full);

        history.compact(size(&retained)).unwrap();
        assert_eq!(history.messages(), retained);
        history.push(result("b"));
        history.push(message("assistant", "Done."));
        history.compact(size(history.messages())).unwrap();
    }

    #[test]
    fn oversized_required_turn_leaves_history_unchanged() {
        let required = vec![
            message("system", "Keep this."),
            message("user", "雪\n\"New question\""),
            calls(),
            result("b"),
        ];
        let mut full = vec![
            message("user", "Old question"),
            message("assistant", "Old answer"),
        ];
        full.extend_from_slice(&required);
        let mut history = History::new(full.clone());
        let needed = size(&required);

        assert!(matches!(
            history.compact(needed - 1),
            Err(ContextError::TooLarge { limit, required }) if limit == needed - 1 && required == needed
        ));
        assert_eq!(history.messages(), full);
        history.compact(needed).unwrap();
        assert_eq!(history.messages(), required);
    }

    #[test]
    fn rejects_unmatched_duplicate_and_unfinished_tool_transactions() {
        for (tail, invalid_index) in [
            (vec![result("a")], 1),
            (vec![calls(), result("unknown")], 2),
            (vec![calls(), result("a"), result("a")], 3),
            (vec![calls(), result("a"), message("user", "Next")], 3),
            (
                vec![json!({"role": "assistant", "tool_calls": [{"id": "a"}, {"id": "a"}]})],
                1,
            ),
        ] {
            let mut messages = vec![message("user", "Look up two facts.")];
            messages.extend(tail);
            let mut history = History::new(messages);
            assert!(matches!(
                history.compact(usize::MAX),
                Err(ContextError::InvalidMessage { index, .. }) if index == invalid_index
            ));
        }
    }

    #[test]
    fn preserves_recent_suffix_without_skipping_a_large_middle_turn() {
        let first = message("user", "First");
        let middle = message("user", &"middle ".repeat(128));
        let newest = message("user", "Latest");
        let budget = size(&[first.clone(), newest.clone()]);
        let mut history = History::new(vec![first, middle, newest.clone()]);

        history.compact(budget).unwrap();
        assert_eq!(history.messages(), [newest]);
    }

    #[test]
    fn forks_are_isolated_from_push_and_compaction() {
        let previous = message("user", "Previous turn");
        let parent_turn = message("user", "Parent continuation");
        let branch_turn = message("user", "Different continuation");
        let mut parent = History::new(vec![previous.clone()]);
        let mut branch = parent.fork();
        let snapshot = parent.fork();
        assert!(std::ptr::eq(parent.messages(), branch.messages()));

        parent.push(parent_turn.clone());
        branch.push(branch_turn.clone());
        let saved_branch = branch.fork();
        branch
            .compact(size(std::slice::from_ref(&branch_turn)))
            .unwrap();

        assert_eq!(parent.messages(), [previous.clone(), parent_turn]);
        assert_eq!(branch.messages(), std::slice::from_ref(&branch_turn));
        assert_eq!(saved_branch.messages(), [previous.clone(), branch_turn]);
        assert_eq!(snapshot.messages(), [previous]);
    }

    #[test]
    fn empty_history_still_needs_array_brackets() {
        let mut history = History::default();
        assert!(matches!(
            history.compact(1),
            Err(ContextError::TooLarge { required: 2, .. })
        ));
        history.compact(2).unwrap();
    }
}
