//! Check the original Qwen3 envelopes independently of Hermes' recovery rules.
use serde::Deserialize;
use serde::de::{Deserializer, Error, MapAccess, SeqAccess, Visitor};
use serde_json::value::RawValue;
use std::collections::HashSet;
use std::fmt;

const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";

fn clear(s: &str) -> bool {
    !["<think", "</think", "<tool", "</tool", "<|", "\u{fffd}"]
        .iter()
        .any(|reserved| s.contains(reserved))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Call<'a> {
    pub name: String,
    #[serde(borrow)]
    pub arguments: &'a RawValue,
}

// A serde_json::Value map silently replaces duplicate keys. Check each map
// while reading it, including keys and strings with escaped delimiters.
struct CheckedValue;

impl<'de> Deserialize<'de> for CheckedValue {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        d.deserialize_any(Self)
    }
}

impl<'de> Visitor<'de> for CheckedValue {
    type Value = Self;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an unambiguous JSON argument value")
    }

    fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self, M::Error> {
        let mut seen = HashSet::new();
        while let Some(key) = map.next_key::<String>()? {
            if !clear(&key) || !seen.insert(key) {
                return Err(M::Error::custom("reserved or duplicate argument key"));
            }
            map.next_value::<Self>()?;
        }
        Ok(self)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self, A::Error> {
        while seq.next_element::<Self>()?.is_some() {}
        Ok(self)
    }

    fn visit_str<E: Error>(self, value: &str) -> Result<Self, E> {
        if !clear(value) {
            return Err(E::custom("reserved argument delimiter"));
        }
        Ok(self)
    }

    fn visit_bool<E: Error>(self, _: bool) -> Result<Self, E> {
        Ok(self)
    }
    fn visit_u64<E: Error>(self, _: u64) -> Result<Self, E> {
        Ok(self)
    }
    fn visit_i64<E: Error>(self, _: i64) -> Result<Self, E> {
        Ok(self)
    }
    fn visit_f64<E: Error>(self, _: f64) -> Result<Self, E> {
        Ok(self)
    }
    fn visit_unit<E: Error>(self) -> Result<Self, E> {
        Ok(self)
    }
}

pub(super) fn parse_batch(source: &str) -> Option<Vec<Call<'_>>> {
    let mut answer = source.trim_start();
    if let Some(after) = answer.strip_prefix("<think>") {
        let (thought, rest) = after.split_once("</think>")?;
        if !clear(thought) {
            return None;
        }
        answer = rest;
    }
    let start = answer.find(OPEN)?;
    if !clear(&answer[..start]) {
        return None;
    }
    let mut suffix = &answer[start..];
    let mut calls = Vec::new();
    while !suffix.is_empty() {
        let (body, rest) = suffix.strip_prefix(OPEN)?.split_once(CLOSE)?;
        if !body.trim_start().starts_with('{') || !clear(body) {
            return None;
        }
        let call: Call<'_> = serde_json::from_str(body).ok()?;
        let raw = call.arguments.get();
        if call.name.is_empty()
            || !clear(&call.name)
            || !raw.starts_with('{')
            || serde_json::from_str::<CheckedValue>(raw).is_err()
        {
            return None;
        }
        calls.push(call);
        suffix = rest.trim_start();
    }
    Some(calls)
}

#[cfg(test)]
mod tests {
    use super::*;

    const CALL: &str = r#"<tool_call>{"name":"f","arguments":{"q":"雪"}}</tool_call>"#;

    #[test]
    fn every_truncated_second_envelope_invalidates_the_batch() {
        let first = format!(" <think>京都</think>ok{CALL}\n");
        assert_eq!(parse_batch(&first).unwrap().len(), 1);
        for (i, _) in CALL.char_indices().skip(1) {
            let partial = format!("{first}{}", &CALL[..i]);
            assert!(parse_batch(&partial).is_none(), "implicit repair at {i}");
        }
        let full = format!("{first}{CALL}");
        assert_eq!(parse_batch(&full).unwrap().len(), 2);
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
            assert!(parse_batch(&text).is_none(), "{text}");
        }
    }
}
