"""Qwen3 chat rendering and terminal validation. Only the client executes tools."""

from dataclasses import dataclass
import json
import re
from uuid import uuid4


class ToolError(ValueError):
    pass


@dataclass(frozen=True)
class ToolPolicy:
    schemas: dict[str, dict]
    required: bool
    parallel: bool
    prefill: str = ""

    @property
    def enabled(self) -> bool:
        return bool(self.schemas)


_NAME = re.compile(r"[a-zA-Z0-9_-]{1,64}")
_OPEN = "<tool_call>"
_CLOSE = "</tool_call>"
_CONTROL = re.compile(r"<(?:\||/?(?:tool|think))")
_MARKERS = ("<|", "<tool", "</tool", "<think", "</think")
_TYPES = {
    "object": (dict,), "array": (list,), "integer": (int,), "number": (int, float),
    "string": (str,), "boolean": (bool,), "null": (type(None),),
}


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ToolError("duplicate JSON key")
    return obj


def _encode(value) -> str:
    try:
        text = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        text.encode("utf-8")
        return text
    except (TypeError, ValueError, RecursionError) as exc:
        raise ToolError("invalid JSON value") from exc


def _check_depth(value, depth=0):
    if depth > 96:
        raise ToolError("JSON nesting exceeds the limit")
    if isinstance(value, (dict, list)):
        for item in value.values() if isinstance(value, dict) else value:
            _check_depth(item, depth + 1)


def parse_object(text: str) -> dict:
    """Reject duplicate keys at every level, lone surrogates and nonfinite numbers."""
    try:
        value = json.loads(text, object_pairs_hook=_unique)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ToolError("invalid JSON") from exc
    if not isinstance(value, dict):
        raise ToolError("expected a JSON object")
    _check_depth(value)
    _encode(value)
    return value


def _check_schema(schema, depth=0):
    # Deliberately closed subset. Do not silently discard unsupported constraints.
    if depth > 32 or not isinstance(schema, dict):
        raise ToolError("invalid or too deeply nested parameter schema")
    kind = schema.get("type")
    if not isinstance(kind, str) or kind not in _TYPES or (not depth and kind != "object"):
        raise ToolError("expected typed parameters with an object root")
    keys = {"type", "title", "description", "enum", "const", "default"}
    if "enum" in schema and (not isinstance(schema["enum"], list) or not schema["enum"]):
        raise ToolError("expected nonempty enum array")
    if kind == "object":
        keys.update({"properties", "required", "additionalProperties"})
        props, required = schema.get("properties", {}), schema.get("required", [])
        if (not isinstance(props, dict) or not isinstance(required, list)
                or any(not isinstance(k, str) or k not in props for k in required)
                or len(set(required)) != len(required)
                or not isinstance(schema.get("additionalProperties", True), bool)):
            raise ToolError("invalid object parameter schema")
        for child in props.values():
            _check_schema(child, depth + 1)
    if kind == "array":
        keys.add("items")
        _check_schema(schema.get("items"), depth + 1)
    if schema.keys() - keys:
        raise ToolError("unsupported parameter schema keyword")


def _matches(value, schema) -> bool:
    if type(value) not in _TYPES[schema["type"]]:
        return False
    if "const" in schema and _encode(value) != _encode(schema["const"]):
        return False
    if "enum" in schema:
        encoded = _encode(value)
        if all(encoded != _encode(option) for option in schema["enum"]):
            return False
    if isinstance(value, list):
        return all(_matches(item, schema["items"]) for item in value)
    if not isinstance(value, dict):
        return True
    if any(k not in value for k in schema.get("required", [])):
        return False
    props = schema.get("properties", {})
    return all(_matches(v, props[k]) if k in props else schema.get("additionalProperties", True)
               for k, v in value.items())


def _name(function) -> str:
    name = function.get("name") if isinstance(function, dict) else None
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ToolError("invalid function name")
    return name


def _policy(request):
    tools = request.get("tools", [])
    if not isinstance(tools, list) or len(tools) > 128:
        raise ToolError("expected an array of up to 128 tools")
    schemas = {}
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function" or tool.keys() != {"type", "function"}:
            raise ToolError("expected function tool")
        fn = tool["function"]
        name = _name(fn)
        if (name in schemas or fn.keys() - {"name", "description", "parameters", "strict"}
                or not isinstance(fn.get("strict", False), bool)
                or not isinstance(fn.get("description", ""), str) or _CONTROL.search(_encode(tool))):
            raise ToolError("duplicate or invalid function definition")
        schema = fn.get("parameters", {"type": "object", "additionalProperties": False})
        _check_schema(schema)
        schemas[name] = schema

    choice = request.get("tool_choice", "auto" if tools else "none")
    parallel = request.get("parallel_tool_calls", True)
    if not isinstance(parallel, bool):
        raise ToolError("parallel_tool_calls must be boolean")
    instruction = ""
    if isinstance(choice, dict):
        name = _name(choice.get("function"))
        if (choice.keys() != {"type", "function"} or choice.get("type") != "function"
                or choice["function"].keys() != {"name"} or name not in schemas):
            raise ToolError("invalid named tool choice")
        tools = [tool for tool in tools if tool["function"]["name"] == name]
        schemas = {name: schemas[name]}
        instruction = f"Call {name} on this turn."
    elif choice == "required" and tools:
        instruction = "Call a provided function on this turn."
    elif choice == "none":
        tools, schemas = [], {}
    elif choice != "auto" or not tools:
        raise ToolError("invalid tool_choice for available tools")
    policy = ToolPolicy(schemas, bool(instruction), parallel)
    if tools and not parallel:
        instruction = (instruction + " Make at most one call.").strip()
    return tools, policy, instruction


def _content(value, role):
    if isinstance(value, list):
        if not value or any(not isinstance(part, dict) or part.get("type") != "text"
                            or not isinstance(part.get("text"), str) for part in value):
            raise ToolError("only text content is supported")
        value = "".join(part["text"] for part in value)
    if not isinstance(value, str) or "<|" in value or (role != "system" and _CONTROL.search(value)):
        raise ToolError("invalid content or reserved template delimiter")
    return value


def _history(messages):
    if not isinstance(messages, list) or not messages:
        raise ToolError("messages must be a nonempty array")
    history, seen, pending, results = [], set(), {}, {}
    for msg in messages:
        if not isinstance(msg, dict):
            raise ToolError("expected a chat message")
        role = msg.get("role")
        if role == "developer":
            role = "system"
        if role not in ("system", "user", "assistant", "tool"):
            raise ToolError("unsupported message role")
        if ((role != "assistant" and "tool_calls" in msg)
                or (role != "tool" and "tool_call_id" in msg)):
            raise ToolError("unexpected tool fields")
        content = msg.get("content")
        calls = msg.get("tool_calls")
        if calls is not None and not isinstance(calls, list):
            raise ToolError("expected tool_calls array")
        if content is None and calls:
            content = ""
        item = {"role": role, "content": _content(content, role)}
        if role == "tool":
            rid = msg.get("tool_call_id")
            if (not isinstance(rid, str) or rid not in pending or rid in results
                    or msg.get("name", pending[rid]) != pending[rid]):
                raise ToolError("unmatched or duplicate tool result")
            results[rid] = item
            if len(results) == len(pending):
                # Qwen emits adjacent tool responses without IDs. Preserve call order.
                history.extend(results[key] for key in pending)
                pending.clear()
                results.clear()
            continue
        if pending:
            raise ToolError("missing tool result")
        if calls:
            item["tool_calls"] = []
            for call in calls:
                if not isinstance(call, dict) or call.get("type") != "function":
                    raise ToolError("invalid historical function call")
                rid = call.get("id")
                if not isinstance(rid, str) or not rid.strip() or rid in seen:
                    raise ToolError("invalid or duplicate tool call ID")
                fn = call.get("function")
                name = _name(fn)
                if not isinstance(fn.get("arguments"), str):
                    raise ToolError("expected JSON argument string")
                args = parse_object(fn["arguments"])
                if _CONTROL.search(_encode(args)):
                    raise ToolError("reserved delimiter in arguments")
                seen.add(rid)
                pending[rid] = name
                item["tool_calls"].append({"function": {"name": name, "arguments": args}})
        history.append(item)
    if pending or history[-1]["role"] not in ("user", "tool"):
        raise ToolError("expected final user message or complete tool results")
    return history


def prepare_chat(tokenizer, request: dict) -> tuple[list[int], ToolPolicy]:
    tools, policy, instruction = _policy(request)
    messages = _history(request.get("messages"))
    if instruction:
        if messages[0]["role"] == "system":
            messages[0]["content"] += "\n" + instruction
        else:
            messages.insert(0, {"role": "system", "content": instruction})
    tokens = tokenizer.apply_chat_template(
        messages, tools=tools or None, tokenize=True, add_generation_prompt=True,
        enable_thinking=False, return_dict=False,
    )
    return tokens, policy


def _answer(text):
    stripped = text.lstrip()
    if not stripped.startswith("<think>"):
        return text
    thought, end, answer = stripped[7:].partition("</think>")
    if not end or "<think>" in thought or "<|" in thought:
        raise ToolError("invalid thought prefix")
    return answer.lstrip("\n")


def visible_prefix(text: str) -> str:
    """Stable content for cumulative text deltas when tools are disabled."""
    if "<think>".startswith(text.lstrip()):
        return ""
    try:
        answer = _answer(text)
    except ToolError:
        return ""
    control = _CONTROL.search(answer)
    if control:
        return answer[:control.start()]
    tail = answer.rfind("<")
    if tail >= 0 and any(marker.startswith(answer[tail:]) for marker in _MARKERS):
        return answer[:tail]
    return answer


def parse_reply(text: str, policy: ToolPolicy, *, truncated: bool = False) -> tuple[str | None, list[dict]]:
    """Parse once at completion. A malformed or cut-off batch never releases any call."""
    # A forced prefix puts the first generated character inside a JSON string.
    # Only a leading thought outside that string can be stripped.
    raw_reply = policy.prefill + text
    answer = _answer(raw_reply)
    content, opener, rest = answer.partition(_OPEN)
    if _CONTROL.search(content) or (truncated and visible_prefix(raw_reply) != answer):
        raise ToolError("unexpected or incomplete template delimiter")
    if not opener:
        if policy.required:
            raise ToolError("missing required call")
        return content, []
    if truncated or not policy.enabled:
        raise ToolError("truncated or disallowed tool call")
    calls = []
    batch = uuid4().hex[:24]
    while True:
        raw, close, rest = rest.partition(_CLOSE)
        if not close or (calls and not policy.parallel):
            raise ToolError("incomplete or unexpected parallel tool call")
        if "\ufffd" in raw:
            raise ToolError("invalid decoded tool call")
        call = parse_object(raw)
        name = _name(call)
        if (call.keys() != {"name", "arguments"} or name not in policy.schemas
                or _CONTROL.search(_encode(call)) or not _matches(call["arguments"], policy.schemas[name])):
            raise ToolError("invalid tool call or arguments")
        calls.append({"type": "function", "id": f"call_{batch}_{len(calls)}",
                      "function": {"name": name, "arguments": _encode(call["arguments"])}})
        rest = rest.lstrip()
        if not rest:
            return content.rstrip() or None, calls
        if not rest.startswith(_OPEN):
            raise ToolError("unexpected content after tool call")
        rest = rest[len(_OPEN):]
