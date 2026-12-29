"""Tool calling (Step 120a): what the agent sends becomes what the model's template expects, and what the model writes becomes calls.

A model cannot run anything. It writes a small text in its family's own form, the server hands it to the agent as data, the agent runs
the function and sends the result back as a message. Three forms so far:
  "tags"      Qwen2.5, Qwen3:   <tool_call>\\n{"name": "read_file", "arguments": {"path": "a.py"}}\\n</tool_call>
  "function"  Qwen3.5 to 3.8, Qwen3-Coder (Step 123b):
              <tool_call>\\n<function=read_file>\\n<parameter=path>\\na.py\\n</parameter>\\n</function>\\n</tool_call>
  "harmony"   gpt-oss:          <|channel|>commentary to=functions.read_file <|constrain|>json<|message|>{"path": "a.py"}<|call|>

The rule here: nothing gets lost. A call that cannot be read comes back as the text the model wrote, with the reason (`problem`).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass


@dataclass
class Call:
    name: str
    arguments: str          # JSON, an object


def tool_form(template: str | None, token_id) -> str | None:
    """How this model writes calls, or None if Ember does not know. token_id: text -> id or None."""
    if token_id("<|channel|>") is not None and token_id("<|call|>") is not None:
        return "harmony"
    if template and "<tool_call>" in template and token_id("<tool_call>") is not None:
        return "function" if "<function=" in template else "tags"
    return None


# ------------------------------------------------------------------------------------------------ reading a call
def read_arguments(value) -> str:
    """The arguments as a JSON object; ValueError says what is wrong with them."""
    if isinstance(value, str):
        if not value.strip():
            return "{}"
        try:
            value = json.loads(value, strict=False)         # strict=False: a line break inside a string, as models write code
        except json.JSONDecodeError as e:
            raise ValueError(f"its arguments are not valid JSON ({e.msg}, character {e.pos})") from None
    if not isinstance(value, dict):
        raise ValueError("its arguments are not a JSON object")
    return json.dumps(value, ensure_ascii=False)


def read_call(text: str) -> Call:
    """{"name": ..., "arguments": {...}} -> Call; ValueError says what is wrong."""
    try:
        call = json.loads(text, strict=False)
    except json.JSONDecodeError as e:
        raise ValueError(f"it is not valid JSON ({e.msg}, character {e.pos})") from None
    if not isinstance(call, dict) or not isinstance(call.get("name"), str) or not call["name"]:
        raise ValueError("it has no function name")
    if "arguments" not in call and len(call) > 1:
        raise ValueError(f"it has no arguments, but {', '.join(map(repr, (k for k in call if k != 'name')))}")
    return Call(call["name"], read_arguments(call.get("arguments", {})))


_PARAMETER = re.compile(r"\s*<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>(?=\s*(?:<parameter=|</function>|$))", re.S)


def read_function(text: str, types: dict[str, dict] | None = None, cut: bool = False) -> Call:
    """<function=NAME><parameter=KEY>value</parameter>...</function> -> Call; ValueError says what is wrong. Values are plain text: what
    kind each one is, says the tool's description (types: function -> its parameters' schemas). cut: the reply ended at its limit, so
    a call without its end may lack parameters."""
    head = re.match(r"\s*<function=([^>\n]+)>", text)
    if not head:
        raise ValueError("it does not begin with <function=name>")
    name, at, out = head[1].strip(), head.end(), {}
    known = (types or {}).get(name, {})
    while m := _PARAMETER.match(text, at):
        key, at = m[1].strip(), m.end()
        if key in out:
            raise ValueError(f"it has the parameter {key!r} twice")
        out[key] = _value(m[2], known.get(key))
    rest = text[at:].strip()
    if rest.replace("</function>", "").strip():         # (Qwen3.5-9B wrote the end twice: nothing is unclear about that)
        raise ValueError(f"it cannot be understood from {rest[:40]!r} on")
    if cut and not rest:
        raise ValueError("it has no end")
    return Call(name, json.dumps(out, ensure_ascii=False))


def _kinds(schema) -> set[str]:
    if not isinstance(schema, dict):
        return set()
    kind = schema.get("type")
    out = {kind} if isinstance(kind, str) else set(kind or ())
    for part in (schema.get("anyOf") or []) + (schema.get("oneOf") or []):
        out |= _kinds(part)
    return out


def _value(text: str, schema):
    """The text of a parameter as the kind its schema asks for. What does not fit stays text: the agent then says what is wrong with it."""
    kinds, plain = _kinds(schema), text.strip()
    if "null" in kinds and plain in ("null", "None"):
        return None
    if "string" in kinds or not kinds:
        return text
    if "boolean" in kinds and plain in ("true", "True", "false", "False"):
        return plain in ("true", "True")
    try:
        value = json.loads(plain, strict=False, parse_constant=lambda c: None)
    except json.JSONDecodeError:
        return text
    if isinstance(value, float) and "number" not in kinds and value.is_integer():
        value = int(value)
    fits = {"integer": int, "number": (int, float), "object": dict, "array": list}
    ok = any(isinstance(value, fits[k]) for k in kinds if k in fits) and not isinstance(value, bool)
    return value if ok else text


def bare_call(text: str, names) -> bool:
    """Is the whole reply a call without the marks around it? Small models do that."""
    if text.strip().startswith("<function="):
        try:
            return read_function(text.replace("</tool_call>", "")).name in names
        except ValueError:
            return False
    text = re.sub(r"^```\w*\s*|\s*```$", "", text.strip())
    if not (text.startswith("{") and text.endswith("}")):
        return False
    try:
        return read_call(text).name in names
    except ValueError:
        return False


# ------------------------------------------------------------------------------------------------ messages for the template
def for_template(messages: list[dict], form: str | None) -> list[dict]:
    """The agent's messages in the form the templates read. Their `content` is text already. ValueError: they do not fit together."""
    out, names = [], {}                     # names: id of a call -> its function
    for i, m in enumerate(messages):
        m, role = dict(m), m.get("role")
        if role not in ("system", "developer", "user", "assistant", "tool"):
            raise ValueError(f"message {i + 1} has the role {role!r}; there are system, developer, user, assistant and tool")
        if role == "assistant" and m.get("reasoning") and not m.get("reasoning_content"):
            m["reasoning_content"] = m["reasoning"]         # the other name for it; templates know only this one
        if role == "developer":             # the newer name of the same thing, which most templates would drop
            m["role"] = "system"
        if not m.get("tool_calls"):
            m.pop("tool_calls", None)
        else:
            calls = []
            for c in m["tool_calls"]:
                f = c.get("function") or {}
                if not f.get("name"):
                    raise ValueError(f"message {i + 1}: a tool call without a function name")
                try:
                    arguments = json.loads(read_arguments(f.get("arguments") or {}))
                except ValueError:          # a call that was cut off, from another server: the conversation goes on, the model sees what it wrote
                    arguments = {"unreadable_arguments": str(f["arguments"])}
                names[c.get("id")] = f["name"]
                calls.append({"id": c.get("id"), "type": "function", "function": {"name": f["name"], "arguments": arguments}})
            m["tool_calls"] = calls
        if role == "tool" and names and m.get("tool_call_id") not in names:
            raise ValueError(f"message {i + 1} is the result of the call {m.get('tool_call_id')!r}, but no message before it made that call")
        if role == "tool" and not names:
            raise ValueError(f"message {i + 1} is a tool's result, but no message before it called a tool")
        out.append(m)
    return _harmony(out) if form == "harmony" else out


def _harmony(messages: list[dict]) -> list[dict]:
    """gpt-oss's template takes one call per message, names a result after the call before it, wants either thinking or text beside a call,
    and drops system messages after the first."""
    results = {m["tool_call_id"]: m for m in messages if m["role"] == "tool"}
    out, placed = [], set()
    for i, m in enumerate(messages):
        if m["role"] == "system" and i:
            if len(out) == 1 and out[0]["role"] == "system":
                out[0] = {**out[0], "content": out[0]["content"] + "\n\n" + m["content"]}
            else:
                out.append({**m, "role": "user"})
        elif m.get("tool_calls"):
            thinking = "\n".join(t for t in (m.get("reasoning_content") or m.get("reasoning"), m.get("content")) if t)
            for n, c in enumerate(m["tool_calls"]):
                out.append({"role": "assistant", "content": "", "thinking": thinking if n == 0 else "", "tool_calls": [c]})
                if c["id"] in results and c["id"] not in placed:
                    placed.add(c["id"])
                    out.append(results[c["id"]])
        elif m["role"] == "tool":
            if m["tool_call_id"] not in placed:
                out.append(m)
        else:
            out.append(m)
    return out
