"""Tool calling (Step 120a): what the agent sends becomes what the model's template expects, and what the model writes becomes calls.

A model cannot run anything. It writes a small text in its family's own form, the server hands it to the agent as data, the agent runs
the function and sends the result back as a message. Two forms so far:
  "tags"      Qwen2.5, Qwen3:   <tool_call>\\n{"name": "read_file", "arguments": {"path": "a.py"}}\\n</tool_call>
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
    if template and "<tool_call>" in template and "<function=" not in template and token_id("<tool_call>") is not None:
        return "tags"       # ("<function=" is Qwen3-Coder's and Qwen3.5's form)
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


def bare_call(text: str, names) -> bool:
    """Is the whole reply a call without the marks around it? Small models do that."""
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
                except ValueError as e:
                    raise ValueError(f"message {i + 1}: the call of {f['name']}: {e}") from None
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
