"""The bodies of requests, and a clear error for what Ember cannot do. Unknown fields are ignored."""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict


class _Common(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    repetition_penalty: float | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    stop: str | list[str] | None = None
    seed: int | None = None
    ignore_eos: bool = False          # vLLM's extension, for fixed-length benchmark replies
    stream: bool = False
    stream_options: dict | None = None
    tools: list[dict] | None = None
    tool_choice: Any = None                     # "auto" or "none"
    # Step 119b: known, but not there yet; see `refuse_missing`
    functions: list | None = None
    response_format: dict | None = None
    n: int | None = None
    logprobs: bool | int | None = None


class ChatBody(_Common):
    messages: list[dict]
    chat_template_kwargs: dict | None = None    # vLLM's name: other variables of the model's template, e.g. {"enable_thinking": false}
    continue_final_message: bool = False        # vLLM's name: go on writing the last message, a reply that was cut


class CompletionBody(_Common):
    prompt: str


class BadRequest(HTTPException):
    """An error with OpenAI's code for it, which some clients act on."""
    def __init__(self, message: str, code: str):
        super().__init__(400, message)
        self.code = code


def refuse_missing(body: _Common, tool_form: str | None = None) -> None:
    """Step 119b: what Ember cannot do gets an error. Without it an agent would only see a model that never calls its tools.
    tool_form: how the model writes tool calls (tools.tool_form), if Ember can read them."""
    messages = getattr(body, "messages", [])
    no_calls = "" if tool_form else " with this model (it can with Qwen2.5, Qwen3, Qwen3.5 and gpt-oss)"
    parts = [p for m in messages if isinstance(m.get("content"), list) for p in m["content"]]
    missing = [
        ("tools (tool calling)" + no_calls, body.tools and body.tool_choice != "none" and not tool_form),
        ("messages with tool calls or their results" + no_calls, not tool_form and any(m.get("tool_calls") or m.get("role") == "tool" for m in messages)),
        ("tool_choice other than \"auto\" and \"none\"", body.tools and body.tool_choice not in (None, "auto", "none")),
        ("functions (the old form of tools)", bool(body.functions) or any(m.get("function_call") for m in messages)),
        ("response_format (structured output)", (body.response_format or {}).get("type", "text") != "text"),
        ("n above 1", (body.n or 1) > 1),
        ("logprobs", body.logprobs not in (None, False)),
        ("content other than text (pictures, sound, files)", any(not isinstance(p, dict) or p.get("type", "text") != "text" for p in parts)),
    ]
    names = [name for name, asked in missing if asked]
    if names:
        raise BadRequest(f"Ember does not support this yet: {', '.join(names)}. The request was not run, because the answer would ignore it.",
                      "unsupported_parameter")


def tool_names(tools: list[dict] | None) -> tuple[str, ...]:
    names = []
    for i, t in enumerate(tools or []):
        f = t.get("function")
        if t.get("type", "function") != "function" or not isinstance(f, dict) or not isinstance(f.get("name"), str):
            raise HTTPException(400, f'tools[{i}] is not {{"type": "function", "function": {{"name": ..., "parameters": ...}}}}')
        names.append(f["name"])
    return tuple(names)


def _text_content(content: Any) -> str:
    # OpenAI allows content to be a list of parts: [{"type": "text", "text": "..."}]
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""
