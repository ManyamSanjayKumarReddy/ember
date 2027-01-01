"""Text <-> token IDs, chat templates, and streaming detokenization.

We use the Rust `tokenizers` library to run the BPE algorithm described in
`tokenizer.json` (writing our own BPE is a possible later learning exercise).
The interesting inference-engine parts are the chat template and the streaming
decoder below.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path

from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer as HFTokenizer

from ..server.tools import Call, bare_call, for_template, read_arguments, read_call, read_function, tool_form


class _Generation(Extension):
    """{% generation %} ... {% endgeneration %}: transformers' mark for what the model wrote (Qwen3.6, 3.8). Only its content matters here."""
    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


def _token_str(value) -> str | None:
    # tokenizer_config.json stores special tokens either as "text" or {"content": "text"}
    if isinstance(value, dict):
        return value.get("content")
    return value


class Tokenizer:
    def __init__(self, model_dir: str | Path):
        """model_dir: a Hugging Face model directory, or a .gguf file (Stage 8)."""
        model_dir = Path(model_dir)
        if model_dir.suffix == ".gguf":
            from ..loading.gguf import GGUFFile
            g = GGUFFile(model_dir)
            self._tk, self.bos_token, self.eos_token, template = _from_gguf(g.metadata)
            g.close()
        else:
            self._tk = HFTokenizer.from_file(str(model_dir / "tokenizer.json"))
            tc_path = model_dir / "tokenizer_config.json"
            tc = json.loads(tc_path.read_text()) if tc_path.exists() else {}
            self.bos_token = _token_str(tc.get("bos_token"))
            self.eos_token = _token_str(tc.get("eos_token"))
            # Newer models ship the template as a separate file.
            template = tc.get("chat_template")
            jinja_file = model_dir / "chat_template.jinja"
            if jinja_file.exists():
                template = jinja_file.read_text()
        if isinstance(template, list):  # some models ship several named templates
            template = next((t["template"] for t in template if t.get("name") == "default"),
                            template[0]["template"])
        self.tool_form = tool_form(template, self.token_id)       # Step 120a: how the model writes calls; None: Ember cannot read them
        self._template = None
        if not template:                    # Step 120d: never silently: a chat model without its template answers nonsense
            print(f"[ember] this model has no chat template. Chats are sent as plain text, which only base models expect", file=sys.stderr)
        if template:
            env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                                extensions=["jinja2.ext.loopcontrols", _Generation])
            env.globals["raise_exception"] = _raise
            # Jinja's own filter sorts the keys and writes < as \u003c; the models learned from transformers' form
            env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
                x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
            env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
            self._template = env.from_string(template)

    @property
    def vocab_size(self) -> int:
        return self._tk.get_vocab_size()

    def token_id(self, text: str | None) -> int | None:
        return self._tk.token_to_id(text) if text else None

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        # Step 88: encode_batch, not encode: the same ids, but it lets go of Python's GIL while it works (encode holds
        # it). The server tokenizes on worker threads, so a long prompt no longer slows the engine's thread, and
        # several prompts are tokenized at once (32 code-test prompts of ~6,000 tokens: 281 -> 62 ms on the laptop).
        return self._tk.encode_batch([text], add_special_tokens=add_special_tokens)[0].ids

    def decode(self, ids: list[int]) -> str:
        return self._tk.decode(ids, skip_special_tokens=True)

    # ------------------------------------------------------------ chat format
    def apply_chat_template(self, messages: list[dict], add_generation_prompt: bool = True, tools: list | None = None,
                            **more) -> str:
        """tools: OpenAI's list of functions. more: other variables the template knows, such as Qwen3's enable_thinking."""
        if self._template is None:
            # Fallback for base models without a template: plain transcript.
            text = "".join(f"{m['role']}: {m['content']}\n" for m in messages)
            return text + ("assistant: " if add_generation_prompt else "")
        return self._template.render(**{
            **more,
            "messages": for_template(messages, self.tool_form),
            "tools": tools or None,
            "add_generation_prompt": add_generation_prompt,
            "bos_token": self.bos_token or "",
            "eos_token": self.eos_token or "",
        })

    def decoder_for(self, prompt_ids: list[int], tools: tuple[str, ...] = (), types: dict | None = None) -> "StreamDecoder":
        """The decoder for a reply to this prompt: gpt-oss answers a chat in channels (Step 104); Qwen thinks and calls between tags
        (Step 120a). tools: the names of the functions it may call; types: their parameters' schemas."""
        start = self._tk.token_to_id("<|start|>")
        if start is not None and start in prompt_ids[-2:] and self._tk.token_to_id("<|channel|>") is not None:
            return HarmonyDecoder(self, tools)
        turn = self._tk.token_to_id("<|im_start|>")
        think, end = self._tk.token_to_id("<think>"), self._tk.token_to_id("</think>")
        tail = prompt_ids[-8:]              # the opened reply; Qwen3.5's template also writes <think>, or an empty thought (Step 123b)
        reply = tail[len(tail) - tail[::-1].index(turn):] if turn is not None and turn in tail else []
        if tools or (think is not None and (turn in prompt_ids[-3:] or think in reply)):
            return TagDecoder(self, tools, types, thinking=think in reply and end not in reply)
        return StreamDecoder(self)

    def encode_chat(self, messages: list[dict], go_on: bool = False, tools: list | None = None, **more) -> list[int]:
        """go_on (Step 119b): the last message is a reply that was cut; the model writes on where it ends."""
        if go_on:
            if not messages or messages[-1].get("role") != "assistant" or not messages[-1]["content"]:
                raise ValueError("continue_final_message needs a last message from the assistant, with text")
            if self._tk.token_to_id("<|channel|>") is not None:
                raise ValueError("continue_final_message does not work with gpt-oss, which writes its thinking first")
            return self.encode(self.apply_chat_template(messages[:-1], tools=tools, **more) + messages[-1]["content"], add_special_tokens=False)
        # The template already inserts any BOS/special tokens as text, so we
        # must not add them a second time here.
        return self.encode(self.apply_chat_template(messages, tools=tools, **more), add_special_tokens=False)

    def next_start(self, messages: list[dict], reply: dict, tools: list | None = None, **more) -> list[int] | None:
        """How the next prompt begins if the user answers `reply`, up to where the new message goes (Step 137). None: the template does not show it."""
        new = "[the user's next message 7f3a91]"
        text = self.apply_chat_template([*messages, reply, {"role": "user", "content": new}], tools=tools, **more)
        return self.encode(text[:text.index(new)], add_special_tokens=False) if new in text else None


def _raise(message: str):
    raise ValueError(message)


# How text is split into "words" before BPE runs inside each word, by GGUF's
# tokenizer.ggml.pre name (copied from the models' own tokenizer.json files).
_QWEN2_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
                r"|\s*[\r\n]+|\s+(?!\S)|\s+")
_LLAMA3_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*"
                 r"|\s*[\r\n]+|\s+(?!\S)|\s+")


def _byte_level(use_regex: bool) -> dict:
    return {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": use_regex}


def _split(pattern: str) -> dict:
    return {"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated", "invert": False}


_PRE_TOKENIZERS = {
    "qwen2": (_split(_QWEN2_SPLIT), _byte_level(False)),
    "llama-bpe": (_split(_LLAMA3_SPLIT), _byte_level(False)),
    "smollm": ({"type": "Digits", "individual_digits": True}, _byte_level(True)),
    "gpt-2": (_byte_level(True),),
    "default": (_byte_level(True),),
}


def _from_gguf(meta: dict):
    """Rebuild a byte-level BPE tokenizer from GGUF metadata.

    Returns (tokenizer, bos text, eos text, chat template)."""
    if meta.get("tokenizer.ggml.model") != "gpt2":
        raise ValueError(f"tokenizer type {meta.get('tokenizer.ggml.model')!r} not supported yet "
                         "(only byte-level BPE, 'gpt2')")
    pre = meta.get("tokenizer.ggml.pre", "default")
    if pre not in _PRE_TOKENIZERS:
        raise ValueError(f"pre-tokenizer {pre!r} not supported yet (supported: {sorted(_PRE_TOKENIZERS)})")
    tokens = meta["tokenizer.ggml.tokens"]
    types = meta.get("tokenizer.ggml.token_type", [1] * len(tokens))
    # Token types: 1 normal, 3 control (special, e.g. <|im_end|>), 4 user-defined (added, not special).
    added = [{"id": i, "content": t, "single_word": False, "lstrip": False, "rstrip": False,
              "normalized": False, "special": ty == 3}
             for i, (t, ty) in enumerate(zip(tokens, types)) if ty in (3, 4)]
    spec = {
        "version": "1.0",
        "added_tokens": added,
        "normalizer": {"type": "NFC"} if pre == "qwen2" else None,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": list(_PRE_TOKENIZERS[pre])},
        "decoder": _byte_level(True),
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "fuse_unk": False,
                  "byte_fallback": False, "ignore_merges": False,
                  "vocab": {t: i for i, t in enumerate(tokens)},
                  "merges": meta.get("tokenizer.ggml.merges", [])},
    }

    def text(key):
        i = meta.get(key)
        return tokens[i] if i is not None and 0 <= i < len(tokens) else None

    bos, eos = text("tokenizer.ggml.bos_token_id"), text("tokenizer.ggml.eos_token_id")
    if meta.get("tokenizer.ggml.add_bos_token") and bos:
        bos_id = meta["tokenizer.ggml.bos_token_id"]
        spec["post_processor"] = {"type": "TemplateProcessing",
                                  "single": [{"SpecialToken": {"id": bos, "type_id": 0}},
                                             {"Sequence": {"id": "A", "type_id": 0}}],
                                  "pair": [{"SpecialToken": {"id": bos, "type_id": 0}},
                                           {"Sequence": {"id": "A", "type_id": 0}},
                                           {"Sequence": {"id": "B", "type_id": 1}}],
                                  "special_tokens": {bos: {"id": bos, "ids": [bos_id], "tokens": [bos]}}}
    return (HFTokenizer.from_str(json.dumps(spec)), bos, eos,
            meta.get("tokenizer.chat_template"))


class StreamDecoder:
    """Turns a stream of token IDs into a stream of *complete* text pieces.

    Why not just decode each token on its own?
      1. Many tokenizers mark spaces in a way that depends on neighbours, so
         decode([a]) + decode([b]) != decode([a, b]).
      2. One character (e.g. an emoji) can be split over several tokens; a
         partial UTF-8 sequence decodes to the replacement char '�'.
    So we decode a small sliding window and emit only the newly-completed text.

    What is not part of the answer goes elsewhere (the classes below): `thinking`, `calls`, and `problem`, why a call could not be read.
    """

    def __init__(self, tokenizer: Tokenizer):
        self.tk = tokenizer
        self.thinking = ""
        self.calls: list[Call] = []
        self.problem: str | None = None
        self.fresh()

    def fresh(self) -> None:
        """A new text begins: nothing before it is its context."""
        self.ids: list[int] = []
        self.prefix_offset = 0   # start of the window used as left context
        self.read_offset = 0     # tokens up to here have been emitted as text

    def close(self, reason: str) -> str:
        """The reply ended ("stop" or "length"). Returns text that was held back."""
        return ""

    def push(self, token_id: int) -> str:
        self.ids.append(token_id)
        prefix = self.tk.decode(self.ids[self.prefix_offset:self.read_offset])
        full = self.tk.decode(self.ids[self.prefix_offset:])
        if full.endswith("�") or len(full) <= len(prefix):
            return ""  # incomplete character: wait for more tokens
        self.prefix_offset = self.read_offset
        self.read_offset = len(self.ids)
        return full[len(prefix):]


class CallDecoder(StreamDecoder):
    """A reply that may hold calls. Their text is kept back until it is complete: then it is a call, or it is given out as text."""

    def __init__(self, tokenizer: Tokenizer, tools: tuple[str, ...] = ()):
        super().__init__(tokenizer)
        self.tools = tools
        self.said = ""                          # the answer's text so far
        self.gap = ""                           # white space that only counts if more text follows (with tools)

    def say(self, text: str) -> str:
        if self.tools:
            text = self.gap + text
            self.gap = text[len(text.rstrip()):]
            text = text[:len(text) - len(self.gap)]
            if not self.said:
                text = text.lstrip()
        self.said += text
        return text

    def failed(self, raw: str, why: str) -> str:
        self.problem = why
        return self.say(raw)

    def cut_or(self, reason: str, e: ValueError) -> str:
        return "The tool call was cut off by the limit on the reply's length (max_tokens)" if reason == "length" else \
            f"The model wrote a tool call that cannot be read: {e}"

    def look_for_bare(self) -> None:
        if self.tools and not self.calls and not self.problem and bare_call(self.said, self.tools):
            self.problem = "The reply looks like a tool call, but the model did not mark it as one"


class TagDecoder(CallDecoder):
    """Qwen: <think>...</think> before the answer, <tool_call>...</tool_call> in it. Each mark is one token.
    thinking: the prompt has opened the thought already."""

    def __init__(self, tokenizer: Tokenizer, tools: tuple[str, ...] = (), types: dict | None = None, thinking: bool = False):
        super().__init__(tokenizer, tools)
        self.types = types
        self.think, self.think_end = tokenizer.token_id("<think>"), tokenizer.token_id("</think>")
        self.call, self.call_end = (tokenizer.token_id("<tool_call>"), tokenizer.token_id("</tool_call>")) if tools else (None, None)
        self.where = "thinking" if thinking else "text"
        self.raw = ""                           # the call being written
        self.trim = False                       # the line breaks after </think>

    def push(self, token_id: int) -> str:
        if token_id == self.think and self.where == "text" and not self.said:
            self.where = "thinking"
            self.fresh()
        elif token_id == self.think_end and self.where == "thinking":
            self.where, self.trim = "text", True
            self.fresh()
        elif token_id == self.call and self.where == "text":
            self.where, self.raw = "call", ""
            self.fresh()
        elif token_id == self.call_end and self.where == "call":
            self.where = "text"
            self.fresh()
            return self.end_call("</tool_call>")
        else:
            text = super().push(token_id)
            if self.where == "call":
                self.raw += text
            elif self.where == "thinking":
                self.thinking += text if self.thinking else text.lstrip("\n")
            else:
                if self.trim:
                    text = text.lstrip("\n")
                    self.trim = not text
                return self.say(text)
        return ""

    def end_call(self, end: str, reason: str = "stop") -> str:
        try:
            self.calls.append(read_function(self.raw, self.types, cut=reason == "length" and not end) if self.tk.tool_form == "function"
                              else read_call(self.raw))
            return ""
        except ValueError as e:
            return self.failed("<tool_call>" + self.raw + end, self.cut_or(reason, e))

    def close(self, reason: str) -> str:
        if self.where == "call":                # the end mark is missing
            self.where = "text"
            return self.end_call("", reason)
        if self.tools and not self.said and not self.calls and "<tool_call>" in self.thinking:       # called while it was thinking
            before, _, rest = self.thinking.partition("<tool_call>")
            for part in rest.split("<tool_call>"):
                self.raw = part.split("</tool_call>")[0]
                text = self.end_call("</tool_call>" if "</tool_call>" in part else "", reason)
                if text:
                    return text
        self.look_for_bare()
        return ""


class HarmonyDecoder(CallDecoder):
    """gpt-oss's chat format (Step 104). After the prompt's `<|start|>assistant` a reply looks like

        <|channel|>analysis<|message|>the model thinks<|end|><|start|>assistant<|channel|>final<|message|>the answer<|return|>

    `push` returns text of the final channel; what the analysis channel says is added to `thinking`. A call (Step 120a) is a message with a
    recipient, before or after the channel's name: `<|channel|>commentary to=functions.NAME <|constrain|>json<|message|>{...}<|call|>`.
    <|call|> ends the reply, so a reply has at most one."""

    MARKS = ("<|start|>", "<|channel|>", "<|message|>", "<|end|>")

    def __init__(self, tokenizer: Tokenizer, tools: tuple[str, ...] = ()):
        super().__init__(tokenizer, tools)
        self.marks = {tokenizer.token_id(m): m for m in self.MARKS}
        self.constrain = tokenizer.token_id("<|constrain|>")
        self.header: list[int] | None = []      # the tokens since the last mark, outside a message; None inside one
        self.role = ""                          # the header's part before <|channel|>
        self.channel = ""
        self.to: str | None = None              # the recipient of the message being written, with tools
        self.raw = ""

    def push(self, token_id: int) -> str:
        mark = self.marks.get(token_id)
        if mark == "<|message|>":
            header = self.read_header()
            self.channel = header.split(" ")[0]
            to = re.search(r"\bto=(\S+)", self.role + " " + header)
            self.to, self.raw = to[1] if to and self.tools else None, ""
            self.header = None
            self.fresh()
        elif mark is not None:
            text = self.end_message()
            self.role = self.read_header() if mark == "<|channel|>" else ""
            self.header = []
            return text
        elif self.header is not None:
            self.header.append(token_id)
        else:
            text = super().push(token_id)
            if self.to:
                self.raw += text
            elif self.channel == "final" or (self.tools and self.channel == "commentary"):      # with tools: "I will look at the file first"
                return self.say(text)
            else:
                self.thinking += text
        return ""

    def read_header(self) -> str:
        ids, parts = self.header or [], [[]]
        for i in ids:
            parts.append([]) if i == self.constrain else parts[-1].append(i)
        return " ".join(self.tk.decode(p).strip() for p in parts).strip()

    def end_message(self, reason: str = "stop") -> str:
        """If a call was being written, it is complete now."""
        to, self.to = self.to, None
        if not to:
            return ""
        try:
            if not to.startswith("functions."):
                raise ValueError(f"it goes to {to!r}, which is none of the given tools")
            self.calls.append(Call(to.removeprefix("functions."), read_arguments(self.raw)))
            return ""
        except ValueError as e:
            return self.failed(f"to={to} {self.raw}", self.cut_or(reason, e))

    def close(self, reason: str) -> str:
        text = self.end_message(reason)
        self.look_for_bare()
        return text
