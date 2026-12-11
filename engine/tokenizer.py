"""Text <-> token IDs, chat templates, and streaming detokenization.

We use the Rust `tokenizers` library to run the BPE algorithm described in
`tokenizer.json` (writing our own BPE is a possible later learning exercise).
The interesting inference-engine parts are the chat template and the streaming
decoder below.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer as HFTokenizer


def _token_str(value) -> str | None:
    # tokenizer_config.json stores special tokens either as "text" or {"content": "text"}
    if isinstance(value, dict):
        return value.get("content")
    return value


class Tokenizer:
    def __init__(self, model_dir: str | Path):
        model_dir = Path(model_dir)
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
        self._template = None
        if template:
            env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                                extensions=["jinja2.ext.loopcontrols"])
            env.globals["raise_exception"] = _raise
            env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
            self._template = env.from_string(template)

    @property
    def vocab_size(self) -> int:
        return self._tk.get_vocab_size()

    def token_id(self, text: str | None) -> int | None:
        return self._tk.token_to_id(text) if text else None

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return self._tk.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids: list[int]) -> str:
        return self._tk.decode(ids, skip_special_tokens=True)

    # ------------------------------------------------------------ chat format
    def apply_chat_template(self, messages: list[dict], add_generation_prompt: bool = True) -> str:
        if self._template is None:
            # Fallback for base models without a template: plain transcript.
            text = "".join(f"{m['role']}: {m['content']}\n" for m in messages)
            return text + ("assistant: " if add_generation_prompt else "")
        return self._template.render(
            messages=messages,
            add_generation_prompt=add_generation_prompt,
            bos_token=self.bos_token or "",
            eos_token=self.eos_token or "",
        )

    def encode_chat(self, messages: list[dict]) -> list[int]:
        # The template already inserts any BOS/special tokens as text, so we
        # must not add them a second time here.
        return self.encode(self.apply_chat_template(messages), add_special_tokens=False)


def _raise(message: str):
    raise ValueError(message)


class StreamDecoder:
    """Turns a stream of token IDs into a stream of *complete* text pieces.

    Why not just decode each token on its own?
      1. Many tokenizers mark spaces in a way that depends on neighbours, so
         decode([a]) + decode([b]) != decode([a, b]).
      2. One character (e.g. an emoji) can be split over several tokens; a
         partial UTF-8 sequence decodes to the replacement char '�'.
    So we decode a small sliding window and emit only the newly-completed text.
    """

    def __init__(self, tokenizer: Tokenizer):
        self.tk = tokenizer
        self.ids: list[int] = []
        self.prefix_offset = 0   # start of the window used as left context
        self.read_offset = 0     # tokens up to here have been emitted as text

    def push(self, token_id: int) -> str:
        self.ids.append(token_id)
        prefix = self.tk.decode(self.ids[self.prefix_offset:self.read_offset])
        full = self.tk.decode(self.ids[self.prefix_offset:])
        if full.endswith("�") or len(full) <= len(prefix):
            return ""  # incomplete character: wait for more tokens
        self.prefix_offset = self.read_offset
        self.read_offset = len(self.ids)
        return full[len(prefix):]
