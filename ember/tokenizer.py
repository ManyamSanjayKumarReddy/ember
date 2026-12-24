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
        """model_dir: a Hugging Face model directory, or a .gguf file (Stage 8)."""
        model_dir = Path(model_dir)
        if model_dir.suffix == ".gguf":
            from .gguf import GGUFFile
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
        # Step 88: encode_batch, not encode: the same ids, but it lets go of Python's GIL while it works (encode holds
        # it). The server tokenizes on worker threads, so a long prompt no longer slows the engine's thread, and
        # several prompts are tokenized at once (32 code-test prompts of ~6,000 tokens: 281 -> 62 ms on the laptop).
        return self._tk.encode_batch([text], add_special_tokens=add_special_tokens)[0].ids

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

    def decoder_for(self, prompt_ids: list[int]) -> "StreamDecoder":
        """The decoder for a reply to this prompt: gpt-oss answers a chat in channels (Step 104)."""
        start = self._tk.token_to_id("<|start|>")
        if start is not None and start in prompt_ids[-2:] and self._tk.token_to_id("<|channel|>") is not None:
            return HarmonyDecoder(self)
        return StreamDecoder(self)

    def encode_chat(self, messages: list[dict], go_on: bool = False) -> list[int]:
        """go_on (Step 119b): the last message is a reply that was cut; the model writes on where it ends."""
        if go_on:
            if not messages or messages[-1].get("role") != "assistant" or not messages[-1]["content"]:
                raise ValueError("continue_final_message needs a last message from the assistant, with text")
            if self._tk.token_to_id("<|channel|>") is not None:
                raise ValueError("continue_final_message does not work with gpt-oss, which writes its thinking first")
            return self.encode(self.apply_chat_template(messages[:-1]) + messages[-1]["content"], add_special_tokens=False)
        # The template already inserts any BOS/special tokens as text, so we
        # must not add them a second time here.
        return self.encode(self.apply_chat_template(messages), add_special_tokens=False)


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


class HarmonyDecoder(StreamDecoder):
    """gpt-oss's chat format (Step 104). After the prompt's `<|start|>assistant` a reply looks like

        <|channel|>analysis<|message|>the model thinks<|end|><|start|>assistant<|channel|>final<|message|>the answer<|return|>

    `push` returns text of the final channel only; what the other channels say is added to `thinking`."""

    MARKS = ("<|start|>", "<|channel|>", "<|message|>", "<|end|>")

    def __init__(self, tokenizer: Tokenizer):
        super().__init__(tokenizer)
        self.marks = {tokenizer.token_id(m): m for m in self.MARKS}
        self.header: list[int] | None = []      # the tokens since the last mark, outside a message; None inside one
        self.channel = ""
        self.thinking = ""

    def push(self, token_id: int) -> str:
        mark = self.marks.get(token_id)
        if mark == "<|message|>":
            self.channel = self.tk.decode(self.header or []).split(" ")[0]     # "commentary to=..." for tool calls
            self.header = None
            self.ids, self.prefix_offset, self.read_offset = [], 0, 0           # a new text begins
        elif mark is not None:
            self.header = []
        elif self.header is not None:
            self.header.append(token_id)
        else:
            text = super().push(token_id)
            if self.channel == "final":
                return text
            self.thinking += text
        return ""
