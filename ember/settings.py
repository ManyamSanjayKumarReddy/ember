"""Every setting of `chat`, `run` and `serve`, once (BUILD_LOG Step 114): the flags, the keys of the YAML file, the EMBER_*
variables, their checks and the file `ember config` prints all come from TABLE.

What counts, strongest first: `--model X,key=value`, a flag, the model's entry in the file, the top of the file, the
environment, the default.
"""
from __future__ import annotations

import argparse
import difflib
import os
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


class SettingsError(Exception):
    """A message for the user."""


def integer(low: int = 0) -> Callable:
    def parse(v):
        if isinstance(v, bool) or (isinstance(v, float) and v != int(v)):
            raise ValueError("a whole number")
        try:
            n = int(v)
        except (TypeError, ValueError):
            raise ValueError("a whole number") from None
        if n < low:
            raise ValueError(f"a whole number, {low} or more")
        return n
    return parse


def number(low: float | None = None, high: float | None = None) -> Callable:
    def parse(v):
        try:
            x = float("nan") if isinstance(v, bool) else float(v)
        except (TypeError, ValueError):
            x = float("nan")
        if not abs(x) < float("inf") or (low is not None and x < low) or (high is not None and x > high):
            raise ValueError("a number" + (f" from {low:g} to {high:g}" if high is not None else f", {low:g} or more" if low is not None else ""))
        return x
    return parse


def text(v):
    if isinstance(v, (dict, list, bool)) or v is None:
        raise ValueError("text")
    return str(v)


def flag(v):
    if isinstance(v, bool):
        return v
    word = str(v).lower()
    if word in ("true", "yes", "on", "1"):
        return True
    if word in ("false", "no", "off", "0"):
        return False
    raise ValueError("true or false")


def one_of(*choices: str) -> Callable:
    def parse(v):
        if v is False and "none" in choices:            # YAML reads `off` and `no` as false
            v = "none"
        if v not in choices:
            raise ValueError("one of " + ", ".join(choices))
        return v
    parse.choices = choices
    return parse


def seconds_or_off(v):
    """--sleep-after: seconds, or off (float("inf"): never)."""
    if v is False or v == "off" or v == float("inf"):
        return float("inf")
    try:
        return number(0)(v)
    except ValueError:
        raise ValueError("seconds, or off") from None


@dataclass(frozen=True)
class Setting:
    name: str
    default: Any                    # None: Ember decides; the help says how
    parse: Callable
    help: str
    per_model: bool = False         # may differ between the models of one server
    serve_only: bool = False
    group: str = ""                 # the heading in the file `ember config --all` prints, for the first of a group
    secret: bool = False            # never a flag (`ps` shows those), never printed; its variable is read by server/access.py

    @property
    def key(self) -> str:
        return self.name.replace("-", "_")

    @property
    def env(self) -> str:
        return "EMBER_" + self.key.upper()

    def check(self, v):
        if v is None and self.default is None:          # `key:` with nothing after it, or null
            return None
        return self.parse(v)


S = Setting
TABLE = [
    S("host", "127.0.0.1", text, "address to listen on; 0.0.0.0 lets other machines in", serve_only=True, group="Server"),
    S("port", 8000, integer(1), "port to listen on", serve_only=True),
    S("api-key", None, text, "the key every request must send, at least 16 characters; needed when other machines may connect "
      "(default: none, everybody is let in)", serve_only=True, secret=True),
    S("api-keys-file", None, text, "several keys: a file with a line for each: name key [requests-per-minute=60] [requests-at-once=4] [admin]",
      serve_only=True),
    S("requests-per-minute", None, integer(1), "limit for each key without its own (default: none)", serve_only=True),
    S("requests-at-once", None, integer(1), "limit for each key without its own (default: none)", serve_only=True),

    S("log-requests", True, flag, "a line in the server's output when a request comes, every 10 seconds while it runs, and when it is done; never any of its text",
      serve_only=True),

    S("models-dir", None, text, "folder for downloaded models and the 4-bit weights Ember makes (default: ~/.cache/huggingface and ~/.cache/ember)",
      group="Files"),

    S("device", "auto", text, "cpu or cuda; auto = cuda if there is a GPU and the model fits", group="How models run"),
    S("dtype", "auto", one_of("auto", "float32", "bfloat16", "float16"),
      "numbers the model computes with; auto = bfloat16 on a GPU, float32 on a CPU", per_model=True),
    S("quant", "auto", one_of("auto", "none", "int8", "gguf", "q4"),
      "weights in fewer bits. q4 = 4 bits, for GPUs, made at the first start; int8 = 8 bits, for CPUs; gguf = a .gguf file's own formats; "
      "none = as dtype says; auto = on a GPU none, or q4 if that does not fit or leaves little room; on a CPU int8; gguf for .gguf files", per_model=True),
    S("max-seq", None, integer(16), "longest conversation, in tokens (prompt and reply) (default: one model on a GPU: up to 65536, as the memory allows; "
      "else 4096)", per_model=True),
    S("max-batch", None, integer(1), "most requests computed together (default: 128 on cuda, 8 on cpu)", per_model=True),
    S("threads", None, integer(1), "CPU threads (default: the fast cores)"),
    S("prefill", "auto", one_of("auto", "w8a16", "w8a8"),
      "int8 on a CPU: how prompts are read. w8a8 = 2-2.6x faster, +0.5% perplexity; w8a16 = exact; auto = w8a8 where the CPU can", per_model=True),
    S("prefill-chunk", None, integer(1), "prompt tokens read per step (default: 8192 on cuda, 256 on cpu)", per_model=True),
    S("warmup", None, flag, "run every step shape once before serving (default: true on cuda)", per_model=True, serve_only=True),

    S("kv-cache-mb", None, integer(1), "memory for running conversations and those kept for their next turn (default: one model on a GPU: room for up "
      "to 3 of the longest; else 2048)", per_model=True, group="Memory"),
    S("prefix-cache-mb", None, integer(0), "how much of it finished conversations may keep, so that their next turn is not read again; 0 = none "
      "(default: one model on a GPU: all of it; else 512)", per_model=True),
    S("kv-ram-mb", None, integer(0), "RAM for conversations that leave the GPU (default: up to 4096 if the model can sleep, on a CPU up to prefix-cache-mb, "
      "else 0)", per_model=True, serve_only=True),
    S("sleep-after", 300.0, seconds_or_off, "seconds without requests before a model leaves the GPU for RAM (on a CPU: RAM for a file); the next request wakes it. "
      "off = never", per_model=True, serve_only=True),
    S("read-ahead", True, flag, "models that drop the thinking of earlier turns (gpt-oss, Qwen3): read the changed conversation while the user types, not after",
      serve_only=True),
    S("gpu-mb", None, integer(1), "several models: what those awake at once may take (default: all that is free)", serve_only=True),
    S("ram-reserve-mb", None, integer(0), "with less RAM than this available, sleeping models move to files on disk, the longest unused first "
      "(default: a tenth of the RAM; 0 = never)", serve_only=True),
    S("turn", 2.0, number(0), "several busy models that do not fit together: seconds each holds the GPU while another waits", serve_only=True),

    S("draft", "ngram", text, "who guesses the next tokens (speculative decoding, when it pays): ngram = copies from the text; the name or folder of a smaller model "
      "with the same tokenizer, or of an EAGLE-3 / P-EAGLE head (these copy too); none", per_model=True, group="Speculative decoding"),
    S("spec-k", None, integer(1), "most tokens guessed per round (default: ngram 15 on cuda, 8 on cpu; a draft model 7, 4)", per_model=True),
    S("fixed-k", False, flag, "always guess spec-k tokens, instead of as many as pay", per_model=True),

    S("temperature", None, number(0), "how much chance decides the next token; 0 = always the likeliest (default: the model's own setting)", per_model=True,
      group="Replies, where a request does not say it itself"),
    S("top-k", None, integer(0), "choose among the k likeliest tokens; 0 = all (default: the model's own)", per_model=True),
    S("top-p", None, number(0, 1), "choose among the likeliest tokens that together have this probability (default: the model's own)", per_model=True),
    S("min-p", None, number(0, 1), "leave out tokens less likely than this share of the likeliest one (default: 0)", per_model=True),
    S("repetition-penalty", None, number(0), "above 1: tokens that were there already get less likely (default: the model's own)", per_model=True),
    S("max-tokens", 512, integer(1), "longest reply, in tokens", per_model=True),
    S("seed", None, integer(0), "the same number gives the same random choices", per_model=True),
]
BY_NAME = {s.name: s for s in TABLE}
PER_MODEL = [s.name for s in TABLE if s.per_model]


# ------------------------------------------------------------------------------------------------ flags
def add_flags(ap: argparse.ArgumentParser, serve: bool) -> None:
    """A flag that is not given leaves None, so that the other layers can speak."""
    for s in TABLE:
        if s.serve_only and not serve:
            continue
        if s.secret:
            ap.add_argument("--" + s.name, action=_NoFlag, help=argparse.SUPPRESS)
            continue
        kw: dict = {"default": None, "help": (s.help + ("" if s.default in (None, "auto") else f" (default: {_show(s.default)})")).replace("%", "%%")}
        if s.parse is flag:
            kw["action"] = argparse.BooleanOptionalAction
        else:
            kw["type"] = _for_argparse(s)
            if hasattr(s.parse, "choices"):
                kw["metavar"] = "{" + ",".join(s.parse.choices) + "}"
        ap.add_argument("--" + s.name, **kw)


class _NoFlag(argparse.Action):
    """Else argparse would take --api-key for a short form of --api-keys-file."""

    def __call__(self, ap, args, value, option=None):
        ap.error(f"{option} is no flag, because every user of this machine can see the flags of a command. Write `{option[2:]}: ...` in the "
                 "settings file (`ember config` prints one with a new key), or set EMBER_API_KEY")


def _for_argparse(s: Setting) -> Callable:
    def parse(v: str):
        try:
            return s.parse(v)
        except ValueError as e:
            raise argparse.ArgumentTypeError(f"{v!r} is not {e}") from None
    return parse


# ------------------------------------------------------------------------------------------------ the file
@dataclass
class File:
    top: dict[str, Any]
    models: list[dict[str, Any]]        # each with "model", maybe "name", and its own settings


def _nearest(word: str, words: list[str]) -> str:
    near = difflib.get_close_matches(word.replace("_", "-"), words, 1, 0.6)
    return f"; did you mean {near[0]!r}?" if near else ""


def read_file(path: str | Path) -> File:
    import yaml
    path = Path(path).expanduser()
    try:
        source = path.read_text()
    except OSError as e:
        raise SettingsError(f"cannot read {path}: {e.strerror}") from None
    except UnicodeDecodeError:
        raise SettingsError(f"{path} is not a text file") from None

    def fail(node_or_mark, message: str):
        mark = getattr(node_or_mark, "start_mark", node_or_mark)
        raise SettingsError(f"{path}, line {mark.line + 1}: {message}" if mark else f"{path}: {message}")

    loader = yaml.SafeLoader(source)                        # builds plain values only, never objects
    try:
        root = loader.get_single_node()
    except yaml.MarkedYAMLError as e:
        fail(e.problem_mark, f"this is not valid YAML: {e.problem}")
    except yaml.YAMLError as e:
        fail(None, f"this is not valid YAML: {e}")

    def value(node):
        try:
            return loader.construct_object(node, deep=True)
        except (yaml.YAMLError, ValueError, TypeError) as e:
            fail(node, f"cannot read this value: {getattr(e, 'problem', None) or e}")

    def pairs(node, allowed: list[str], where: str):
        """(key, key's node, value's node) of a mapping, checked."""
        if not isinstance(node, yaml.MappingNode):
            fail(node, f"expected `setting: value` {where}")
        seen = set()
        for k, v in node.value:
            key = str(k.value).replace("_", "-") if isinstance(k, yaml.ScalarNode) else "?"
            if key not in allowed:
                hint = _nearest(key, allowed)
                if where != "at the top" and key in BY_NAME:
                    hint = "; it holds for the whole server: write it at the top of the file"
                fail(k, f"there is no setting {str(k.value)!r} {where}{hint}" if key not in BY_NAME else f"{key!r} cannot be set {where}{hint}")
            if key in seen:
                fail(k, f"{key!r} is there twice")
            seen.add(key)
            yield key, k, v

    def setting(key: str, k, v):
        if BY_NAME[key].secret:                             # as it is written: a key of digits alone is no number; and no message shows it
            if not isinstance(v, yaml.ScalarNode):
                fail(k, f"{key} must be text")
            return None if value(v) is None else v.value
        raw = value(v)
        try:
            return BY_NAME[key].check(raw)
        except ValueError as e:
            fail(v if not v.value == "" else k, f"{key} must be {e}, not {'empty' if raw is None else repr(raw)}")

    def model(node) -> dict:
        if isinstance(node, yaml.ScalarNode):
            m = value(node)
            if not isinstance(m, str):
                fail(node, "a model is a name from huggingface.co (ORG/NAME), a folder or a .gguf file")
            return {"model": m}
        out = {}
        for key, k, v in pairs(node, ["model", "name", *PER_MODEL], "for a model"):
            if key in ("model", "name"):
                out[key] = value(v)
                if not isinstance(out[key], str):
                    fail(k, f"{key} must be text")
            else:
                out[key] = setting(key, k, v)
        if "model" not in out:
            fail(node, "this entry has no `model:`")
        return out

    top, models = {}, []
    if root is not None:
        for key, k, v in pairs(root, ["model", "models", *BY_NAME], "at the top"):
            if key in ("model", "models") and models:
                fail(k, "`model:` is for one model, `models:` for several; this file has both")
            if key == "model":                              # Step 130: one model needs no list
                if value(v) is not None:
                    models = [model(v)] if isinstance(v, yaml.ScalarNode) else fail(v, "`model:` is one name; for several, or a model with a `name:`, use `models:`")
            elif key == "models":
                if isinstance(v, yaml.SequenceNode):
                    models = [model(n) for n in v.value]
                elif value(v) is not None:
                    fail(v, "`models:` is a list: one line `- ORG/NAME` for each")
            else:
                top[key] = setting(key, k, v)
    return File(top, models)


# ------------------------------------------------------------------------------------------------ the layers
def from_env() -> dict[str, Any]:
    out = {}
    for s in TABLE:
        raw = None if s.secret else os.environ.get(s.env)
        if raw is not None and raw != "":
            try:
                out[s.name] = s.parse(raw)
            except ValueError as e:
                raise SettingsError(f"{s.env} must be {e}, not {raw!r}") from None
    return out


def split_model(spec: str) -> dict[str, Any]:
    """`MODEL,name=NAME,key=value` of the command line."""
    path, *options = spec.split(",")
    out = {"model": path}
    for opt in options:
        key, eq, raw = opt.partition("=")
        key = key.strip().replace("_", "-")
        if key == "name" and raw:
            out["name"] = raw
        elif key in PER_MODEL and eq:
            try:
                out[key] = BY_NAME[key].parse(raw)
            except ValueError as e:
                raise SettingsError(f"{spec}: {key} must be {e}, not {raw!r}") from None
        else:
            raise SettingsError(f"{spec}: {opt!r} is not one of name=..., " + ", ".join(k + "=..." for k in PER_MODEL) + _nearest(key, PER_MODEL))
    return out


def layers(args: argparse.Namespace, file: File | None = None) -> argparse.Namespace:
    """What holds for all models: flags, the file's top, the environment, defaults. A copy of args with every value set."""
    env, top = from_env(), file.top if file else {}
    out = argparse.Namespace(**vars(args))
    for s in TABLE:
        given = getattr(args, s.key, None)
        value = given if given is not None else top[s.name] if top.get(s.name) is not None else env.get(s.name, s.default)
        setattr(out, s.key, value)
    return out


def for_models(args: argparse.Namespace, specs: list[str], file: File | None = None) -> list[argparse.Namespace]:
    """One complete set of settings per model. specs: the models of the command line; without any, the file's."""
    common = layers(args, file)
    entries = [(split_model(s), True) for s in specs] or [(m, False) for m in (file.models if file else [])]
    out = []
    for entry, strongest in entries:
        a = argparse.Namespace(**vars(common))
        a.model, a.name = entry["model"], entry.get("name")
        for key, value in entry.items():
            if key in BY_NAME and value is not None and (strongest or getattr(args, BY_NAME[key].key, None) is None):
                setattr(a, BY_NAME[key].key, value)
        out.append(a)
    return out


# ------------------------------------------------------------------------------------------------ `ember config`
def _show(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return str(v).lower()
    if v == float("inf"):
        return "off"
    return f"{v:g}" if isinstance(v, float) else str(v)


def default_file(every: bool = False, key: str | None = None) -> str:
    """What `ember config` prints: the settings people change, a line each; with every (`--all`), all of them, explained."""
    if not every:
        return f"""\
# Ember's settings. Start with: ember serve --config ember.yaml
model: openai/gpt-oss-20b      # a name from huggingface.co, a folder or a .gguf file; this one needs a GPU with 24 GB

host: 127.0.0.1                # 0.0.0.0 lets other machines in; then set a key
port: 8000
#api-key: {key or "a-key-with-16-or-more-characters"}
#api-keys-file: keys.txt       # a key for each person, in a file of its own

#models-dir: /data/models      # keep downloaded models on another disk
#quant: q4                     # weights in 4 bits; without this line Ember does it when 16 bits do not fit
#max-seq: 65536                # longest conversation, in tokens; without this line, as much as fits
#kv-cache-mb: 6300             # GPU memory for conversations; without this line, room for up to 3 of the longest
sleep-after: 300               # seconds without requests until the model leaves the GPU; off = never

max-tokens: 8192               # longest reply, if a request does not say
#temperature: 0.7              # how much chance is in the replies, 0 = none; without this line, as the model's makers say
#log-requests: false           # no line in the log for each request

# A # in front switches a line off. After a change: ember restart --config ember.yaml. All other settings: ember config --all
"""
    out = ["# All of Ember's settings, with their defaults. Take away the # in front of one to change it; an empty value: Ember decides.",
           "# Settings marked [per model] can also stand in a model's entry under `models:`.", "",
           "model: Qwen/Qwen2.5-1.5B-Instruct"]
    for s in TABLE:
        if s.group:
            out += ["", f"# ---- {s.group}"]
        out += [""] + textwrap.wrap(s.help + (" [per model]" if s.per_model else ""), 118, initial_indent="# ", subsequent_indent="# ")
        out.append(f"#{s.name}: {_show(s.default)}".rstrip())
    return "\n".join(out) + "\n"


def describe(file: File) -> str:
    """What a file changes, for `ember config FILE`."""
    lines = [f"model {m['model']}" + (f"  ({own})" if (own := ", ".join(f"{k}: {_show(v)}" for k, v in m.items() if k != "model")) else "")
             for m in file.models]
    lines += [f"{k}: {'(set, not shown)' if BY_NAME[k].secret and v else _show(v)}" for k, v in file.top.items()]
    return "\n".join(lines) or "nothing: all defaults"
