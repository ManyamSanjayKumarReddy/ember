"""`ember connect`: tells coding agents about the models that a running Ember serves.

`ember connect opencode` asks the server which models it has and writes them into OpenCode's settings, `opencode.json` (BUILD_LOG
Step 120g). What is in the file already stays; a file that is not plain JSON is not touched. The other forms print text to copy, with
this server's address, model and lengths in it (Step 133): for a terminal on another machine, for other agents, or a message for any
agent. What is to be copied goes to stdout, remarks to stderr; the key is in neither, unless --show-key asks for it.
"""
from __future__ import annotations

import json
import shlex
import sys
import urllib.error
import urllib.request
from pathlib import Path

from ..loading.hub import ModelError
from .. import screen
from . import servers

EVERYWHERE = Path("~/.config/opencode")


class WrongKey(ModelError):
    pass


def open_door(url: str) -> tuple[list[dict], str | None, str | None]:
    """(the models, the key that opened, how OpenCode's settings name that key). Tries the user's own key, then the one the server left
    for this user, then none."""
    wrong = None
    for key, name in [*servers.keys_for(url), (None, None)]:
        try:
            return served(url, key), key, name
        except WrongKey as e:
            wrong = e
    if not (sys.stdin.isatty() and sys.stderr.isatty()):
        raise wrong
    import getpass                          # Step 133: asked for once, kept in a file that only this user can read
    print(f"The server at {url} wants its key: `api-key` in its settings file, or what EMBER_API_KEY was when it started.", file=sys.stderr)
    key = getpass.getpass("Key (it stays invisible while you type or paste): ").strip()
    if not key or not key.isascii() or any(c.isspace() for c in key):
        raise ModelError("that is no key: it has only letters, digits and signs, without spaces")
    try:
        models = served(url, key)
    except WrongKey:
        raise ModelError(f"the server at {url} does not know this key") from None
    path = servers.key_path_of(url)
    servers.write_private(path, key)
    print(f"Kept in {path}, which only you can read.", file=sys.stderr)
    return models, key, "{file:%s}" % path


def ask(url: str, path: str, key: str | None) -> dict:
    req = urllib.request.Request(url + path, headers={"Authorization": f"Bearer {key}"} if key else {})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.load(r)


def served(url: str, key: str | None) -> list[dict]:
    """The models of the server at `url`."""
    try:
        models = ask(url, "/v1/models", key)["data"]
    except urllib.error.HTTPError as e:
        if e.code == 401:
            raise WrongKey(f"the server at {url} wants a key, the one it was started with. Set it here, for this command and for OpenCode: "
                           "export EMBER_API_KEY=THE_KEY") from None
        raise ModelError(f"the server at {url} answered with an error ({e.code}); is it Ember?") from None
    except (OSError, ValueError, KeyError, TypeError):
        raise ModelError(f"no Ember found at {url}. Start it first: ember serve openai/gpt-oss-20b -d "
                         "(another address: --url http://HOST:PORT)") from None
    if not models:
        raise ModelError(f"the server at {url} has no models")
    return models


def settings_for(models: list[dict], first: str, url: str, key: str | None, old: dict, chosen: bool = False) -> dict:
    """OpenCode's settings with Ember in them. A new file uses Ember alone, so that nothing is sent to a cloud model by
    accident; in a file that exists, the user's own choices win."""
    new = dict(old)
    if not old:
        new["$schema"] = "https://opencode.ai/config.json"
        new["enabled_providers"] = ["ember"]
    elif isinstance(old.get("enabled_providers"), list) and "ember" not in old["enabled_providers"]:
        new["enabled_providers"] = [*old["enabled_providers"], "ember"]
    names = [m["id"] for m in models]
    for which in ("model", "small_model"):                      # one that Ember no longer has, or another one was asked for
        was = str(new.get(which, ""))
        if was.startswith("ember/") and (chosen or was.removeprefix("ember/") not in names):
            del new[which]
    new.setdefault("model", f"ember/{first}")
    new.setdefault("small_model", new["model"] if new["model"].startswith("ember/") else f"ember/{first}")
    new["provider"] = {**(old.get("provider") or {}), "ember": {
        "npm": "@ai-sdk/openai-compatible",
        "name": "Ember",
        "options": {"baseURL": f"{url}/v1", "apiKey": key or "none"},
        "models": {m["id"]: {"name": m["id"].rsplit("/", 1)[-1], "limit": {"context": m["context_length"], "output": longest_reply(m)}}
                   for m in models}}}
    return new


def longest_reply(m: dict) -> int:
    return min(8192, m["context_length"] // 4)


def choose(models: list[dict], model: str | None) -> dict:
    m = next((m for m in models if m["id"] == model), None) if model else models[0]
    if m is None:
        raise ModelError(f"the server has no model {model!r}; it has: {', '.join(m['id'] for m in models)}")
    return m


def opencode(url: str | None = None, model: str | None = None, everywhere: bool = False, say=print, address: str | None = None) -> Path:
    url = servers.find_url(url)
    models, _, key = open_door(url)
    names = [m["id"] for m in models]
    first = choose(models, model)["id"]
    url = address or url

    folder = EVERYWHERE.expanduser() if everywhere else Path.cwd()
    path = folder / "opencode.json"
    if (folder / "opencode.jsonc").exists() and not path.exists():
        path = folder / "opencode.jsonc"
    old, text = {}, None
    if path.exists():
        text = path.read_text()
        try:
            old = json.loads(text) if text.strip() else {}
        except ValueError:
            old = None
        if not isinstance(old, dict) or not isinstance(old.get("provider") or {}, dict) or not isinstance(old.get("model", ""), str):
            block = json.dumps({"provider": settings_for(models, first, url, key, {})["provider"]}, indent=2)
            raise ModelError(f"{path} is not plain JSON (it may have comments), so it was left as it is. Add this to it:\n{block}")
    new = settings_for(models, first, url, key, old, chosen=model is not None)
    folder.mkdir(parents=True, exist_ok=True)
    if text is not None and new != old:
        path.with_name(path.name + ".bak").write_text(text)
    if new != old:
        path.write_text(json.dumps(new, indent=2) + "\n")

    say(f"{path}: {'nothing to change' if new == old else 'added Ember' if old else 'written'} ({', '.join(names)})")
    if text is not None and new != old:
        say(f"  the file as it was: {path.name}.bak")
    if new["model"] != f"ember/{first}":
        say(f"  OpenCode still starts with {new['model']}; choose Ember there with /models")
    small = min(m["context_length"] for m in models if m["id"] == first)
    if small < 32768:
        say(f"  {first} takes conversations of {small:,} tokens: short for an agent. Start Ember with a larger --max-seq, "
            "then run this again")
    if key and "env:" in key:
        say("  OpenCode reads the key from EMBER_API_KEY: set it there too")
    say("Now start OpenCode" + (": opencode" if everywhere else " in this folder: opencode"))
    return path


# ------------------------------------------------------------------------------------------------ Step 133: text to copy
# Runs on the other machine, which has Python but not Ember. The key is typed in there, never part of the text.
PASTE = """\
python3 - <<'EMBER'
import getpass, json, os, pathlib, urllib.request
ember = {ember}
model = {model}
folder = pathlib.Path.home() / ".config/opencode"
file = folder / "opencode.json"
if (folder / "opencode.jsonc").exists() and not file.exists():
    file = folder / "opencode.jsonc"
folder.mkdir(parents=True, exist_ok=True)
text = file.read_text() if file.exists() else ""
try:
    new = json.loads(text) if text.strip() else {{"$schema": "https://opencode.ai/config.json", "enabled_providers": ["ember"]}}
    new["provider"] = {{**(new.get("provider") or {{}}), "ember": ember}}
except (ValueError, TypeError, AttributeError):
    raise SystemExit(f"{{file}} is not plain JSON (it may have comments), so nothing was changed")
only = new.get("enabled_providers")
if isinstance(only, list) and "ember" not in only:
    only.append("ember")
for which in ("model", "small_model"):
    if str(new.get(which, "ember/")).startswith("ember/"):
        new[which] = model
key = "none"
if {wants_key}:
    key = getpass.getpass("Ember's API key (it stays invisible): ").strip()
    if not key:
        raise SystemExit("No key, so nothing was changed")
    secret = folder / "ember.key"
    with open(os.open(secret, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        os.fchmod(f.fileno(), 0o600)
        f.write(key)
    ember["options"]["apiKey"] = "{{file:%s}}" % secret
if text:
    file.with_name(file.name + ".bak").write_text(text)
file.write_text(json.dumps(new, indent=2) + "\\n")
print(f"Written: {{file}}")
url = ember["options"]["baseURL"] + "/models"
try:
    urllib.request.urlopen(urllib.request.Request(url, headers={{"Authorization": f"Bearer {{key}}", "User-Agent": "ember"}}), timeout=15).read()
    print(f"Ember answers. Start OpenCode; it begins with {{new['model']}}")
except OSError as e:
    print(f"But Ember does not answer at {{url}}: {{e}}")
EMBER
"""

PROMPT = """\
Please set yourself up to use my own model server, so that I can choose its model in you. It is Ember, a server with OpenAI's chat completions API.

The server:
- Base URL: {base}
- Model: {model}
- Longest conversation: {context} tokens; longest reply: {reply} tokens
- API key: {key}

What to do:
1. Find out which program you are and where it keeps its settings for model providers. If you are not sure, ask me.
2. Show me what you want to change, and keep a copy of the old settings file. Leave my other providers as they are.
3. Add a provider called "Ember" of the kind "OpenAI-compatible", with the values above. Use exactly this model name and these two lengths.
{key_step}
5. Check it: GET {base}/models must list the model. Then tell me how to choose it, and whether I must restart you.

Good to know:
- Ember has /v1/chat/completions with streaming and tool calls. It has neither OpenAI's Responses API nor Anthropic's Messages API. If you can only use one of those, say so and stop.
- In OpenCode, edit the settings file; the form "Custom provider" of its app may not save. In ~/.config/opencode/opencode.json, inside "provider":
{block}
"""


def run(agent: str | None, url: str | None = None, model: str | None = None, everywhere: bool = False, address: str | None = None,
        text: bool = False, show_key: bool = False) -> None:
    if address is not None:
        address = address.rstrip("/").removesuffix("/v1")
        if not address.startswith(("http://", "https://")) or not address.partition("://")[2]:
            raise ModelError("--address is a whole address, for example https://my-box.example.com or http://192.168.1.20:8000")
    if text and agent != "opencode":
        raise ModelError("--print belongs to `ember connect opencode`; the others print their text anyway")
    if agent == "opencode" and not text:
        opencode(url, model, everywhere, address=address)
        return
    url = servers.find_url(url)
    models, key, name = open_door(url)
    m = choose(models, model)
    first, base = m["id"], f"{address or url}/v1"
    away = address is not None                  # the text is for another machine: nothing of this one's files in it
    shown = key if show_key and key else None
    if agent is None:
        return overview(models, m, base, key, show_key)
    if agent == "opencode":
        provider = settings_for(models, first, address or url, None, {})["provider"]["ember"]
        print(PASTE.format(ember=json.dumps(provider, indent=1), model=json.dumps(f"ember/{first}"), wants_key=key is not None), end="")
        screen.say(screen.dim("\nCopy all of it into a terminal on the machine where OpenCode runs (Linux or macOS)."
                              + (" It asks for the key there." if key else "")))
    elif agent == "aider":
        file = name.removeprefix("{file:").removesuffix("}") if name else ""
        secret = shlex.quote(shown) if shown else "none" if not key else "YOUR_KEY" if away else \
            '"$EMBER_API_KEY"' if "env:" in name else f'"$(cat {shlex.quote(file)})"'
        print(f"export OPENAI_API_BASE={shlex.quote(base)}\nexport OPENAI_API_KEY={secret}\naider --model {shlex.quote(f'openai/{first}')}")
    elif agent == "cline":
        print(f"API Provider:         OpenAI Compatible\nBase URL:             {base}\nAPI Key:              {shown or ('YOUR_KEY' if key else 'none')}\n"
              f"Model ID:             {first}\nContext Window Size:  {m['context_length']}\nMax Output Tokens:    {longest_reply(m)}")
        screen.say(screen.dim("\nIn VS Code: Cline's settings (the gear)."))
    elif agent == "continue":
        quoted = json.dumps                     # a JSON string is a YAML string too
        print(f"models:\n  - name: Ember\n    provider: openai\n    model: {quoted(first)}\n    apiBase: {quoted(base)}\n"
              f"    apiKey: {quoted(shown or ('YOUR_KEY' if key else 'none'))}\n    capabilities: [tool_use]\n    roles: [chat, edit, apply]\n"
              f"    defaultCompletionOptions:\n      contextLength: {m['context_length']}\n      maxTokens: {longest_reply(m)}")
        screen.say(screen.dim("\nFor Continue's config.yaml."))
    else:
        block = json.dumps({"ember": settings_for([m], first, address or url, "{file:~/.config/opencode/ember.key}" if key else None, {})["provider"]["ember"]}, indent=2)
        print(PROMPT.format(base=base, model=first, context=m["context_length"], reply=longest_reply(m), block=block,
                            key="needed. It is not in this text, on purpose" if key else 'none needed; where a field must not be empty, write "none"',
                            key_step="4. The key: do not ask me to write it into this chat, and never print it. Let the settings name the environment variable "
                                     "EMBER_API_KEY, or a file that only I can read, and give me the command that asks me for the key and puts it there."
                                     if key else "4. There is no key to store."), end="")
        screen.say(screen.dim("\nCopy all of it into the agent's chat."))
    if key and not shown and (agent in ("cline", "continue") or (agent == "aider" and secret == "YOUR_KEY")):
        screen.say(screen.dim("YOUR_KEY: `ember connect --show-key` shows it."))
    if address is None and servers.is_local(url) is not None and (agent == "prompt" or text):
        screen.say(screen.dim(f"{base} works on this machine only. For another one: --address http://HOST:{servers.is_local(url)} (or its public address), "
                              "and Ember must run with `host: 0.0.0.0` and a key."))


def overview(models: list[dict], m: dict, base: str, key: str | None, show_key: bool) -> None:
    rows = [("Address", base, "")]
    rows += [("Model" if i == 0 else "", o["id"], f"conversations up to {o['context_length']:,} tokens, replies up to {longest_reply(o):,}") for i, o in enumerate(models)]
    rows.append(("Key", key if key and show_key else "needed" if key else "none", "to see it: ember connect --show-key" if key and not show_key else
                 "" if key else "where an agent insists on one, write: none"))
    todo = [("OpenCode, here", "ember connect opencode", "writes opencode.json in this folder; --global: for all folders"),
            ("OpenCode, elsewhere", "ember connect opencode --print", "text for a terminal there; its address: --address URL"),
            ("Any other agent", "ember connect prompt", "a message to copy into it: it sets itself up"),
            ("By hand", "ember connect aider", "or cline, or continue")]
    print()
    for label, what, more in rows:
        print(f"  {label:<9}{screen.bold(what, sys.stdout)}" + (screen.dim(f"   {more}", sys.stdout) if more else ""))
    print()
    for label, what, more in todo:
        print(f"  {label:<21}{screen.bold(f'{what:<32}', sys.stdout)}{screen.dim(more, sys.stdout)}")
    print()
