"""`ember connect opencode`: tells a coding agent about the models that a running Ember serves (BUILD_LOG Step 120g).

It asks the server which models it has and writes them into OpenCode's settings, `opencode.json`. What is in the file
already stays; a file that is not plain JSON is not touched.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

from ..loading.hub import ModelError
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
    raise wrong


def served(url: str, key: str | None) -> list[dict]:
    """The models of the server at `url`."""
    req = urllib.request.Request(f"{url}/v1/models", headers={"Authorization": f"Bearer {key}"} if key else {})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            models = json.load(r)["data"]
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


def settings_for(models: list[dict], first: str, url: str, key: str | None, old: dict) -> dict:
    """OpenCode's settings with Ember in them. A new file uses Ember alone, so that nothing is sent to a cloud model by
    accident; in a file that exists, the user's own choices win."""
    new = dict(old)
    if not old:
        new["$schema"] = "https://opencode.ai/config.json"
        new["enabled_providers"] = ["ember"]
    elif isinstance(old.get("enabled_providers"), list) and "ember" not in old["enabled_providers"]:
        new["enabled_providers"] = [*old["enabled_providers"], "ember"]
    new.setdefault("model", f"ember/{first}")
    new.setdefault("small_model", new["model"] if new["model"].startswith("ember/") else f"ember/{first}")
    new["provider"] = {**(old.get("provider") or {}), "ember": {
        "npm": "@ai-sdk/openai-compatible",
        "name": "Ember",
        "options": {"baseURL": f"{url}/v1", "apiKey": key or "none"},
        "models": {m["id"]: {"name": m["id"].rsplit("/", 1)[-1],
                             "limit": {"context": m["context_length"], "output": min(8192, m["context_length"] // 4)}} for m in models}}}
    return new


def opencode(url: str | None = None, model: str | None = None, everywhere: bool = False, say=print) -> Path:
    url = servers.find_url(url)
    models, _, key = open_door(url)
    names = [m["id"] for m in models]
    if model and model not in names:
        raise ModelError(f"the server has no model {model!r}; it has: {', '.join(names)}")
    first = model or names[0]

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
    new = settings_for(models, first, url, key, old)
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
