"""API keys and limits per key (BUILD_LOG Step 115). An ASGI layer in front of the server; without keys it is not there.

Keys come from the settings file (`api-key`: one), the environment (EMBER_API_KEY: one, or several with commas) or a file with a line per key:

    # name   key                    limits (optional)                             may sleep, wake and unload models
    alice    sk-3f0c...             requests-per-minute=60 requests-at-once=4
    boss     sk-91ab...             admin

They are never flags (`ps` shows those), never logged, and only their hashes are kept in memory.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import secrets
import stat
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from ..settings import SettingsError, integer

LIMITS = ("requests-per-minute", "requests-at-once")
SHORTEST = 16                   # characters; a shorter key can be guessed


def new_key() -> str:
    return secrets.token_hex(24)


def check_length(secret: str, where: str) -> str:
    if len(secret) < SHORTEST:
        raise SettingsError(f"{where}: a key needs at least {SHORTEST} characters, so that nobody can guess it; this one has {len(secret)}. "
                            f"Here is a good one, made just now: {new_key()}")
    if not secret.isascii() or any(c.isspace() or c == "," for c in secret):
        raise SettingsError(f"{where}: a key may have only letters, digits and signs without spaces or commas")
    return secret


NO_KEY = "No API key, or a wrong one. Send it as `Authorization: Bearer KEY`; with curl: -H \"Authorization: Bearer KEY\""
COUNTED = ("/v1/chat/completions", "/v1/completions")


@dataclass
class Key:
    name: str
    digest: bytes
    per_minute: int | None = None
    at_once: int | None = None
    admin: bool = False
    recent: deque = field(default_factory=deque)        # when the requests of the last minute came
    running: int = 0

    def wait(self, now: float) -> tuple[float, str] | None:
        """(seconds until the next request may come, why), or None: it may come now."""
        while self.recent and now - self.recent[0] >= 60:
            self.recent.popleft()
        if self.per_minute is not None and len(self.recent) >= self.per_minute:
            return 60 - (now - self.recent[0]), f"more than {self.per_minute} requests per minute"
        if self.at_once is not None and self.running >= self.at_once:
            return 1.0, f"more than {self.at_once} requests at once"
        return None


def _digest(secret: str) -> bytes:
    return hashlib.sha256(secret.encode()).digest()


def _read_file(path: Path, per_minute: int | None, at_once: int | None, quiet: bool = False) -> list[Key]:
    try:
        lines = path.read_text().splitlines()
        mode = path.stat().st_mode
    except (OSError, UnicodeDecodeError) as e:
        raise SettingsError(f"cannot read the keys in {path}: {getattr(e, 'strerror', None) or 'not a text file'}. api-keys-file names a file with a line "
                            "for each person: name key. For one key, take that setting out and use api-key") from None
    if mode & (stat.S_IRGRP | stat.S_IROTH) and not quiet:
        print(f"warning: other users of this machine can read {path}; chmod 600 it", file=sys.stderr)
    keys = []
    for i, line in enumerate(lines, 1):
        words = line.split("#")[0].split()
        if not words:
            continue
        # The messages name the line, never what is in it: it could be a key.
        if len(words) < 2 or len(words[1]) < SHORTEST:
            raise SettingsError(f"{path}, line {i}: expected `name key`, the key at least {SHORTEST} characters long")
        k = Key(words[0], _digest(words[1]), per_minute, at_once)
        for w in words[2:]:
            what, _, value = w.partition("=")
            if w == "admin":
                k.admin = True
            elif what in LIMITS:
                try:
                    n = integer(1)(value)
                except ValueError as e:
                    raise SettingsError(f"{path}, line {i}: {what} must be {e}") from None
                setattr(k, "per_minute" if what == LIMITS[0] else "at_once", n)
            else:
                raise SettingsError(f"{path}, line {i}: after the key come only {LIMITS[0]}=N, {LIMITS[1]}=N or admin")
        if any(k.name == o.name or k.digest == o.digest for o in keys):
            raise SettingsError(f"{path}, line {i}: this name or key is there twice")
        keys.append(k)
    if not keys:
        raise SettingsError(f"{path} holds no keys")
    return keys


def others_can_read(path: str | Path) -> bool:
    return bool(Path(path).expanduser().stat().st_mode & (stat.S_IRGRP | stat.S_IROTH))


def load_keys(file: str | None, per_minute: int | None = None, at_once: int | None = None, one: str | None = None,
              quiet: bool = False) -> list[Key]:
    """All keys; [] when access is open. one: the settings file's `api-key`. Takes EMBER_API_KEY out of the environment, so that no
    child process gets it. quiet: the command that started this one has warned already."""
    keys = _read_file(Path(file).expanduser(), per_minute, at_once, quiet) if file else []
    given = [("settings", one, "api-key")] if one else []
    given += [(f"environment-{i}", secret, "EMBER_API_KEY")
              for i, secret in enumerate(filter(None, (s.strip() for s in os.environ.pop("EMBER_API_KEY", "").split(","))), 1)]
    for name, secret, where in given:
        digest = _digest(check_length(secret, where))
        if not any(k.digest == digest for k in keys):
            keys.append(Key(name, digest, per_minute, at_once, admin=True))
    if not keys and (per_minute or at_once):
        raise SettingsError("requests-per-minute and requests-at-once count per key, but there are no keys: set api-key or api-keys-file")
    return keys


def error_body(status: int, message: str, code: str | None = None) -> dict:
    """OpenAI's form of an error."""
    kind = {401: "authentication_error", 403: "permission_error", 429: "rate_limit_error"}.get(
        status, "server_error" if status >= 500 else "invalid_request_error")
    return {"error": {"message": message, "type": kind, "param": None, "code": code}}


def is_admin_path(path: str) -> bool:
    """Sleep, wake, unload, sleep_after: everything below /v1/models/ that changes something is a POST."""
    return path.startswith("/v1/models/")


class Gate:
    def __init__(self, app, keys: list[Key], log=None):
        self.app, self.keys, self.log = app, keys, log

    def find(self, headers: list[tuple[bytes, bytes]]) -> Key | None:
        given = next((v for k, v in headers if k == b"authorization"), b"")
        scheme, _, secret = given.partition(b" ")
        digest = hashlib.sha256(secret.strip()).digest()
        found = None
        for k in self.keys:                     # all of them, whichever fits
            if hmac.compare_digest(digest, k.digest):
                found = k
        return found if scheme.lower() == b"bearer" else None

    async def refuse(self, scope, send, status: int, message: str, code: str, headers: list = [], why: str | None = None):
        if self.log is not None:
            self.log.refused(scope["method"], scope["path"], status, why or message.split(". ")[0])
        body = json.dumps(error_body(status, message, code)).encode()
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()), *headers]})
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            if scope["type"] == "lifespan":
                await self.app(scope, receive, send)
            return
        path, method = scope["path"], scope["method"]
        key = self.find(scope["headers"])
        if key is None:
            if method in ("GET", "HEAD") and path == "/health":
                body = b'{"status":"ok"}'
                await send({"type": "http.response.start", "status": 200,
                            "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
                return await send({"type": "http.response.body", "body": b"" if method == "HEAD" else body})
            if method in ("GET", "HEAD") and path in OPEN:
                return await self.app(scope, receive, send)
            return await self.refuse(scope, send, 401, NO_KEY, "invalid_api_key",
                                     [(b"www-authenticate", b"Bearer")], why=what_came(scope["headers"]))
        scope["ember_key"] = key.name
        if is_admin_path(path) and method not in ("GET", "HEAD") and not key.admin:
            return await self.refuse(scope, send, 403, "This key may not change the state of models.", "admin_only")
        if path not in COUNTED or method != "POST":
            return await self.app(scope, receive, send)
        now = time.monotonic()
        wait = key.wait(now)
        if wait is not None:
            return await self.refuse(scope, send, 429, f"This key has {wait[1]}. Try again in {math.ceil(wait[0])} s.", "rate_limit_exceeded",
                                     [(b"retry-after", str(math.ceil(wait[0])).encode())])
        key.recent.append(now)
        key.running += 1
        try:
            await self.app(scope, receive, send)        # returns after a stream's last byte, or when the client has gone
        finally:
            key.running -= 1


def what_came(headers: list[tuple[bytes, bytes]]) -> str:
    """For the log (Step 133): why a request was refused, without anything of the key that came."""
    given = next((v for k, v in headers if k == b"authorization"), None)
    if given is None:
        return "no key came with it"
    scheme, _, secret = given.partition(b" ")
    secret = secret.strip()
    if scheme.lower() != b"bearer":
        return "the key must come as `Authorization: Bearer KEY`"
    if secret.lower() in (b"", b"none", b"undefined", b"null"):
        return "an empty key came with it; is EMBER_API_KEY set where the client runs?"
    if secret.startswith((b"{env:", b"{file:", b"$")):
        return "the name of a variable or a file came with it, instead of the key"
    return "a wrong key came with it"


OPEN = ("/",)                   # the chat page (Step 117)


def from_another_site(headers) -> bool:
    """A browser sent this from a page that is not ours."""
    origin = headers.get("origin")
    return origin is not None and origin.partition("://")[2].lower() != headers.get("host", "").lower()


def is_this_machine(host: str) -> bool:
    import ipaddress
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def warn_if_open(host: str, keys: list[Key]) -> None:
    if not keys and not is_this_machine(host):
        print(f"warning: listening on {host} without an API key: everybody who can reach this machine can use the models, and put them to sleep. "
              "Set `api-key` in the settings file (`ember config` writes one), or listen on 127.0.0.1", file=sys.stderr)
