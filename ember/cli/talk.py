"""`ember chat` with a server that runs already (BUILD_LOG Step 131): no second copy of the model."""
from __future__ import annotations

import http.client
import json
import urllib.error
import urllib.request
from typing import Iterator

from ..loading.hub import ModelError


def reply(url: str, key: str | None, body: dict) -> Iterator[tuple[str, str]]:
    """("thinking" | "text", piece) as the server writes them."""
    headers = {"Content-Type": "application/json"} | ({"Authorization": f"Bearer {key}"} if key else {})
    req = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body | {"stream": True}).encode(), headers)
    try:
        with urllib.request.urlopen(req) as r:
            for line in r:
                if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                    continue
                part = json.loads(line[6:])
                if "error" in part:
                    raise ModelError(part["error"].get("message", "the server had an error"))
                for c in part.get("choices", []):
                    for name, what in (("reasoning_content", "thinking"), ("content", "text")):
                        if c.get("delta", {}).get(name):
                            yield what, c["delta"][name]
    except urllib.error.HTTPError as e:
        try:
            why = json.load(e)["error"]["message"]
        except (ValueError, KeyError, TypeError):
            why = f"error {e.code}"
        raise ModelError(why) from None
    except (OSError, http.client.HTTPException):
        raise ModelError(f"the server at {url} does not answer any more") from None
