"""Step 120g: `ember connect opencode` writes settings that keep what was there."""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ember.cli import connect
from ember.loading.hub import ModelError

MODELS = [{"id": "openai/gpt-oss-20b", "context_length": 65536}, {"id": "small", "context_length": 4096}]


@pytest.fixture
def url(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("EMBER_API_KEY", raising=False)

    class H(BaseHTTPRequestHandler):
        key = None

        def do_GET(self):
            ok = self.key is None or self.headers.get("Authorization") == f"Bearer {self.key}"
            self.send_response(200 if ok else 401)
            self.end_headers()
            self.wfile.write(json.dumps({"data": MODELS} if ok else {}).encode())

        def log_message(self, *a):
            pass

    s = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    H.url = f"http://127.0.0.1:{s.server_port}"
    yield H
    s.shutdown()


def run(url, **kw):
    said = []
    path = connect.opencode(url.url, say=said.append, **kw)
    return json.loads(path.read_text()), "\n".join(said)


def test_new_file(url, tmp_path):
    c, said = run(url)
    assert c["enabled_providers"] == ["ember"] and c["model"] == c["small_model"] == "ember/openai/gpt-oss-20b"
    e = c["provider"]["ember"]
    assert e["options"] == {"baseURL": url.url + "/v1", "apiKey": "none"}
    assert e["models"]["openai/gpt-oss-20b"]["limit"] == {"context": 65536, "output": 8192}
    assert e["models"]["small"]["limit"] == {"context": 4096, "output": 1024}
    assert not (tmp_path / "opencode.json.bak").exists() and "opencode" in said
    assert "nothing to change" in run(url)[1]


def test_keeps_what_is_there(url, tmp_path):
    old = {"model": "anthropic/x", "theme": "dark", "enabled_providers": ["anthropic"], "provider": {"other": {"name": "Other"}}}
    (tmp_path / "opencode.json").write_text(json.dumps(old))
    c, said = run(url)
    assert c["model"] == "anthropic/x" and c["theme"] == "dark" and c["provider"]["other"] == {"name": "Other"}
    assert c["enabled_providers"] == ["anthropic", "ember"] and "/models" in said
    assert json.loads((tmp_path / "opencode.json.bak").read_text()) == old


def test_comments_are_not_touched(url, tmp_path):
    f = tmp_path / "opencode.jsonc"
    f.write_text('{ // mine\n "theme": "dark" }')
    with pytest.raises(ModelError, match='"ember"'):
        run(url)
    assert f.read_text().startswith("{ // mine") and not (tmp_path / "opencode.json").exists()


def test_key(url, monkeypatch):
    url.key = "sk-1"
    with pytest.raises(ModelError, match="EMBER_API_KEY"):
        run(url)
    monkeypatch.setenv("EMBER_API_KEY", "sk-1")
    c, _ = run(url)
    assert c["provider"]["ember"]["options"]["apiKey"] == "{env:EMBER_API_KEY}" and "sk-1" not in json.dumps(c)


def test_choice_and_place(url, monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    c, said = run(url, model="small", everywhere=True)
    assert c["model"] == "ember/small" and "--max-seq" in said
    assert (tmp_path / "home/.config/opencode/opencode.json").exists()
    with pytest.raises(ModelError, match="it has: openai/gpt-oss-20b, small"):
        run(url, model="big")


def test_no_server(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ModelError, match="ember serve"):
        connect.opencode("http://127.0.0.1:9")
