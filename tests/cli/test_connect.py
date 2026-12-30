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


# ------------------------------------------------------------------------------------------------ Step 133: text to copy
@pytest.fixture(autouse=True)
def state(monkeypatch, tmp_path_factory):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path_factory.mktemp("state")))


def test_a_model_that_is_gone_or_was_asked_for(url, tmp_path):
    f = tmp_path / "opencode.json"
    f.write_text(json.dumps({"model": "ember/old", "small_model": "ember/small"}))
    c, _ = run(url)
    assert (c["model"], c["small_model"]) == ("ember/openai/gpt-oss-20b", "ember/small")
    assert run(url, model="small")[0]["model"] == "ember/small"
    assert run(url)[0]["model"] == "ember/small"            # nothing asked for: the user's choice stays


def in_a_terminal(command, typed: str, env) -> str:
    """Runs it with a terminal of its own and types when it asks."""
    import os
    import pty
    pid, fd = pty.fork()
    if pid == 0:
        os.execvpe(command[0], command, env)
    out = b""
    try:
        while piece := os.read(fd, 4096):
            out += piece
            if typed and (b"invisible" in out) and out.rstrip().endswith(b":"):
                os.write(fd, typed.encode() + b"\n")
                typed = ""
    except OSError:                                         # it has ended
        pass
    os.waitpid(pid, 0)
    return out.decode()


@pytest.mark.parametrize("key", [None, "sk-0123456789abcdef"])
def test_text_for_another_machine(url, monkeypatch, tmp_path, capsys, key):
    import os
    url.key = key
    if key:
        monkeypatch.setenv("EMBER_API_KEY", key)
    connect.run("opencode", url.url, text=True, address=url.url + "/v1/")
    text = capsys.readouterr().out
    assert "sk-0123" not in text and not (tmp_path / "opencode.json").exists()
    home = tmp_path / "home"
    f = home / ".config/opencode/opencode.json"
    env = {"HOME": str(home), "PATH": os.environ["PATH"]}
    said = in_a_terminal(["bash", "-c", text], key or "", env)
    c = json.loads(f.read_text())
    assert "Ember answers" in said and "sk-0123" not in said
    assert c["enabled_providers"] == ["ember"] and c["model"] == c["small_model"] == "ember/openai/gpt-oss-20b"
    assert c["provider"]["ember"]["options"]["baseURL"] == url.url + "/v1" and set(c["provider"]["ember"]["models"]) == {"openai/gpt-oss-20b", "small"}
    secret = f.with_name("ember.key")
    if key:
        assert c["provider"]["ember"]["options"]["apiKey"] == "{file:%s}" % secret
        assert secret.read_text() == key and secret.stat().st_mode & 0o777 == 0o600
    else:
        assert c["provider"]["ember"]["options"]["apiKey"] == "none" and not secret.exists()
    f.write_text(json.dumps({"model": "other/x", "enabled_providers": ["other"], "provider": {"other": {}}}))
    in_a_terminal(["bash", "-c", text], key or "", env)
    c = json.loads(f.read_text())
    assert c["model"] == "other/x" and c["enabled_providers"] == ["other", "ember"] and set(c["provider"]) == {"other", "ember"}
    f.write_text("{ // mine\n}")
    assert "nothing was changed" in in_a_terminal(["bash", "-c", text], key or "", env) and f.read_text() == "{ // mine\n}"


@pytest.mark.parametrize("agent", [None, "aider", "cline", "continue", "prompt"])
def test_text_for_others(url, monkeypatch, capsys, agent):
    url.key = "sk-0123456789abcdef"
    monkeypatch.setenv("EMBER_API_KEY", url.key)
    connect.run(agent, url.url, address="https://box.example.com")
    out = capsys.readouterr()
    assert "https://box.example.com/v1" in out.out and "gpt-oss-20b" in out.out and url.key not in out.out + out.err
    assert url.url not in out.out                           # another machine cannot use this one's address
    if agent != "prompt":
        connect.run(agent, url.url, show_key=True)
        assert url.key in capsys.readouterr().out
    with pytest.raises(ModelError, match="whole address"):
        connect.run(agent, url.url, address="box:8000")
    with pytest.raises(ModelError, match="it has:"):
        connect.run(agent, url.url, model="big")


def test_continue_is_yaml(url, capsys):
    import yaml
    connect.run("continue", url.url)
    m = yaml.safe_load(capsys.readouterr().out)["models"][0]
    assert m["model"] == "openai/gpt-oss-20b" and m["apiKey"] == "none" and m["defaultCompletionOptions"]["contextLength"] == 65536


def test_asks_for_the_key_once(url, tmp_path):
    import os
    url.key = "sk-0123456789abcdef"
    root = str(Path(__file__).resolve().parents[2])
    code = f"import sys; sys.path.insert(0, {root!r}); from ember.cli.main import main; main(['connect', 'opencode', '--url', {url.url!r}])"
    env = {k: v for k, v in os.environ.items() if k != "EMBER_API_KEY"}
    said = in_a_terminal([sys.executable, "-c", code], url.key, env)
    assert "wants its key" in said and url.key not in said
    c = json.loads((tmp_path / "opencode.json").read_text())
    kept = Path(c["provider"]["ember"]["options"]["apiKey"].removeprefix("{file:").removesuffix("}"))
    assert kept.read_text() == url.key and kept.stat().st_mode & 0o777 == 0o600
    assert "nothing to change" in in_a_terminal([sys.executable, "-c", code], "", env)
    url.key = "sk-another-key-0123"
    assert "does not know this key" in in_a_terminal([sys.executable, "-c", code], "wrong", env) and kept.read_text() == "sk-0123456789abcdef"
