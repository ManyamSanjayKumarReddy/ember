"""Step 131: servers in the background, and what the other commands know about them. No model: a small process plays the server."""
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ember.cli import servers
from ember.loading.hub import ModelError


@pytest.fixture(autouse=True)
def home(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.delenv("EMBER_API_KEY", raising=False)
    monkeypatch.delenv(servers.BACKGROUND, raising=False)
    return tmp_path / "ember"


@pytest.fixture
def server():
    """Starts processes that have a note, as `ember serve` does."""
    children = []

    def start(port, code="import time; time.sleep(60)", **what):
        c = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE)
        children.append(c)
        n = servers.Note("127.0.0.1", port, ["m"])
        n.what.update(pid=c.pid, born=servers.born(c.pid))
        n.write(**({"ready": True, "background": True} | what))
        return c
    yield start
    for c in children:
        c.kill()
        c.wait()


def test_ps_and_stop(home, server, capsys):
    servers.ps()
    assert "No Ember is running" in capsys.readouterr().out
    a = server(9001)
    server(9002, ready=False, background=False)
    servers.ps()
    out = capsys.readouterr().out.splitlines()
    assert "9001" in out[1] and "ready" in out[1] and "starting, in a terminal" in out[2]
    with pytest.raises(ModelError, match="ember stop 9001, ember stop 9002"):
        servers.stop()
    servers.stop(9001)
    assert a.wait(5) == -15 and [r["port"] for r in servers.running()] == [9002]
    with pytest.raises(ModelError, match="9002"):
        servers.stop(9001)


def test_stop_one_that_does_not_listen(server, capsys):
    c = server(9001, "import signal, time; signal.signal(15, signal.SIG_IGN); print(1, flush=True); time.sleep(60)")
    c.stdout.readline()
    servers.stop(patience=0.3)
    assert c.wait(5) == -9


def test_a_number_given_out_again_is_not_our_server(home, server):
    server(9001, born="1")
    assert servers.running() == [] and not (home / "run/9001.json").exists()


def test_note_of_another_process_stays(home, server):
    server(9001)
    servers.Note("127.0.0.1", 9001, ["x"]).remove()
    assert (home / "run/9001.json").exists()


def test_port_taken(server):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        with pytest.raises(ModelError, match="another program"):
            servers.check_port("127.0.0.1", port)
        server(port)
        with pytest.raises(ModelError, match=f"ember stop {port}"):
            servers.check_port("127.0.0.1", port)
    servers.check_port("127.0.0.1", port)
    with pytest.raises(ModelError, match="no address"):
        servers.check_port("no.such.host.invalid", port)


def test_logs(home, server, capsys):
    with pytest.raises(ModelError, match="serve -d"):
        servers.logs()
    p = servers.log_path(9001)
    p.parent.mkdir(parents=True)
    p.write_text("".join(f"line {i}\n" for i in range(100)))
    servers.logs(lines=2)                                   # the server is gone: the newest log
    assert capsys.readouterr().out == "line 98\nline 99\n"
    servers.logs(9001, follow=True, lines=1)                # does not wait for a server that has stopped
    assert "has stopped" in capsys.readouterr().err
    server(9002, background=False)
    with pytest.raises(ModelError, match="terminal"):
        servers.logs(9002)


def test_start(home, monkeypatch, tmp_path, capfd):
    """The parent waits until the child says it is ready, and shows why one did not start."""
    me = tmp_path / "ember"                                 # the command, as pip installs it
    root = Path(__file__).resolve().parents[2]
    me.with_name("bin").mkdir()
    me = me.with_name("bin") / "ember"
    me.write_text(f"""import sys, time; sys.path.insert(0, {str(root)!r})
from ember.cli import servers
print("loading", sys.argv[1:], flush=True)
if "bad" in sys.argv: sys.exit("no such model")
n = servers.Note("127.0.0.1", 9003, ["m"]); n.write(); time.sleep(0.3); n.write(ready=True); time.sleep(60)
""")
    monkeypatch.setattr(sys, "argv", [str(me)])
    r = servers.start(["serve", "m", "-d"], 9003, dict(os.environ))
    assert r["background"] and r["ready"] and "loading ['serve', 'm', '-d']" in capfd.readouterr().err
    assert os.getsid(r["pid"]) == r["pid"]                  # closing the terminal does not end it
    servers.stop()
    with pytest.raises(ModelError, match="did not start"):
        servers.start(["bad"], 9003, dict(os.environ))
    assert "no such model" in capfd.readouterr().err and servers.log_path(9003).with_suffix(".log.1").exists()


def test_key(home, server, monkeypatch):
    servers.keep_key(9001, "k" * 20)
    path = servers.key_path(9001)
    assert path.stat().st_mode & 0o777 == 0o600
    assert servers.keys_for("http://localhost:9001") == [("k" * 20, "{file:%s}" % path)]
    assert servers.keys_for("http://elsewhere:9001") == []  # never sent to another machine
    monkeypatch.setenv("EMBER_API_KEY", "mine")
    assert [k for k, _ in servers.keys_for("http://localhost:9001")] == ["mine", "k" * 20]
    servers.keep_key(9001, None)
    assert not path.exists()


def test_find_url(server):
    assert servers.find_url(None) == "http://localhost:8000" and servers.find_url("http://h:1/v1/") == "http://h:1"
    server(9001)
    assert servers.find_url(None) == "http://localhost:9001"
    server(9002)
    with pytest.raises(ModelError, match="--url http://localhost:9001"):
        servers.find_url(None)


# ------------------------------------------------------------------------------------------------ Step 133
def test_the_same_model_is_not_loaded_twice(server, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "model").mkdir()
    server(9001, specs=[str(tmp_path / "model"), "org/a"])
    with pytest.raises(ModelError, match="(?s)runs already, at http://localhost:9001.*ember restart 9001 --config my.yaml"):
        servers.not_twice(["model"], "my.yaml")             # the same folder, written in another way
    with pytest.raises(ModelError, match="ember stop 9001, then"):
        servers.not_twice(["org/b", "org/a"], None)
    servers.not_twice(["org/b"], None)


def test_how_a_server_was_started(server, tmp_path):
    import json
    folder = tmp_path / "project"
    folder.mkdir()
    code = "import time; print(1, flush=True); time.sleep(60)"
    c = subprocess.Popen([sys.executable, "-c", code, "serve", "m", "--port", "9001"], cwd=folder, stdout=subprocess.PIPE,
                         env={"EMBER_API_KEY": "a=b", servers.BACKGROUND: "1"})
    try:
        c.stdout.readline()
        argv, where, env = servers.how({"pid": c.pid, "port": 9001})
        assert (argv, where, env["EMBER_API_KEY"]) == (["serve", "m", "--port", "9001"], str(folder), "a=b") and servers.BACKGROUND not in env
        folder.rmdir()
        with pytest.raises(ModelError, match="is gone"):
            servers.how({"pid": c.pid, "port": 9001})
    finally:
        c.kill()
        c.wait()
    server(9002)
    with pytest.raises(ModelError, match="by hand"):        # not an `ember serve`
        servers.how(servers.pick(9002, "restart"))
    assert "a=b" not in json.dumps(servers.running())


@pytest.fixture
def cli(monkeypatch, tmp_path):
    """`ember ...` where nothing is loaded: what `serve -d` would have started."""
    from ember.cli import main
    monkeypatch.chdir(tmp_path)
    started = []
    monkeypatch.setattr(main, "resolve", lambda m: (m, None))
    monkeypatch.setattr(servers, "start", lambda argv, port, env: started.append((argv, port, dict(env))))
    monkeypatch.setattr(main, "DEFAULT_MODEL", None)
    return main.main, started


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_restart_with_a_file(cli, server, tmp_path, capsys):
    ember, started = cli
    port = free_port()
    old = server(port, specs=["org/a"], key=True)
    f = tmp_path / "ember.yaml"
    f.write_text(f"model: org/a\nprot: {port}\n")
    with pytest.raises(SystemExit, match="did you mean 'port'"):
        ember(["restart", "--config", "ember.yaml"])
    assert old.poll() is None and not started               # a mistake in the file ends nothing
    f.write_text(f"model: org/a\nport: {port}\n")
    with pytest.raises(SystemExit, match="runs already"):
        ember(["serve", "-d"])
    assert old.poll() is None and not started
    ember(["serve", "-d", "--device", "cpu", "--port", str(free_port())])       # asked for by name: a second copy
    assert old.poll() is None and len(started) == 1
    ember(["restart", "--config", "ember.yaml"])
    assert old.wait(5) == -15 and started[1][:2] == (["serve", "--config", str(f), "-d"], port)
    assert "wanted a key" in capsys.readouterr().err
    ember(["restart", "--config", "ember.yaml"])            # nothing runs: it starts
    assert len(started) == 3
    with pytest.raises(SystemExit, match="No Ember|no Ember"):
        ember(["restart"])


def test_restart_the_same_again(cli, server, monkeypatch, tmp_path):
    ember, started = cli
    port, folder = free_port(), tmp_path / "there"
    folder.mkdir()
    old = server(port, specs=["org/a"])
    env = {"PATH": os.environ["PATH"], "XDG_STATE_HOME": os.environ["XDG_STATE_HOME"], "EMBER_API_KEY": "k" * 20}
    monkeypatch.setattr(servers, "how", lambda r: (["serve", "org/a", "--port", str(port)], str(folder), dict(env)))
    with monkeypatch.context() as m:
        m.setattr(os, "environ", os.environ.copy())         # the command takes the old server's environment
        ember(["restart"])
    argv, p, got = started[0]
    assert old.wait(5) == -15 and argv == ["serve", "org/a", "--port", str(port), "-d"] and p == port
    assert got["EMBER_API_KEY"] == "k" * 20 and os.getcwd() == str(folder)


def test_config_file_with_a_key_is_private(tmp_path):
    root = Path(__file__).resolve().parents[2]
    f = tmp_path / "ember.yaml"
    f.touch(0o644)
    f.chmod(0o644)
    for flag in ([], ["-all"]):
        with open(f, "w") as out:
            subprocess.run([sys.executable, "-m", "ember.cli.main", "config", *flag], cwd=root, stdout=out, check=True)
        assert f.stat().st_mode & 0o777 == 0o600 and "api-key:" in f.read_text()


def test_totals_in_words():
    """Step 134. Numbers and the cause, never the text at the place of the change."""
    none = {"requests": 0, "seconds": {}, "prompt": {}, "reply": {}}
    assert servers.tell({"totals": none, "most_expensive": []}) == "No request is done yet."
    r = {"time": 0, "seconds": {"read": 6.9, "wrote": 1.0}, "prompt": {"read": 25503, "tokens": 40000}, "reply": {"tokens": 60},
         "read_again": 'about 9 tokens: the prompt changed at token 7. The place, in this prompt: "secret"'}
    said = servers.tell({"totals": {"requests": 44, "seconds": {"waited": 0, "woke": 0, "read": 28.3, "wrote": 95.0},
                                    "prompt": {"tokens": 1000, "from_cache": 920, "read": 80, "read_again": 40}, "reply": {"tokens": 5000}}, "most_expensive": [r]})
    assert "44 requests" in said and "(92%)" in said and "(50%)" in said and "7.9 s: read 25,503 of 40,000" in said and "changed at token 7" in said and "secret" not in said
