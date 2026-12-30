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
