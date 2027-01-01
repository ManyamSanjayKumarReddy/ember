"""Step 114: one table for flags, file, environment and the default file."""
import argparse
import re

import pytest

from ember import settings
from ember.settings import BY_NAME, PER_MODEL, TABLE, SettingsError, default_file, for_models, read_file

# for every setting a value that is not its default, as text and as Ember reads it
OTHER = {"host": "0.0.0.0", "port": 9000, "api-key": "0123456789012345", "models-dir": "/m", "api-keys-file": "/keys", "requests-per-minute": 5, "requests-at-once": 6, "log-requests": False, "device": "cpu", "dtype": "float16", "quant": "int8", "max-seq": 100, "max-batch": 3, "threads": 2,
         "prefill": "w8a16", "prefill-chunk": 64, "warmup": True, "kv-cache-mb": 100, "prefix-cache-mb": 7, "kv-ram-mb": 9, "sleep-after": 12.5,
         "read-ahead": False, "gpu-mb": 1000, "ram-reserve-mb": 5, "turn": 0.5, "draft": "none", "spec-k": 3, "fixed-k": True, "temperature": 0.25, "top-k": 11,
         "top-p": 0.5, "min-p": 0.125, "repetition-penalty": 1.5, "max-tokens": 77, "seed": 42}


def parse(*argv) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    settings.add_flags(ap, serve=True)
    return ap.parse_args(argv)


def write(tmp_path, text: str):
    p = tmp_path / "ember.yaml"
    p.write_text(text)
    return p


def error(tmp_path, text: str) -> str:
    with pytest.raises(SettingsError) as e:
        read_file(write(tmp_path, text))
    return str(e.value).split("ember.yaml")[1]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for s in TABLE:
        monkeypatch.delenv(s.env, raising=False)


@pytest.mark.parametrize("s", TABLE, ids=lambda s: s.name)
def test_every_setting_in_every_way(s, tmp_path, monkeypatch):
    v = OTHER[s.name]
    shown = str(v).lower() if isinstance(v, bool) else str(v)
    assert v != s.default

    def get(args, file=None, spec="m"):
        return getattr(for_models(args, [spec], file)[0], s.key)
    assert get(parse()) == s.default
    if s.secret:                                                            # never a flag; its variable: server/access.py
        with pytest.raises(SystemExit):
            parse("--" + s.name, shown)
        assert get(parse(), read_file(write(tmp_path, f"{s.name}: {shown}\n"))) == v
        return
    assert get(parse(*(["--" + s.name] if v is True else ["--no-" + s.name] if v is False else ["--" + s.name, shown]))) == v
    assert get(parse(), read_file(write(tmp_path, f"{s.name}: {shown}\n"))) == v
    assert get(parse(), read_file(write(tmp_path, f"{s.key}: {shown}\n"))) == v
    if s.per_model:
        assert get(parse(), spec=f"m,{s.name}={shown}") == v
        assert getattr(for_models(parse(), [], read_file(write(tmp_path, f"models:\n  - model: m\n    {s.name}: {shown}\n")))[0], s.key) == v
    monkeypatch.setenv(s.env, shown)
    assert get(parse()) == v


def test_default_file_is_the_table(tmp_path):
    """Every setting stands in it once, with its default; with all the # taken away it changes nothing."""
    text = default_file(every=True)
    lines = re.findall(r"^#([a-z][a-z-]*):(.*)$", text, re.M)
    assert [k for k, _ in lines] == [s.name for s in TABLE]
    file = read_file(write(tmp_path, text))
    assert file.top == {} and len(file.models) == 1
    every = read_file(write(tmp_path, re.sub(r"^#([a-z][a-z-]*:)", r"\1", text, flags=re.M)))
    assert every.top == {s.name: s.default for s in TABLE}
    assert vars(for_models(parse(), [], every)[0]) == vars(for_models(parse(), [], file)[0])


def test_order(tmp_path, monkeypatch):
    file = read_file(write(tmp_path, "max-seq: 300\nport: 1\nmodels:\n  - a\n  - model: b\n    max-seq: 400\n    name: bee\n"))
    monkeypatch.setenv("EMBER_MAX_SEQ", "200")
    monkeypatch.setenv("EMBER_TOP_K", "5")

    def seqs(args, specs=()):
        return [a.max_seq for a in for_models(args, list(specs), file)]
    assert seqs(parse()) == [300, 400]
    assert seqs(parse("--max-seq", "500")) == [500, 500]                    # a flag wins over the file, everywhere in it
    assert seqs(parse("--max-seq", "500"), ["c", "d,max-seq=600"]) == [500, 600]
    a, b = for_models(parse(), [], file)
    assert (a.model, a.name, b.model, b.name) == ("a", None, "b", "bee") and a.top_k == b.top_k == 5
    assert [m.model for m in for_models(parse(), ["c"], file)] == ["c"]      # the command line's models replace the file's


def test_errors_name_the_line(tmp_path):
    assert error(tmp_path, "port: 1\n\nkv-cache-md: 5\n") == ", line 3: there is no setting 'kv-cache-md' at the top; did you mean 'kv-cache-mb'?"
    e = error(tmp_path, "models:\n  - model: a\n    quantt: q4\n")
    assert e.startswith(", line 3:") and "'quant'" in e
    assert "whole server" in error(tmp_path, "models:\n  - model: a\n    port: 5\n")
    assert error(tmp_path, "port: many\n") == ", line 1: port must be a whole number, not 'many'"
    assert "one of auto, none" in error(tmp_path, "quant: q5\n")
    assert "twice" in error(tmp_path, "port: 1\nport: 2\n")
    assert "no `model:`" in error(tmp_path, "models:\n  - name: a\n")
    assert "is a list" in error(tmp_path, "models: a\n")
    assert "not valid YAML" in error(tmp_path, "a: [1\nb: 2\n")
    assert "expected" in error(tmp_path, "- a\n")
    assert "file has both" in error(tmp_path, "model: a\nmodels: [b]\n")
    assert "`models:`" in error(tmp_path, "model: [a, b]\n")
    with pytest.raises(SettingsError, match="cannot read"):
        read_file(tmp_path / "none.yaml")


def test_one_model_needs_no_list(tmp_path):
    f = read_file(write(tmp_path, "model: org/a\nport: 9000\nmax-seq: 300\n"))
    a = for_models(parse(), [], f)
    assert f.top["port"] == 9000 and [(m.model, m.max_seq) for m in a] == [("org/a", 300)]


def test_only_plain_values(tmp_path):
    assert "line 1" in error(tmp_path, "host: !!python/object/apply:os.system ['true']\n")


def test_yaml_words(tmp_path):
    f = read_file(write(tmp_path, "sleep-after: off\nquant: none\ndraft: none\nwarmup: no\nseed:\n"))
    assert f.top == {"sleep-after": float("inf"), "quant": "none", "draft": "none", "warmup": False, "seed": None}


def test_command_line_model(tmp_path):
    with pytest.raises(SettingsError, match="did you mean 'quant'"):
        settings.split_model("m,qant=q4")
    with pytest.raises(SettingsError, match="0.5"):
        settings.split_model("m,max-seq=0.5")
    assert "port" not in PER_MODEL and BY_NAME["port"].env == "EMBER_PORT"


def test_short_file(tmp_path):
    """`ember config`: few lines, valid, also with every # taken away, and with a key made for the user."""
    from ember.server.access import new_key
    key = new_key()
    text = default_file(key=key)
    assert len(text.splitlines()) < 22 and len(key) == 48
    f = read_file(write(tmp_path, text))
    assert f.models == [{"model": "openai/gpt-oss-20b"}] and "api-key" not in f.top
    every = read_file(write(tmp_path, re.sub(r"^#([a-z][a-z-]*:)", r"\1", text, flags=re.M)))
    assert every.top["api-key"] == key and every.top["max-seq"] == 65536
    assert key not in settings.describe(every) and "api-key: (set" in settings.describe(every)


def test_a_key_is_never_shown(tmp_path):
    assert read_file(write(tmp_path, "api-key: 0012345678901234567\n")).top["api-key"] == "0012345678901234567"      # not a number
    assert "s3cr3t" not in error(tmp_path, "api-key: [s3cr3t]\n")
    assert "s3cr3t" not in error(tmp_path, "api-key: s3cr3t-s3cr3t-s3cr3t\nport: x\n")


def test_docs_show_the_default_file(tmp_path):
    from pathlib import Path
    docs = Path(__file__).resolve().parents[2] / "docs"
    page = (docs / "config-file.md").read_text()
    assert default_file().strip() in page, "docs/config-file.md is old: put in what `ember config` prints"
    assert [s.name for s in TABLE if f"`{s.name}`" not in (docs / "configuration.md").read_text()] == []
    files = re.findall(r"^```yaml\n(.*?)^```", page, re.M | re.S)
    assert len(files) > 12
    for text in files:                                      # every example is a file Ember takes
        read_file(write(tmp_path, text))
