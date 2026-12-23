"""Step 112: environment variables under their old names still work, with a warning."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def default_model(**env) -> tuple[str, str]:
    base = {k: v for k, v in os.environ.items() if k not in ("ENGINE_MODEL", "EMBER_MODEL")}
    p = subprocess.run([sys.executable, "-c", "from ember.__main__ import DEFAULT_MODEL as m; print(m)"], cwd=ROOT, env=base | env,
                       capture_output=True, text=True, check=True)
    return p.stdout.strip(), p.stderr


def test_old_names():
    assert default_model(EMBER_MODEL="/new") == ("/new", "")
    out, err = default_model(ENGINE_MODEL="/old")
    assert out == "/old" and "ENGINE_MODEL is now called EMBER_MODEL" in err
    assert default_model(ENGINE_MODEL="/old", EMBER_MODEL="/new") == ("/new", "")
