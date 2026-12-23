"""Writes rust/THIRD_PARTY_LICENSES.txt: the licenses of the Rust crates that are compiled into the wheel. Run after a change of Cargo.lock.
    python rust/licenses.py"""
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
meta = json.loads(subprocess.run(["cargo", "metadata", "--format-version", "1", "--locked", "--features", "python", "--filter-platform", "x86_64-unknown-linux-gnu"],
                                 cwd=HERE, check=True, capture_output=True, text=True).stdout)
nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
linked, todo = set(), [meta["resolve"]["root"]]
while todo:                                     # normal dependencies only: build tools and macros are not in the file
    at = todo.pop()
    if at not in linked:
        linked.add(at)
        todo += [d["pkg"] for d in nodes[at]["deps"] if any(k["kind"] is None for k in d["dep_kinds"])]
linked.discard(meta["resolve"]["root"])
packages = sorted((p for p in meta["packages"] if p["id"] in linked and not any("proc-macro" in t["kind"] for t in p["targets"])), key=lambda p: p["name"])
texts: dict[str, list[str]] = {}
print(len(packages), "crates")
for p in packages:
    files = sorted(f for f in Path(p["manifest_path"]).parent.iterdir() if f.name.upper().startswith(("LICENSE", "COPYING", "NOTICE", "UNLICENSE")))
    mit = [f for f in files if "MIT" in f.name.upper()] or files          # where there is a choice: MIT
    name = f"{p['name']} {p['version']} ({p['license']})"
    if not mit:
        texts.setdefault("(no license file in the package; see its repository: " + str(p.get("repository")) + ")", []).append(name)
    for f in mit:
        texts.setdefault(f.read_text(errors="replace").strip(), []).append(name)
out = ["The Rust crates compiled into ember_rs, and Rust's standard library (MIT or Apache-2.0, The Rust Project Contributors).\n"]
for text, names in sorted(texts.items(), key=lambda x: x[1]):
    out.append("=" * 100 + "\n" + "\n".join(names) + "\n" + "-" * 100 + "\n" + text + "\n")
(HERE / "THIRD_PARTY_LICENSES.txt").write_text("\n".join(out))
