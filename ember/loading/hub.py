"""Models by name (BUILD_LOG Step 113): `ORG/NAME` from the Hugging Face Hub, into its usual cache.

    ORG/NAME              a model in safetensors files
    ORG/NAME@REVISION     a branch, tag or commit of it
    ORG/NAME:q4_k_m       one of the GGUF files of a repo that has them (without `:`: Q4_K_M, or the only one)

A path that exists on this machine is never looked up on the Hub.
"""
from __future__ import annotations

import errno
import json
import re
import shutil
import sys
import threading
from contextlib import contextmanager
from pathlib import Path

from .. import places, screen

NAME = re.compile(r"[\w.-]+/[\w.-]+(@[\w./-]+)?(:[\w.-]+)?")
SMALL = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
QUANTIZED = {"awq": "AWQ", "gptq": "GPTQ", "bitsandbytes": "bitsandbytes", "fp8": "FP8", "compressed-tensors": "compressed-tensors"}


class ModelError(Exception):
    """A message for the user: this model cannot be had or cannot be run, and what to do."""


def is_name(model: str) -> bool:
    return not Path(model).exists() and NAME.fullmatch(model) is not None and not model.startswith(".") and not model.endswith(".gguf")


def check_config(config: Path, name: str) -> None:
    """Refuses, before the download, what Ember cannot run."""
    from ..model.config import SUPPORTED_ARCHITECTURES
    raw = json.loads(config.read_text())
    if raw.keys() & {"speculators_model_type", "ptd_token_id"}:       # a drafter's head (eagle.is_head)
        return
    arch = (raw.get("architectures") or ["?"])[0]
    if arch not in SUPPORTED_ARCHITECTURES:
        raise ModelError(f"{name} is a {arch}, which Ember cannot run yet. It runs: {', '.join(sorted(SUPPORTED_ARCHITECTURES))}")
    method = (raw.get("quantization_config") or {}).get("quant_method")
    if method and method != "mxfp4":
        raise ModelError(f"the weights of {name} are already packed as {QUANTIZED.get(method, method)}, which Ember cannot read. "
                         f"Use the original model; Ember makes its own 4-bit weights with --quant q4")


def _missing(e: Exception, name: str) -> ModelError:
    from huggingface_hub import errors as E
    if isinstance(e, E.GatedRepoError):
        repo = name.partition("@")[0]
        return ModelError(f"{name} is gated: its owner wants you to agree to the terms first. Open https://huggingface.co/{repo} , accept them, "
                          "then sign in on this machine with `hf auth login` (or set HF_TOKEN)")
    if isinstance(e, E.RevisionNotFoundError):
        return ModelError(f"{name}: the model exists, but not this revision")
    if isinstance(e, E.RepositoryNotFoundError):
        return ModelError(f"there is no folder {name!r} here and no model of that name on huggingface.co (or it is private: `hf auth login`)")
    if isinstance(e, OSError) and e.errno == errno.ENOSPC:
        return ModelError(f"the disk is full while downloading {name}. What has arrived is kept; free some space and start again "
                          "(--models-dir /other/disk/models: another disk)")
    return ModelError(f"could not download {name}: {type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}")


def _offline(e: BaseException) -> bool:
    """No connection, as opposed to an answer we do not like."""
    from huggingface_hub import errors as E
    if isinstance(e, (E.OfflineModeIsEnabled, E.LocalEntryNotFoundError)):
        return True
    if isinstance(e, E.HfHubHTTPError):
        r = getattr(e, "response", None)
        return r is not None and r.status_code >= 500
    return isinstance(e, (ConnectionError, TimeoutError)) or type(e).__module__.split(".")[0] in ("requests", "urllib3", "httpx", "httpcore")


def _wanted(files: dict[str, int], name: str, pick: str) -> list[str]:
    """Which of a repo's files Ember reads."""
    ggufs = sorted(f for f in files if f.endswith(".gguf") and "mmproj" not in f)
    top = {f for f in files if "/" not in f}
    if pick or (ggufs and "config.json" not in top):
        if not ggufs:
            raise ModelError(f"{name}: this repo has no GGUF files, so nothing to pick with `:{pick}`")
        want = pick.lower() or "q4_k_m"
        # "...-q4_k_m.gguf", or "...-q4_k_m-00001-of-00003.gguf" and its other parts
        found = [f for f in ggufs if re.search(rf"(^|[-_./]){re.escape(want)}(-\d+-of-\d+)?\.gguf$", f.lower())]
        whole = [f for f in found if not re.search(r"-\d+-of-\d+\.gguf$", f)]
        found = whole[:1] or found
        if not found and not pick and len(ggufs) == 1:
            found = ggufs
        if not found:
            raise ModelError(f"{name} has no file for {want!r}. Name one of these after a colon, for example "
                             f"{name.partition(':')[0]}:q8_0 : {', '.join(ggufs)}")
        return found
    weights = sorted(f for f in top if f.endswith(".safetensors"))
    if not weights:
        other = sorted({Path(f).suffix for f in top if f.endswith((".bin", ".pth", ".pt"))})
        raise ModelError(f"{name} has no safetensors files" + (f", only {', '.join(other)}: Ember does not read those" if other else ""))
    if "model.safetensors.index.json" in top:       # the parts it lists: some repos hold a second copy in one file
        parts = [f for f in weights if re.search(r"-\d+-of-\d+\.safetensors$", f)]
        weights = ["model.safetensors.index.json", *(parts or weights)]
    elif "model.safetensors" in top:
        weights = ["model.safetensors"]
    return [f for f in SMALL if f in top] + weights


def _complete(folder: Path) -> bool:
    if not (folder / "config.json").exists():
        return False
    index = folder / "model.safetensors.index.json"
    need = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    return all((folder / f).exists() for f in need)


@contextmanager
def _bar(folder: Path, total: int):
    """One line for all files of a model, from what is on the disk: the Hub's own bars, one per file, write over each other."""
    def there(only_parts: bool = False) -> int:
        n = 0
        for p in (folder / "blobs").glob("*.incomplete" if only_parts else "*"):
            try:
                n += p.stat().st_blocks * 512
            except OSError:                                 # just renamed
                pass
        return n
    before = there() - there(only_parts=True)
    bar, over = screen.Bar(total), threading.Event()

    def run():
        while not over.wait(0.5):
            bar.update(max(0, there() - before))
    t = threading.Thread(target=run, daemon=True, name="download-bar")
    t.start()
    try:
        yield
    finally:
        over.set()
        t.join()
        bar.end()


def _from_cache(repo: str, revision: str | None, pick: str) -> Path | None:
    """What an earlier download left, for a start without network."""
    from huggingface_hub import snapshot_download
    try:
        folder = Path(snapshot_download(repo, revision=revision, local_files_only=True, cache_dir=places.hub_cache()))
    except (OSError, ValueError):
        return None
    try:
        files = {str(f.relative_to(folder)): 0 for f in folder.rglob("*") if f.is_file()}
        got = _wanted(files, repo, pick)
    except ModelError:
        return None
    if got[0].endswith(".gguf"):
        n = re.search(r"-of-(\d+)\.gguf$", got[0])
        return folder / got[0] if not n or len(got) == int(n[1]) else None
    return folder if _complete(folder) else None


def fetch(name: str) -> Path:
    """The model's folder (or .gguf file) in the Hub's cache, downloaded as far as needed."""
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from huggingface_hub.utils import disable_progress_bars, logging
    disable_progress_bars()
    logging.set_verbosity_error()                           # its advice to sign in, at every start
    cache = places.hub_cache()
    rest, _, pick = name.partition(":")
    repo, _, revision = rest.partition("@")
    revision = revision or None
    try:
        info = HfApi().model_info(repo, revision=revision, files_metadata=True, timeout=15)
    except Exception as e:
        if not _offline(e):
            raise _missing(e, name) from e
        folder = _from_cache(repo, revision, pick)
        if folder is None:
            raise ModelError(f"no connection to huggingface.co, and there is no complete copy of {name} in {cache}") from e
        print(f"{name}: no connection to huggingface.co, using the copy in the cache", file=sys.stderr)
        return folder
    files = {s.rfilename: s.size or 0 for s in info.siblings}
    branch = revision or "main"        # not the commit: the cache then knows what "main" is, for a start without network
    try:
        if "config.json" in files and not pick:
            check_config(Path(hf_hub_download(repo, "config.json", revision=branch, cache_dir=cache)), name)
        want = _wanted(files, name, pick)
        if not want[0].endswith(".gguf") and "tokenizer.json" not in want and "config.json" in files:
            raw = json.loads(Path(hf_hub_download(repo, "config.json", revision=branch, cache_dir=cache)).read_text())
            if not raw.keys() & {"speculators_model_type", "ptd_token_id"}:
                raise ModelError(f"{name} has no tokenizer.json (perhaps an older format): Ember needs that file")
        place = cache / f"models--{repo.replace('/', '--')}"
        have = place / "snapshots" / info.sha
        todo = sum(files[f] for f in want if not (have / f).exists())
        patterns = [re.sub(r"([\[*?])", r"[\1]", f) for f in want]
        if todo:
            disk = next(p for p in (cache, *cache.parents) if p.exists())
            parts = sum(p.stat().st_blocks * 512 for p in (place / "blobs").glob("*.incomplete"))       # of a download that broke off
            if todo - min(parts, todo) + 2**29 > shutil.disk_usage(disk).free:
                raise ModelError(places.no_room(name, todo, disk))
            screen.step("Download", f"{name}, {screen.size(todo)}, into {cache}")
            with _bar(place, todo):
                folder = Path(snapshot_download(repo, revision=branch, allow_patterns=patterns, cache_dir=cache))
        else:
            folder = Path(snapshot_download(repo, revision=branch, allow_patterns=patterns, cache_dir=cache))
    except ModelError:
        raise
    except Exception as e:
        if _offline(e):
            raise ModelError(f"the connection broke while downloading {name}. What has arrived is kept; start again to go on") from e
        raise _missing(e, name) from e
    return folder / want[0] if want[0].endswith(".gguf") else folder


def resolve(model: str) -> tuple[str, str | None]:
    """(path on this machine, the name to serve it under or None for the folder's own)."""
    p = Path(model).expanduser()
    if p.exists():
        if p.is_dir() and not (p / "config.json").exists():
            ggufs = sorted(p.glob("*.gguf"))
            raise ModelError(f"{model} is a folder without a config.json" + (f"; for a GGUF file name the file: {ggufs[0]}" if ggufs else ""))
        if p.is_dir():
            check_config(p / "config.json", model)
        return str(p), None
    if is_name(model):
        path = fetch(model)
        return str(path), None if path.suffix == ".gguf" else model.partition("@")[0]
    raise ModelError(f"there is no {model!r} here. Give a folder, a .gguf file or a name from huggingface.co such as Qwen/Qwen2.5-1.5B-Instruct")
