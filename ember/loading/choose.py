"""Which device and number format, when the user leaves it open (BUILD_LOG Step 113).

A GPU if there is one Ember's kernels run on and the model fits; there 16 bits (bf16), or 4 bits if asked for or if 16
bits do not fit. On a CPU 8 bits. Whatever is chosen is said in one line, with the reason and the flag that changes it.
"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

BYTES_4BIT = 0.5 + 4 / 32       # per weight: 4 bits, and an fp16 scale and minimum for every 32
OVERHEAD = 2**30                # on the GPU besides weights and KV cache, at least: a step's working memory, CUDA graphs (see `work`)
BIG_TABLE = 2**30               # numbers in an embedding table from which a 4-bit model keeps it in 8 bits: only a step's rows are read


@dataclass
class Choice:
    device: str
    dtype: str
    quant: str
    why: str                    # the line for the user
    make_q4: bool = False       # the 4-bit file is not there yet
    by_layer: bool = False      # and the whole model does not fit while it is made, so that goes layer by layer


@dataclass
class Gpu:
    name: str
    free: int
    capability: tuple[int, int] = (8, 0)


def find_gpu() -> Gpu | str:
    """The GPU, or why there is none to use."""
    import torch
    if not torch.cuda.is_available():
        if torch.version.cuda is None:
            return "PyTorch was installed without CUDA" if Path("/proc/driver/nvidia/version").exists() else "no NVIDIA GPU"
        return "no usable NVIDIA GPU"
    return Gpu(torch.cuda.get_device_name(), torch.cuda.mem_get_info()[0], torch.cuda.get_device_capability())


def sizes(folder: str | Path) -> tuple[int, int, bool]:
    """(bytes with 16-bit floats, bytes with Ember's 4-bit weights, packed: the model comes in 4 bits itself), from the
    headers of its safetensors files."""
    folder = Path(folder)
    index = folder / "model.safetensors.index.json"
    names = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else ["model.safetensors"]
    gone = [n for n in names if not (folder / n).exists()]
    if gone:
        from .hub import ModelError
        raise ModelError(f"{folder} has a config.json, but not the weights: {gone[0]} is missing" + (f", and {len(gone) - 1} more" if gone[1:] else ""))
    full = small = 0
    head = embed = 0
    packed = False
    for name in names:
        with open(folder / name, "rb") as f:
            header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        for key, t in header.items():
            if key == "__metadata__" or key.startswith(("model.visual.", "mtp.")):       # parts that Ember does not load
                continue
            n = 1
            for d in t["shape"]:
                n *= d
            if t["dtype"][0] not in "FB" or t["dtype"] == "BOOL":            # packed: stays as it is
                packed = True
                full += t["data_offsets"][1] - t["data_offsets"][0]
                small += t["data_offsets"][1] - t["data_offsets"][0]
                continue
            full += 2 * n
            if key in ("model.embed_tokens.weight", "model.language_model.embed_tokens.weight"):
                embed = n
            head += key == "lm_head.weight"
            small += round(n * BYTES_4BIT) if key.endswith(("proj.weight", "lm_head.weight", "in_proj_qkv.weight", "in_proj_z.weight")) else 2 * n
    if not head:
        small += round(embed * BYTES_4BIT)              # the output layer gets a 4-bit copy of its own
    elif embed >= BIG_TABLE:
        small -= embed                                  # kept in 8 bits (Step 124)
    return full, small, packed


def choose(model: str | Path, device: str = "auto", dtype: str = "auto", quant: str = "auto", kv_cache_mb: int = 2048,
           gpu: Gpu | str | None = None, reserve: int = 0, agents: bool = False) -> Choice:
    """Values that are not "auto" are kept as they are. reserve: bytes on the GPU for something else (a draft model).
    agents: the memory is ours to share out, so 16 bits must leave room for two long conversations, not only for kv_cache_mb."""
    c = _choose(model, device, dtype, quant, kv_cache_mb, gpu, reserve, agents)
    from .hub import ModelError
    if c.device == "cuda":                              # Step 116: say it before gigabytes are loaded
        from ..kernels.compiler import missing
        if isinstance(gpu or find_gpu(), Gpu) and missing():
            raise ModelError(missing())
    elif c.device == "cpu":
        from ..kernels import cpu_too_old
        if cpu_too_old() and quant == "auto" and c.quant == "int8":
            return Choice(c.device, c.dtype, "none", f"on the CPU, {c.dtype}: {cpu_too_old()}")
        if cpu_too_old() and (c.quant == "int8" or Path(model).suffix == ".gguf"):
            raise ModelError(cpu_too_old())
    return c


def work(cfg) -> int:
    """Bytes on the GPU besides weights and conversations: a full prompt chunk's numbers in the widest layer, CUDA graphs, and memory that
    is mapped in pieces of 256 MB. Measured on an L4 (Step 129): 0.8 GB for a 27B with short chunks, 1.2 for a 9B, 1.6 for a 7B, 1.8 for
    an 8B in 4 bits."""
    rows = 8192 if not cfg.hybrid else 1024 if cfg.hidden_size > 4096 else 2048      # as Engine.prefill_chunk
    need = 832 * 2**20 + rows * 16 * cfg.intermediate_size
    return min(2 * OVERHEAD, max(need, 3 * OVERHEAD // 2 if cfg.n_experts else OVERHEAD))


def too_large_to_pack(full: int, free: int, dtype: str = "float32") -> bool:
    """Making 4-bit weights with the whole model on the GPU: `full` bytes in 16 bits, twice that in float32."""
    return full * (2 if dtype == "float32" else 1) + 2 * OVERHEAD > free


def _choose(model, device, dtype, quant, kv_cache_mb, gpu, reserve, agents=False) -> Choice:
    from ..quant import q4file
    model = Path(model)
    gb = lambda n: f"{n / 1e9:.1f} GB"  # noqa: E731
    if model.suffix == ".gguf":
        if device == "auto":
            device = "cpu"
        where = f"on the CPU, in the file's own formats ({gb(model.stat().st_size)})" if quant in ("auto", "gguf") else f"on {device}, {quant}"
        if device == "cpu":
            return Choice(device, "float32" if dtype == "auto" else dtype, quant, f"{where}: GGUF files run on the CPU")
        return Choice(device, "bfloat16" if dtype == "auto" else dtype, "none" if quant == "auto" else quant,
                      f"on {device}, unpacked to 16 bits")
    full, small, packed = sizes(model)
    if packed and quant == "q4":
        quant = "auto"                  # it is in 4 bits already (Step 133)
    asked = device
    if gpu is None and device != "cpu":
        gpu = find_gpu()
    from ..model.config import ModelConfig
    cfg = ModelConfig.from_dir(model)
    needs = lambda n: n + kv_cache_mb * 2**20 + work(cfg) + reserve  # noqa: E731
    can_4bit = cfg.n_experts == 0
    why_cpu = ""
    if device == "auto":
        if quant in ("int8", "gguf"):
            device, why_cpu = "cpu", f"--quant {quant} runs on the CPU"
        elif isinstance(gpu, str):
            device, why_cpu = "cpu", gpu
        elif gpu.capability < (8, 0):
            device, why_cpu = "cpu", f"Ember's GPU kernels need an NVIDIA GPU of 2020 or later, this is a {gpu.name}; --device cuda tries it"
        elif needs(small if quant == "q4" or (quant == "auto" and dtype == "auto" and can_4bit) else full) > gpu.free:
            device = "cpu"
            why_cpu = (f"it does not fit on the {gpu.name}: {gb(gpu.free)} free, needed {gb(needs(small if can_4bit else full))} with "
                       f"{kv_cache_mb} MB of KV cache; a smaller --kv-cache-mb may help")
        else:
            device = "cuda"
    if device == "cpu":
        if quant == "q4" and asked == "auto":
            from .hub import ModelError
            raise ModelError(f"--quant q4 is for GPUs, and {why_cpu}. On a CPU use 8 bits (--quant int8) or a GGUF file in 4 bits")
        because = f": {why_cpu}" if why_cpu else ""
        if packed and quant == "auto":
            return Choice(device, "float32" if dtype == "auto" else dtype, "none", f"on the CPU, in the model's own 4-bit format{because}")
        if quant == "auto" and dtype == "auto":
            return Choice(device, "float32", "int8", f"on the CPU, 8-bit weights{because} (--quant none: 32 bits, exact, 4 times the memory)")
        quant = "none" if quant == "auto" else quant
        return Choice(device, "float32" if dtype == "auto" else dtype, quant,
                      f"on the CPU, {quant if quant != 'none' else 'float32' if dtype == 'auto' else dtype}{because}")
    # a GPU
    name = gpu.name if isinstance(gpu, Gpu) else device
    dtype16 = "bfloat16" if dtype == "auto" else dtype
    fits = not isinstance(gpu, Gpu) or needs(full) <= gpu.free
    if packed and quant == "auto":
        return Choice(device, dtype16, "none", f"on the {name}, in the model's own 4-bit format ({gb(full)})")
    # Step 128: 16 bits that only just fit are slow and leave an agent little room; 4 bits cost a 9B 1% (Step 126)
    tight = agents and fits and isinstance(gpu, Gpu) and memory_left(cfg, full, gpu, reserve) < 2 * conversation_mb(cfg, dtype16, min(LONG, cfg.max_position_embeddings))
    if quant == "q4" or (quant == "auto" and dtype == "auto" and (tight or not fits) and can_4bit):
        made = q4file.default_path(model, reading=True).exists()
        how = "as asked" if quant == "q4" else f"16 bits ({gb(full)}) leave too little room for long conversations; --quant none: exact, but slower" if tight else f"16 bits ({gb(full)} and {kv_cache_mb} MB of KV cache) do not fit in the {gb(gpu.free)} free there"
        return Choice(device, dtype16, "q4", f"on the {name}, 4-bit weights ({gb(small)}): {how}", make_q4=not made,
                      by_layer=not fits or (isinstance(gpu, Gpu) and too_large_to_pack(full, gpu.free)))
    if quant == "auto":
        quant = "none"
    tail = "" if not can_4bit or quant != "none" else " (--quant q4: 4 bits, less memory and faster, a little less exact)"
    return Choice(device, dtype16, quant, f"on the {name}, {dtype16 if quant == 'none' else quant} ({gb(full)}){tail}")


# ------------------------------------------------------------------------------------------------ Step 120c: the memory plan
LONG = 65536                    # and what a long one may need
AGENT = 32768                   # tokens a coding agent's conversation easily needs


def state_slots(cfg, kv_cache_mb: float, max_batch: int) -> tuple[int, float]:
    """A model with running states on a GPU (Step 124): (requests at once, MB for their states and a spare one). The states, 150 MB each
    for a 27B model, are taken out of kv_cache_mb, a quarter of it at most; more requests wait."""
    per = cfg.state_bytes() / 2**20
    slots = max(1, min(max_batch, int(kv_cache_mb / 4 / per) - 1))
    return slots, (slots + 1) * per


MAX_SEQ, KV_MB, PREFIX_MB = 4096, 2048, 512         # where nothing better is known: on a CPU, with several models


def room(model: str | Path, c: Choice, max_seq: int | None, kv_cache_mb: int | None, prefix_cache_mb: int | None, reserve: int = 0,
         gpu: Gpu | str | None = None, alone: bool = True) -> tuple[int, int, int]:
    """max-seq, kv-cache-mb and prefix-cache-mb, those that the user left open filled in (Step 127). One model on a GPU gets room for agents:
    their first message alone has 6,000 tokens. 65,536 tokens if two such conversations fit, else less, and up to three of them."""
    from ..model.config import ModelConfig
    left = 0
    if c.device == "cuda" and alone and Path(model).suffix != ".gguf" and not isinstance(gpu := gpu or find_gpu(), str):
        full, small, _ = sizes(model)
        cfg = ModelConfig.from_dir(model)
        left = memory_left(cfg, small if c.quant == "q4" else 2 * full if c.dtype == "float32" else full, gpu, reserve)
    if left > 0:
        need = lambda tokens: conversation_mb(cfg, c.dtype, tokens)  # noqa: E731
        for tokens, at_least in [(max_seq, 1)] if max_seq else [(LONG, 2), (AGENT, 1), (16384, 1), (8192, 1)]:
            tokens = min(tokens, cfg.max_position_embeddings)
            fit = int((kv_cache_mb or left) // need(tokens))
            if fit >= at_least:
                kv = kv_cache_mb or max(min(KV_MB, int(left)), need(tokens) * min(3, fit))
                return max_seq or tokens, kv, kv if prefix_cache_mb is None else prefix_cache_mb
    return max_seq or MAX_SEQ, kv_cache_mb or KV_MB, PREFIX_MB if prefix_cache_mb is None else prefix_cache_mb


def memory_left(cfg, weights: int, gpu: Gpu, reserve: int = 0) -> float:
    """MB for conversations beside the weights, with a tenth kept free."""
    return 0.9 * (gpu.free - weights - reserve - work(cfg)) / 2**20


def conversation_mb(cfg, dtype: str, tokens: int) -> int:
    """What --kv-cache-mb must be for one conversation of so many tokens; a model with running states uses a quarter of it for them."""
    per_token = 2 * cfg.n_kv_layers * cfg.n_kv_heads * cfg.head_dim * (4 if dtype == "float32" else 2)
    return int(-(-tokens * per_token // 2**20) / (3 / 4 if cfg.hybrid else 1)) + 64


def memory_plan(model: str | Path, c: Choice, max_seq: int, kv_cache_mb: int, reserve: int = 0, gpu: Gpu | str | None = None,
                advise: bool = True, max_batch: int = 128) -> list[str]:
    """What will be on the GPU, how many conversations that makes, and what to change: lines for the user, before anything is loaded.
    advise: a longer context may be suggested (the user did not choose one, and this is the only model)."""
    if c.device != "cuda" or Path(model).suffix == ".gguf":
        return []
    gpu = gpu or find_gpu()
    if isinstance(gpu, str):
        return []
    from ..model.config import ModelConfig
    cfg = ModelConfig.from_dir(model)
    full, small, _ = sizes(model)
    weights = small if c.quant == "q4" else 2 * full if c.dtype == "float32" else full
    per_token = 2 * cfg.n_kv_layers * cfg.n_kv_heads * cfg.head_dim * (4 if c.dtype == "float32" else 2)
    max_seq = min(max_seq, cfg.max_position_embeddings)
    pool = kv_cache_mb * 2**20
    gb = lambda n: f"{n / 1e9:.1f} GB"  # noqa: E731
    total = weights + reserve + pool + work(cfg)
    # a model with running states: they take their part of the pool, a quarter at most (Step 124)
    running = lambda room: 0 if not cfg.hybrid else state_slots(cfg, room / 2**20, max_batch)[1] * 2**20  # noqa: E731
    n = int(pool - running(pool)) // (per_token * max_seq)
    lines = [f"Memory: {gb(weights)} weights{f' + {gb(reserve)} draft model' if reserve else ''} + {gb(pool)} conversations + {gb(work(cfg))} for work = "
             f"{gb(total)} of {gb(gpu.free)} free. " + (f"{gb(running(pool))} of the conversations' part is for running states. " if running(pool) else "") + (f"Room for {n} full conversation{'s' * (n != 1)} of {max_seq:,} tokens, or more short ones" if n else
                                                       f"One conversation of {max_seq:,} tokens does not fit into it")]
    left = memory_left(cfg, weights, gpu, reserve) * 2**20          # what conversations could have at most, as in `room`: a suggestion must work
    kv_share = 3 / 4 if cfg.hybrid else 1
    mb = lambda tokens: conversation_mb(cfg, c.dtype, tokens)  # noqa: E731
    if total > gpu.free:
        lines.append(f"  That is more than there is: loading may fail. --kv-cache-mb {max(256, int(left / 2**20))} would fit" if left > 2**28 else
                     "  That is more than there is: loading may fail")
    elif not n:
        lines.append(f"  --kv-cache-mb {mb(max_seq)} gives it room" if mb(max_seq) * 2**20 <= left else
                     f"  Not even with all the memory: the longest that fits is about --max-seq {(fits := int((left - 2**26) * kv_share) // per_token // 1024 * 1024)} "
                     f"--kv-cache-mb {mb(fits)}")
    elif advise and max_seq < min(AGENT, cfg.max_position_embeddings):
        long = min(AGENT, cfg.max_position_embeddings)
        k = min(3, int(left // (mb(long) * 2**20)))
        if k:
            lines.append(f"  For agents and long texts: --max-seq {long} --kv-cache-mb {mb(long * k)} --prefix-cache-mb {mb(long * k)} "
                         f"({k} conversation{'s' * (k != 1)} of {long:,} tokens at once)")
    return lines
