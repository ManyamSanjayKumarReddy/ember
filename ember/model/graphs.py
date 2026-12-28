"""Steps recorded as CUDA graphs: the inputs lie in fixed buffers, and a whole step is replayed with one call."""

from __future__ import annotations

import os
import time
import sys
import warnings
import weakref
from dataclasses import dataclass

import numpy as np
import torch

from ..kv.blocks import BLOCK_SIZE, BlockPool, KVCache


@dataclass
class DecodeMeta:
    """Per step, on the device (Step 56; rows since Step 67): see Transformer._decode_meta. One row per new token:
    a decode step has one row per user, a prompt chunk of T tokens T rows of one sequence."""
    tables: torch.Tensor        # int32 [rows, max blocks]: the row's sequence's block table, padded with 0
    lens: torch.Tensor          # int32 [rows]: positions the row sees, incl. its own (= position + 1)
    write_block: torch.Tensor   # int64 [rows]: block of the row's new key/value
    write_slot: torch.Tensor    # int64 [rows]: its slot in that block
    slots: torch.Tensor | None = None   # int64 [rows]: a hybrid model's running state in the pool (Step 124), one row per sequence
    tiles: torch.Tensor | None = None   # int32 [tiles, 2]: (first row, rows) for the tiled prompt kernel (Step 68)


# Row counts recorded as CUDA graphs: decode batches (Step 57) and, since Step 67, prompt chunks and mixed batches.
GRAPH_SIZES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
MAX_LOGIT_ROWS = 128  # sequences per graph: lm_head runs on one row per sequence, never on a whole chunk
                      # (64 until Step 73: 65-128 users then ran without graphs)
PREFILL_FROM = 128    # steps of this many rows or more use the tiled prompt-attention kernel (Step 68)


_graph_memory: tuple | None = None      # (pool handle, the empty graph that keeps the pool alive)
_live_graphs: weakref.WeakSet = weakref.WeakSet()


def _graph_pool(graph):
    """Work memory for the graphs of every model (Step 94). Only one graph runs at a time, on one stream, and nothing but
    its output (which stays allocated, so no other graph gets that memory) is read after it: so they can all share.
    PyTorch retires a pool when its last graph dies (recording a new one may collect the old ones first), and using it
    again is an error: an empty graph of our own prevents that."""
    global _graph_memory
    if _graph_memory is None:
        keeper, handle = torch.cuda.CUDAGraph(), torch.cuda.graph_pool_handle()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "The CUDA Graph is empty")        # it is meant to be
            with torch.cuda.graph(keeper, pool=handle):
                pass
        _graph_memory = handle, keeper
    _live_graphs.add(graph)
    return _graph_memory[0]


def release_graph_memory() -> None:
    """After a model was unloaded: if no graph is left, their shared memory can go too."""
    global _graph_memory
    if not len(_live_graphs):
        _graph_memory = None


class DecodeGraphs:
    """Steps on static buffers, replayed as CUDA graphs (BUILD_LOG Step 57; any rows since Step 67).

    A graph replays the exact kernels it recorded, on the exact memory it recorded, so every input
    lives in one fixed int32 device buffer per row count n, laid out as
        tokens[n] | positions[n] | write block[n] | write slot[n] | lengths[n] | block tables[n, W] | logit rows[L]
        | prompt tiles[n, 2] (Step 68: (first row, rows), unused below PREFILL_FROM rows; empty tiles have 0 rows)
    and is refreshed with one copy before each replay. A row is one new token: a decode step has one
    per user, a prompt chunk of T tokens T rows of one sequence (lengths start+1..start+T: the causal
    mask). A step of R rows runs the smallest recorded size n >= R; rows R..n-1 are padding that writes
    and reads only `spare`, one KV block reserved from the pool for good. W covers the model's longest
    context; the kernel reads only as many blocks as each length needs. L = min(n, MAX_LOGIT_ROWS) slots
    say which row's logits each sequence returns (its last). On a CPU (tests) the same buffers run
    eagerly, without recording.
    """

    def __init__(self, model: "Transformer"):
        self.model = model
        self.pool = model.kv_pool()
        self.spare = self.pool.alloc()                       # never released
        self.W = BlockPool.blocks_for(model.max_seq)
        self.record = model.device.type == "cuda"
        self.G = model.cfg.n_heads // model.cfg.n_kv_heads    # query heads per KV head: the prompt tiles' rows (Step 87)
        self.copied = None                                   # Step 71: event after the last on-device step's input copy
        # Step 86c: EMBER_GPU_TRACE=1 records two timing events per replayed step (before its input copy, after its
        # replay); the engine adds one after sampling and reads all three once the step's tokens are on the host.
        self.timing = self.record and os.environ.get("EMBER_GPU_TRACE") == "1"
        self.last_events: tuple | None = None
        self._variants: dict[tuple, dict[int, tuple]] = {}

    @property
    def runs(self) -> dict[int, tuple]:
        """n -> (host buf, device buf, logits, graph), for the step as the model is set now: a graph replays
        what it recorded, so each variant of the step (fused or not, Step 59; own matrix-vector kernel or not, Step 60)
        is recorded separately."""
        return self._variants.setdefault(self.model._step_variant(), {})

    @staticmethod
    def logit_rows(n: int) -> int:
        return min(n, MAX_LOGIT_ROWS)

    @staticmethod
    def size_for(rows: int, seqs: int | None = None) -> int | None:
        """The recorded row count for `rows` rows of `seqs` sequences (default: one row each), or None."""
        n = next((n for n in GRAPH_SIZES if n >= rows), None)
        return n if n is not None and (seqs or rows) <= DecodeGraphs.logit_rows(n) else None

    def _fill(self, host: np.ndarray, n: int, seqs: list) -> None:
        W = self.W
        L = self.logit_rows(n)
        host[:] = 0
        host[2 * n:3 * n] = self.spare                       # padding rows: the spare block, slot 0,
        host[4 * n:5 * n] = 1                                # length 1
        tables = host[5 * n:5 * n + n * W].reshape(n, W)
        tables[:] = self.spare
        out = host[5 * n + n * W:5 * n + n * W + L]
        tiles = host[5 * n + n * W + L:7 * n + n * W + L].reshape(n, 2)
        if self.pool.states is not None:                     # after everything else: each row's running state (Step 124)
            slots = host[7 * n + n * W + L:]
            slots[:] = self.pool.states.spare
            slots[:len(seqs)] = [c.state.slot for _, c, _ in seqs]
        from ..gpu.attention import prefill_tiles
        for t, tile in enumerate(prefill_tiles([len(tok) for tok, _, _ in seqs], G=self.G, D=self.model.cfg.head_dim)):
            tiles[t] = tile
        if seqs and n_rows_all_one(seqs):
            return self._fill_decode(host, n, seqs, tables, out)
        r = 0
        for i, (tok, cache, start) in enumerate(seqs):
            T = len(tok)
            _rows_into(host[:n], host[n:2 * n], host[2 * n:3 * n], host[3 * n:4 * n], host[4 * n:5 * n],
                       tables, r, tok, cache, start)
            out[i] = r + T - 1                               # the sequence's last row gives its logits
            r += T

    @staticmethod
    def _fill_decode(host: np.ndarray, n: int, seqs: list, tables: np.ndarray, out: np.ndarray) -> None:
        """_fill when every sequence brings one token (a decode step, Step 73): the per-row arrays in a few numpy
        operations, not six per sequence. Only the block tables are still copied sequence by sequence."""
        B = len(seqs)
        pos = np.fromiter((s for _, _, s in seqs), dtype=np.int64, count=B)
        host[:B] = [int(t[0]) for t, _, _ in seqs]
        host[n:n + B] = pos
        bidx = pos // BLOCK_SIZE
        for i, (_, cache, start) in enumerate(seqs):
            k = int(bidx[i]) + 1
            tables[i, :k] = cache.blocks[:k]
        host[2 * n:2 * n + B] = tables[np.arange(B), bidx]
        host[3 * n:3 * n + B] = pos % BLOCK_SIZE
        host[4 * n:4 * n + B] = pos + 1
        out[:B] = np.arange(B)

    def _setup(self, n: int) -> tuple:
        m = self.model
        host_t = torch.zeros(n * (7 + self.W + (self.pool.states is not None)) + self.logit_rows(n), dtype=torch.int32, pin_memory=self.record)
        host = host_t.numpy()
        self._fill(host, n, [])                              # all padding: warm-up writes only the spare block
        buf = host_t.to(m.device)
        graph = None
        if self.record:
            from ..gpu.memory import recording, side_stream
            side = side_stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):                    # compile Triton, create cuBLAS handles first
                for _ in range(2):
                    m._decode_step(buf, n, self.W)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with recording(graph, pool=_graph_pool(graph)):
                logits = m._decode_step(buf, n, self.W)
        else:
            logits = None
        return host_t, buf, logits, graph

    def run(self, seqs: list, on_device: bool = False, tokens_dev: torch.Tensor | None = None,
            raw: bool = False, out_rows: list[int] | None = None) -> torch.Tensor:
        """One step for seqs (any new tokens each, caches prepared); float32 logits of each sequence's last token
        [len(seqs), V] on the host, or on the device (a copy: the graph's output buffer is reused next step).
        out_rows (Step 107): the logits of these rows instead."""
        rows = sum(len(t) for t, _, _ in seqs)
        B = len(seqs) if out_rows is None else len(out_rows)     # rows of logits
        n = self.size_for(rows, B)
        if n not in self.runs:
            t0 = time.perf_counter()
            self.runs[n] = self._setup(n)
            if os.environ.get("EMBER_STEP_LOG"):        # Step 75: a recording while serving is a slow step
                print(f"[ember graph] recorded {n} rows, variant {self.model._step_variant()}, "
                      f"{(time.perf_counter() - t0) * 1e3:.0f} ms", file=sys.stderr, flush=True)
        host_t, buf, logits, graph = self.runs[n]
        if self.copied is not None:
            self.copied.synchronize()    # the last step's input copy has left the host buffer (on_device steps)
            self.copied = None
        self._fill(host_t.numpy(), n, seqs)
        if out_rows is not None:
            at = 5 * n + n * self.W
            host_t.numpy()[at:at + B] = out_rows
        ev0 = None
        if self.timing:
            ev0 = torch.cuda.Event(enable_timing=True)
            ev0.record()
        buf.copy_(host_t, non_blocking=self.record)
        if tokens_dev is not None:      # Step 80b: the tokens come from the last step's samples, on the device
            buf[:rows].copy_(tokens_dev)
        if on_device and self.record:
            # The next step may refill the host buffer once this copy has left it. Step 80b: recorded here, right after
            # the copy, not after the replay: the next step's inputs can then be prepared and queued while this step
            # still runs (its own copy into `buf` waits behind this replay on the same stream).
            self.copied = torch.cuda.Event()
            self.copied.record()
        if graph is not None:
            graph.replay()
        else:
            logits = self.model._decode_step(buf, n, self.W)
        if ev0 is not None:
            ev1 = torch.cuda.Event(enable_timing=True)
            ev1.record()
            self.last_events = (ev0, ev1)
        if on_device and raw and graph is not None:
            # Step 88: the graph's own output rows, no copy. Safe only for work queued on this stream before the next
            # replay (the engine's greedy sampling, queued right after this call), which then overwrites the buffer.
            return logits[:B]
        if on_device:                # no wait here: the caller samples on the device; the next step waits for the copy
            return logits[:B].to(torch.float32, copy=True)   # a copy even in float32: the buffer is the graph's
        return logits[:B].float().cpu()                      # waits for the GPU; the host buffer is free again


def n_rows_all_one(seqs: list) -> bool:
    return all(len(t) == 1 for t, _, _ in seqs)


def _rows_into(tokens, positions, wblock, wslot, lens, tables, r: int, tok, cache: "KVCache", start: int) -> None:
    """Write sequence rows r..r+T-1 (its T new tokens at positions start..start+T-1) into the step's arrays."""
    T = len(tok)
    pos = np.arange(start, start + T)
    blocks = np.asarray(cache.blocks[:BlockPool.blocks_for(start + T)], dtype=np.int32)
    tokens[r:r + T] = tok.numpy() if isinstance(tok, torch.Tensor) else tok
    positions[r:r + T] = pos
    wblock[r:r + T] = blocks[pos // BLOCK_SIZE]
    wslot[r:r + T] = pos % BLOCK_SIZE
    lens[r:r + T] = pos + 1
    tables[r:r + T, :len(blocks)] = blocks
