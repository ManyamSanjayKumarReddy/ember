"""Decode attention for all users in one GPU kernel, reading the paged KV pool (BUILD_LOG Step 56, F7).

A decode step has one new query per user. For each (user, KV head) one Triton *program* walks the
user's block table, 16 positions at a time, with an online softmax (running max m, running sum l,
running output acc), all in float32, and writes the G query heads that share this KV head.

The KV pool is [blocks, layers, 16, kv_heads, head_dim] (ember/model/transformer.py BlockPool). Position p of
user b is in block tables[b, p // 16], slot p % 16.

Step 68: with few rows the positions are also split over S programs per (row, KV head) (FlashDecoding): each
writes a partial (m, l, acc) and `_combine` merges them. Steps of many rows (prompts) use `_paged_prefill`, where
a program takes a tile of up to TM rows of one sequence and all their query heads, so they share every key/value
tile it loads.

Step 104 (gpt-oss): `sinks`, one more score per head that belongs to no token (the running softmax starts with it, its
value is 0), and `window`, how many positions a row sees, itself included (0: all; the loop starts at the first of them).

Debug without a GPU: TRITON_INTERPRET=1 (set before importing this module) runs the kernel on the
CPU with numpy, exactly but slowly; tests/gpu/test_gpu_attention.py does that.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _paged_decode(q_ptr, k_ptr, v_ptr, tables_ptr, lens_ptr, out_ptr, pm_ptr, pl_ptr, pacc_ptr, sink_ptr,
                  layer, scale, table_stride,
                  s_blk, s_layer, s_slot, s_kvh,
                  G: tl.constexpr, G_PAD: tl.constexpr, KVH: tl.constexpr, D: tl.constexpr,
                  BS: tl.constexpr, IEEE: tl.constexpr, S: tl.constexpr, NB: tl.constexpr,
                  SINK: tl.constexpr, WINDOW: tl.constexpr):
    b = tl.program_id(0)                       # user (row)
    h = tl.program_id(1)                       # KV head
    sp = tl.program_id(2)                      # which share of the positions (Step 68; S = 1: all of them)
    g = tl.arange(0, G_PAD)                    # query heads sharing this KV head (padded)
    d = tl.arange(0, D)
    r = tl.arange(0, NB * BS)                  # Step 83: NB pool blocks per loop step
    rj = r // BS                               # which of the NB blocks
    rs = r % BS                                # slot in that block
    g_ok = g < G

    # q: [B, H, D]; query head h*G + g uses KV head h.
    q_rows = (b * KVH * G + h * G + g).to(tl.int64)
    q = tl.load(q_ptr + q_rows[:, None] * D + d[None, :], mask=g_ok[:, None], other=0.0)

    n = tl.load(lens_ptr + b)                  # positions this user can see (incl. the new one)
    m = tl.full([G_PAD], float("-inf"), tl.float32)
    l = tl.zeros([G_PAD], tl.float32)
    acc = tl.zeros([G_PAD, D], tl.float32)
    if SINK:                                   # counted once: by the first share
        if sp == 0:
            m = tl.load(sink_ptr + h * G + g, mask=g_ok, other=0.0).to(tl.float32)
            l += 1.0
    nblk = (n + BS - 1) // BS
    if WINDOW > 0:
        seen = tl.maximum(n - WINDOW, 0)       # the first position this row sees
        b0 = seen // BS
        per = (nblk - b0 + S - 1) // S
        i = b0 + sp * per
    else:
        per = (nblk + S - 1) // S              # blocks per share, from this replay's length
        i = sp * per
    end = tl.minimum(i + per, nblk)
    while i < end:                             # (a while loop: Triton's interpreter can't use a loaded
        bi = i + rj                            # value as a for-loop bound)
        b_ok = bi < end
        blk = tl.load(tables_ptr + b * table_stride + bi, mask=b_ok, other=0).to(tl.int64)
        offs = blk[:, None] * s_blk + layer * s_layer + h * s_kvh + rs[:, None] * s_slot + d[None, :]
        s_ok = b_ok & (bi * BS + rs < n)
        if WINDOW > 0:
            s_ok = s_ok & (bi * BS + rs >= seen)
        k = tl.load(k_ptr + offs, mask=s_ok[:, None], other=0.0)          # [BS, D]
        v = tl.load(v_ptr + offs, mask=s_ok[:, None], other=0.0)
        if IEEE:   # float32 model: true float32 products, not TF32
            scores = tl.dot(q, tl.trans(k), input_precision="ieee")       # [G_PAD, BS]
        else:      # 16-bit model: exact products, float32 sums
            scores = tl.dot(q, tl.trans(k))
        scores = tl.where(s_ok[None, :], scores * scale, float("-inf"))
        m_new = tl.maximum(m, tl.max(scores, axis=1))
        alpha = tl.exp(m - m_new)              # rescales what was summed under the old maximum
        p = tl.exp(scores - m_new[:, None])
        l = l * alpha + tl.sum(p, axis=1)
        if IEEE:
            pv = tl.dot(p, v, input_precision="ieee")
        else:      # like FlashAttention: probabilities cast to 16 bits for the multiply with V
            pv = tl.dot(p.to(v.dtype), v)
        acc = acc * alpha[:, None] + pv
        m = m_new
        i += NB
    if S == 1:
        out = acc / l[:, None]
        tl.store(out_ptr + q_rows[:, None] * D + d[None, :], out.to(out_ptr.dtype.element_ty),
                 mask=g_ok[:, None])
    else:                                      # a partial: combined by _combine (an empty share: m = -inf, l = 0)
        prow = q_rows * S + sp
        tl.store(pm_ptr + prow, m, mask=g_ok)
        tl.store(pl_ptr + prow, l, mask=g_ok)
        tl.store(pacc_ptr + prow[:, None] * D + d[None, :], acc, mask=g_ok[:, None])


@triton.jit
def _combine(pm_ptr, pl_ptr, pacc_ptr, out_ptr, S: tl.constexpr, D: tl.constexpr):
    """out[row] = sum_s exp(m_s - M) acc_s / sum_s exp(m_s - M) l_s, M = max_s m_s: one program per (row, head)."""
    r = tl.program_id(0).to(tl.int64)
    s = tl.arange(0, S)
    d = tl.arange(0, D)
    m = tl.load(pm_ptr + r * S + s)
    l = tl.load(pl_ptr + r * S + s)
    big = tl.max(m, axis=0)
    w = tl.where(m == float("-inf"), 0.0, tl.exp(m - big))
    acc = tl.load(pacc_ptr + (r * S + s)[:, None] * D + d[None, :])
    out = tl.sum(acc * w[:, None], axis=0) / tl.sum(l * w, axis=0)
    tl.store(out_ptr + r * D + d, out.to(out_ptr.dtype.element_ty))


DECODE_NB = 1           # Step 83: pool blocks (16 positions each) per loop step of the decode kernel
DECODE_WARPS = None     # warps per program; None: warps_for(rows) (Step 83)


def splits_for(rows: int, kv_heads: int) -> int:
    """Shares of the positions per (row, KV head). Depends only on the shapes, so a CUDA graph records one choice.
    Step 68: ~64 programs (1 from 32 rows up). Step 83 (L4 sweep, `gpu/check_long.py`): ~256 programs, i.e. for a
    2-KV-head model 16 shares up to 8 rows, 4 at 32, 1 at 128. Users that share a long context (the code test) then
    read the same blocks at about the same time from the L2: 32 users x 6,200 positions 352 -> 128 µs per layer;
    short contexts and unshared long ones unchanged (an empty share exits at once)."""
    s = 1
    while s < 16 and rows * kv_heads * s * 2 <= 256:
        s *= 2
    return s


def warps_for(rows: int) -> int:
    """Step 83: 2 warps per program from 8 rows (128 users x 128 positions 19.3 -> 13.0 µs), 4 below."""
    return 2 if rows >= 8 else 4


@triton.jit
def _prefill_step(b, q, m, l, acc, n, qlen, tab, k_ptr, v_ptr, layer, scale, s_blk, s_layer, s_slot, s_kvh, h, s, d,
                  BS: tl.constexpr, BN: tl.constexpr, IEEE: tl.constexpr, MASK: tl.constexpr = True,
                  EXP2: tl.constexpr = False, WINDOW: tl.constexpr = 0):
    """One step of the prompt kernel's loop: BN positions from position b * BN.
    Step 87: MASK=False for steps every query of the tile sees whole (below its shortest row's length): no bounds or
    causal masks there. EXP2: `scale` already holds log2(e), and exp2 replaces exp (FlashAttention-2's trick: the
    base cancels in acc / l)."""
    pos = b * BN + s
    if MASK:
        inside = pos < n
        blk = tl.load(tab + pos // BS, mask=inside, other=0).to(tl.int64)     # each position's pool block
    else:
        blk = tl.load(tab + pos // BS).to(tl.int64)
    offs = (blk * s_blk + layer * s_layer + h * s_kvh + (pos % BS) * s_slot)[:, None] + d[None, :]
    if MASK:
        k = tl.load(k_ptr + offs, mask=inside[:, None], other=0.0)
        v = tl.load(v_ptr + offs, mask=inside[:, None], other=0.0)
    else:
        k = tl.load(k_ptr + offs)
        v = tl.load(v_ptr + offs)
    if IEEE:
        sc = tl.dot(q, tl.trans(k), input_precision="ieee")
    else:
        sc = tl.dot(q, tl.trans(k))
    if MASK:
        sees = pos[None, :] < qlen[:, None]
        if WINDOW > 0:
            sees = sees & (pos[None, :] >= qlen[:, None] - WINDOW)
        sc = tl.where(sees, sc * scale, float("-inf"))
        m_new = tl.maximum(m, tl.max(sc, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)    # padding queries see nothing at all
    else:
        sc = sc * scale
        m_new = tl.maximum(m, tl.max(sc, axis=1))
        m_safe = m_new
    if EXP2:
        alpha = tl.exp2(m - m_safe)
        p = tl.exp2(sc - m_safe[:, None])
    else:
        alpha = tl.exp(m - m_safe)             # rescales what was summed under the old maximum
        p = tl.exp(sc - m_safe[:, None])
    l = l * alpha + tl.sum(p, axis=1)
    if IEEE:
        pv = tl.dot(p, v, input_precision="ieee")
    else:
        pv = tl.dot(p.to(v.dtype), v)
    acc = acc * alpha[:, None] + pv
    return m_new, l, acc


@triton.jit
def _paged_prefill(q_ptr, k_ptr, v_ptr, tables_ptr, lens_ptr, tiles_ptr, out_ptr, sink_ptr, sink_scale,
                   layer, scale, table_stride,
                   s_blk, s_layer, s_slot, s_kvh,
                   G: tl.constexpr, G_PAD: tl.constexpr, TM: tl.constexpr, KVH: tl.constexpr, D: tl.constexpr,
                   BS: tl.constexpr, BN: tl.constexpr, IEEE: tl.constexpr,
                   M: tl.constexpr, PACK: tl.constexpr, SPLIT: tl.constexpr, EXP2: tl.constexpr,
                   SINK: tl.constexpr, WINDOW: tl.constexpr):
    """One program per (tile, KV head): up to TM consecutive rows of ONE sequence (same block table, lengths
    increasing by one), all G query heads of this KV head: an [M, D] query block sharing each key tile.
    Each step of the loop takes BN positions (Step 68b: BN / BS pool blocks, each found through the table; Step 68
    took one block, 16 positions, too small a product for the tensor cores).
    Query slot j of the M: Step 68's layout (PACK=False) j = row * G_PAD + head, the heads padded to a power of two
    (G = 6 -> 8: a quarter of every product wasted); Step 87's (PACK=True) j = row * G + head, TM = M // G rows
    (G = 6, M = 128: 21 rows, 126 of 128 slots used). SPLIT (Step 87): the steps below the tile's first row's length
    (every query sees all of them) run without masks; only the last steps, on the diagonal, are masked."""
    t = tl.program_id(0)
    h = tl.program_id(1)
    r0 = tl.load(tiles_ptr + 2 * t)
    nr = tl.load(tiles_ptr + 2 * t + 1)
    if nr > 0:
        j = tl.arange(0, M)
        if PACK:
            i, g = j // G, j % G               # query j: row r0 + i, query head h * G + g
            ok = (i < nr) & (j < TM * G)
        else:
            i, g = j // G_PAD, j % G_PAD
            ok = (i < nr) & (g < G)
        row = (r0 + tl.minimum(i, nr - 1)).to(tl.int64)
        q_rows = row * (KVH * G) + h * G + tl.minimum(g, G - 1)
        d = tl.arange(0, D)
        s = tl.arange(0, BN)
        q = tl.load(q_ptr + q_rows[:, None] * D + d[None, :], mask=ok[:, None], other=0.0)
        qlen = tl.load(lens_ptr + row)         # each query's own length: the causal mask
        n = tl.load(lens_ptr + r0 + nr - 1)    # the tile's longest row (its last)
        m = tl.full([M], float("-inf"), tl.float32)
        l = tl.zeros([M], tl.float32)
        acc = tl.zeros([M, D], tl.float32)
        if SINK:
            m = tl.load(sink_ptr + h * G + tl.minimum(g, G - 1)).to(tl.float32) * sink_scale
            l += 1.0
        tab = tables_ptr + r0.to(tl.int64) * table_stride
        b = 0
        if WINDOW > 0:                             # from the first position the tile's first row sees; every step masked
            b = tl.maximum(tl.load(lens_ptr + r0) - WINDOW, 0) // BN
        elif SPLIT:
            full = tl.load(lens_ptr + r0) // BN    # steps that every query of the tile sees whole
            while b < full:
                m, l, acc = _prefill_step(b, q, m, l, acc, n, qlen, tab, k_ptr, v_ptr, layer, scale, s_blk,
                                          s_layer, s_slot, s_kvh, h, s, d, BS, BN, IEEE, False, EXP2)
                b += 1
        while b * BN < n:
            m, l, acc = _prefill_step(b, q, m, l, acc, n, qlen, tab, k_ptr, v_ptr, layer, scale, s_blk, s_layer,
                                      s_slot, s_kvh, h, s, d, BS, BN, IEEE, True, EXP2, WINDOW)
            b += 1
        out = acc / tl.where(l == 0.0, 1.0, l)[:, None]
        tl.store(out_ptr + q_rows[:, None] * D + d[None, :], out.to(out_ptr.dtype.element_ty), mask=ok[:, None])


def paged_decode_attention(q: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor, layer: int,
                           tables: torch.Tensor, lens: torch.Tensor, scale: float,
                           splits: int | None = None, nb: int | None = None,
                           warps: int | None = None, sinks: torch.Tensor | None = None, window: int = 0) -> torch.Tensor:
    """q: [B, H, D] (one new token per user, RoPE applied); k_pool, v_pool: [blocks, layers, 16, KVH, D];
    tables: int32 [B, max_blocks] (rows padded with any valid block id); lens: int32 [B], positions each
    user sees, including the new one (>= 1). Returns [B, H, D] in q's dtype.
    splits: shares of the positions per (row, KV head) (Step 68); None: splits_for(B, KVH); 1: no split.
    nb: pool blocks per loop step (Step 83; None: DECODE_NB); warps: per program (None: DECODE_WARPS).
    sinks: [H], window: positions a row sees (Step 104)."""
    B, H, D = q.shape
    _, _, BS, KVH, D2 = k_pool.shape
    if D2 != D or H % KVH or k_pool.stride() != v_pool.stride() or not k_pool.is_contiguous():
        raise ValueError("pool and query shapes don't match")
    if tables.dtype != torch.int32 or lens.dtype != torch.int32 or tables.shape[0] != B:
        raise ValueError("tables and lens must be int32, one row per user")
    G = H // KVH
    S = splits_for(B, KVH) if splits is None else splits
    q = q.contiguous()
    out = torch.empty_like(q)
    sb, sl, ss, sk, _ = k_pool.stride()
    if S > 1:
        pm = torch.empty(B * H * S, dtype=torch.float32, device=q.device)
        pl = torch.empty_like(pm)
        pacc = torch.empty(B * H * S, D, dtype=torch.float32, device=q.device)
    else:
        pm = pl = pacc = out                   # unused
    _paged_decode[(B, KVH, S)](q, k_pool, v_pool, tables, lens, out, pm, pl, pacc, q if sinks is None else sinks,
                               layer, scale, tables.stride(0), sb, sl, ss, sk, G=G, G_PAD=max(16, triton.next_power_of_2(G)), KVH=KVH,
                               D=D, BS=BS, IEEE=q.dtype == torch.float32, S=S, NB=nb or DECODE_NB,
                               SINK=sinks is not None, WINDOW=window,
                               num_warps=warps or DECODE_WARPS or warps_for(B))
    if S > 1:
        _combine[(B * H,)](pm, pl, pacc, out, S=S, D=D)
    return out


# The prompt kernel's shape, from the L4 sweep (Step 68b, gpu/check_attention.sweep_prefill; one layer, Qwen2.5-1.5B,
# bf16): 2,048 rows 0.817 ms with Step 68's (8 rows, 16 positions, 4 warps) -> 0.450 ms; 512 rows 0.109 -> 0.066 ms.
# The warps matter most: the same tile with 4 warps took 13.1 ms (2,048 rows).
PREFILL_TM = 16         # rows per tile (Step 68: 8), when PREFILL_PACK is off
PREFILL_BN = 64         # positions per step of its loop (Step 68: 16, one pool block)
PREFILL_WARPS = 8
# Step 83 tried a for loop over a loaded count (which Triton pipelines) instead of the while: slower in every setting
# (4 x 2,048 rows from position 4,096: 8.3 ms while, 8.9-10.4 ms for), and out of shared memory in float32.
# Step 87 (FlashAttention-2's ideas, see _paged_prefill): query slots per program, packed (row, head) layout,
# unmasked steps below the diagonal, exp2.
PREFILL_M = 128         # query slots per program when packed (rows per tile: PREFILL_M // heads per KV head)
# Step 87 sweep (gpu/prefill87.py, L4, one layer, bf16): all three with M 128, BN 64, 8 warps: the code test's prompt
# step 4 x 2,048 rows 1.75 -> 1.09 ms from position 0 and 8.19 -> 5.31 ms from 4,096; one 8,192 prompt 6.73 -> 4.29 ms
# (31 -> 49 TFLOPS). Each helps alone (pack ~20%, split ~7%, exp2 ~10%).
PREFILL_PACK = True
PREFILL_SPLIT = True
PREFILL_EXP2 = True
LOG2E = 1.4426950408889634


PREFILL_M_WIDE = 64     # Step 124: with heads wider than 128 (Qwen3.5: 256), whose 128 queries do not fit in shared memory in float32


def query_slots(D: int) -> int:
    return PREFILL_M if D <= 128 else min(PREFILL_M, PREFILL_M_WIDE)


def tile_rows(G: int, D: int = 128) -> int:
    """Rows per prompt tile for G query heads (each D wide) per KV head, as the kernel is set now."""
    if PREFILL_PACK:
        return max(1, query_slots(D) // G)
    return PREFILL_TM


def prefill_tiles(row_counts: list[int], tm: int | None = None, G: int | None = None, D: int = 128) -> list[tuple[int, int]]:
    """(first row, rows) of each tile: every sequence's rows cut into tiles of up to tm (default: tile_rows(G, D) as the
    kernel is set now, so the tiles match it; G is needed only when the layout is packed); tiles never span two."""
    tm = tm or (tile_rows(G, D) if G else PREFILL_TM)
    tiles, r = [], 0
    for T in row_counts:
        for a in range(0, T, tm):
            tiles.append((r + a, min(tm, T - a)))
        r += T
    return tiles


def paged_prefill_attention(q: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor, layer: int,
                            tables: torch.Tensor, lens: torch.Tensor, tiles: torch.Tensor, scale: float,
                            sinks: torch.Tensor | None = None, window: int = 0) -> torch.Tensor:
    """Like paged_decode_attention for many rows (prompt chunks): q [R, H, D], tables [R, W], lens [R] per row as
    there; tiles: int32 [T, 2] (first row, row count) from prefill_tiles(..., G=H // KVH, D=D); rows of a tile belong to
    one sequence and are consecutive positions. Rows with count 0 are skipped (graph padding)."""
    R, H, D = q.shape
    _, _, BS, KVH, D2 = k_pool.shape
    if D2 != D or H % KVH or k_pool.stride() != v_pool.stride() or not k_pool.is_contiguous():
        raise ValueError("pool and query shapes don't match")
    if tables.dtype != torch.int32 or lens.dtype != torch.int32 or tiles.dtype != torch.int32:
        raise ValueError("tables, lens and tiles must be int32")
    G = H // KVH
    q = q.contiguous()
    out = torch.empty_like(q)
    sb, sl, ss, sk, _ = k_pool.stride()
    tiles = tiles.reshape(-1, 2).contiguous()
    TM = tile_rows(G, D)
    G_PAD = max(triton.next_power_of_2(G), 16 // PREFILL_TM)
    M = query_slots(D) if PREFILL_PACK else PREFILL_TM * G_PAD
    if PREFILL_PACK and TM * G > M:
        raise ValueError(f"{G} heads per KV head do not fit {M} query slots")
    _paged_prefill[(tiles.shape[0], KVH)](q, k_pool, v_pool, tables, lens, tiles, out,
                                          q if sinks is None else sinks, LOG2E if PREFILL_EXP2 else 1.0, layer,
                                          scale * LOG2E if PREFILL_EXP2 else scale,
                                          tables.stride(0), sb, sl, ss, sk, G=G, G_PAD=G_PAD, TM=TM,
                                          KVH=KVH, D=D, BS=BS, BN=max(PREFILL_BN // 2 if D > 128 and q.dtype == torch.float32 else PREFILL_BN, BS),
                                          IEEE=q.dtype == torch.float32, M=M, PACK=PREFILL_PACK,
                                          SPLIT=PREFILL_SPLIT, EXP2=PREFILL_EXP2, SINK=sinks is not None, WINDOW=window, num_warps=PREFILL_WARPS)
    return out


def reference(q, k_pool, v_pool, layer, tables, lens, scale, acc=torch.float32, sinks=None, window=0):
    """The same thing in plain PyTorch, one user at a time, computed in `acc` (float32, or float64
    for the exact answer the tests measure both against)."""
    B, H, D = q.shape
    BS, KVH = k_pool.shape[2], k_pool.shape[3]
    out = torch.empty_like(q)
    for b in range(B):
        n = int(lens[b])
        blocks = tables[b, :-(-n // BS)].long()
        k = k_pool[blocks, layer].reshape(-1, KVH, D)[:n].to(acc)        # [n, KVH, D]
        v = v_pool[blocks, layer].reshape(-1, KVH, D)[:n].to(acc)
        k = k.repeat_interleave(H // KVH, dim=1)                         # [n, H, D]
        v = v.repeat_interleave(H // KVH, dim=1)
        s = torch.einsum("hd,nhd->hn", q[b].to(acc), k) * scale
        if window:
            s[:, :max(0, n - window)] = float("-inf")
        if sinks is not None:
            s = torch.cat([s, sinks[:, None].to(acc)], dim=1)
        w = torch.softmax(s, dim=-1)[:, :n]
        out[b] = torch.einsum("hn,nhd->hd", w, v).to(q.dtype)
    return out
