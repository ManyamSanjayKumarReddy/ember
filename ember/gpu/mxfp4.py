"""gpt-oss's experts on a GPU (BUILD_LOG Step 104): which expert a token needs is known only on the GPU, and stays there.

T tokens with k experts each are P = T * k pairs. Sorted by expert they form runs, one per expert, cut into tiles of up to BM
pairs. A tile is one row of work: (expert, first pair, pairs). There are at most (P + (BM - 1) * experts) / BM tiles, whatever
the routing, so the kernels start a fixed number of programs and those without a tile return at once. No size and no
decision depends on the data: a CUDA graph can hold it all.

    route -> plan -> _mx_mm(gate and up, then the gated unit) -> _mx_mm(down, times the pair's weight) -> sum over the k pairs

Up to ONE_BY_ONE tokens a tile is one pair, which needs no sorting: every weight is read once and used once, so memory
sets the speed. Above, tl.dot multiplies a tile of x with a block of unpacked weights.

Order of the weights on the GPU (`interleave`): slices of 32 output rows; in a slice the first 32-bit word of every row, then the
second of every row, and so on. The words a program reads next then lie next to each other, 128 bytes at a time; in the
file's order each row's few bytes came from another place (Step 105).

A code is unpacked without any type conversion, which this GPU does at a quarter of its usual speed or less (Step 105): sign, two
exponent bits and the fraction bit put at the matching places of an fp32 give the value times 2^-126, 0.5 included (fp32 has numbers
without a leading 1 down there, as MXFP4 has). Times the power of two, the upper half of the result is the weight as bf16, exactly.
2^126 times a power of two above 1 would not fit in an fp32, so the kernel's weights are 2^64 too small and its sums get that back at
the end: exact for scale bytes from 65 to 192 (gpt-oss-20b has 115 to 136).

Step 106: bf16 models on a GPU use kernels in CUDA instead (ember/kernels/mxfp4_mm.cu), with their own order of the weights ("lanes",
that of ember/gpu/q4_marlin.py). The kernels here remain for float32, and where that file cannot be built (or EMBER_MXFP4=triton).

Debug without a GPU: TRITON_INTERPRET=1 (set before importing).
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

# From the L4 sweep on real hidden states (Step 105, gpu/speed104.py): one layer's experts, 1 token 0.32 -> 0.23 ms, 32 tokens
# 2.6 -> 1.2 ms, 1,024 tokens 12.3 -> 10.2 ms against the file's order and the first guess of the sizes.
ONE_BY_ONE = 4                  # tokens in a step up to which every pair is its own tile
SLICE = 32                      # rows per slice of `interleave`
ALONE = dict(BN=64, WORDS=16, num_warps=4)      # one token; output rows and 32-bit words of 8 weights per loop step
VECTOR = dict(BN=32, WORDS=8, num_warps=4)      # 2 to ONE_BY_ONE tokens
MATRIX = dict(BN=64, WORDS=8, num_warps=2)


@triton.jit
def _mx_mm(x_ptr, q_ptr, e_ptr, b_ptr, y_ptr, tiles_ptr, from_ptr, to_ptr, p_ptr, limit, N, NW, TOP_K: tl.constexpr,
           SLICE: tl.constexpr, GLU: tl.constexpr, IEEE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, WORDS: tl.constexpr):
    """Program (tile, block of BN rows of the matrix). Pair i of all pairs reads row from[i] of x and writes row to[i] of y.
    q: int32 words of 8 codes, [experts, N / SLICE, NW, SLICE]; e: [experts, N / SLICE, NW / 4, SLICE]. SLICE = 1: the file's order. GLU: rows 2j and 2j + 1 are gate and up of hidden unit j; y gets
    the gated unit [pairs, N / 2]. Else y = p * (x W^T + b), float32.
    BM = 1: tile t is pair t, `tiles` holds each pair's expert only, and `from` and `to` are not used."""
    t = tl.program_id(0)
    if BM == 1:
        expert = tl.load(tiles_ptr + t).to(tl.int64)
        first, count = t, 1
    else:
        expert = tl.load(tiles_ptr + 3 * t).to(tl.int64)
        first = tl.load(tiles_ptr + 3 * t + 1)
        count = tl.load(tiles_ptr + 3 * t + 2)
    if count > 0:
        K = NW * 8
        rm = tl.arange(0, BM)
        m_ok = rm < count
        pair = first + tl.minimum(rm, count - 1)
        if BM == 1:
            src = (pair // TOP_K if GLU else pair).to(tl.int64)     # y = down(...) reads h, a row per pair
        else:
            src = tl.load(from_ptr + pair).to(tl.int64)
        rn = tl.program_id(1) * BN + tl.arange(0, BN)
        n_ok = rn < N
        w_rows = q_ptr + expert * N * NW + ((rn // SLICE).to(tl.int64) * (NW * SLICE) + rn % SLICE)[:, None]
        e_rows = e_ptr + expert * N * (NW // 4) + ((rn // SLICE).to(tl.int64) * (NW // 4 * SLICE) + rn % SLICE)[:, None]
        ww = tl.arange(0, WORDS)
        if BM == 1:
            acc1 = tl.zeros([BN, WORDS], tl.float32)
        else:
            acc = tl.zeros([BM, BN], tl.float32)
        for w0 in range(0, NW, WORDS):
            kw = w0 + ww
            ok = n_ok[:, None] & (kw < NW)[None, :]
            w = tl.load(w_rows + kw[None, :] * SLICE, mask=ok, other=0, eviction_policy="evict_first")
            e = tl.load(e_rows + (kw >> 2)[None, :] * SLICE, mask=ok, other=0, eviction_policy="evict_first").to(tl.int32)
            s = ((e + 62) << 23).to(tl.float32, bitcast=True)          # 2^(e - 127), 2^126 for the way through fp32, 2^-64
            if BM == 1:
                dot = tl.zeros([BN, WORDS], tl.float32)
                for i in tl.static_range(8):
                    c = w << (28 - 4 * i)
                    v = ((c & -2147483648) | ((c >> 6) & 0x01C00000)).to(tl.float32, bitcast=True)
                    x = tl.load(x_ptr + src * K + (kw * 8 + i), mask=kw < NW, other=0.0).to(tl.float32)
                    dot += v * x[None, :]
                acc1 += dot * s
            else:
                c = w[:, :, None] << (28 - 4 * tl.arange(0, 8))[None, None, :]
                v = ((c & -2147483648) | ((c >> 6) & 0x01C00000)).to(tl.float32, bitcast=True)
                wd = tl.reshape(v * s[:, :, None], (BN, WORDS * 8))
                kk = w0 * 8 + tl.arange(0, WORDS * 8)
                x = tl.load(x_ptr + src[:, None] * K + kk[None, :], mask=m_ok[:, None] & (kk < K)[None, :], other=0.0)
                if IEEE:
                    acc += tl.dot(x.to(tl.float32), tl.trans(wd), input_precision="ieee")
                else:
                    wb = (wd.to(tl.int32, bitcast=True) >> 16).to(tl.int16).to(tl.bfloat16, bitcast=True)
                    acc += tl.dot(x.to(tl.bfloat16), tl.trans(wb))
        if BM == 1:
            acc = tl.sum(acc1, axis=1)[None, :]
        acc = acc * 18446744073709551616.0                          # 2^64
        acc += tl.load(b_ptr + expert * N + rn, mask=n_ok, other=0.0).to(tl.float32)[None, :]
        if BM == 1:
            dst = pair.to(tl.int64)
        else:
            dst = tl.load(to_ptr + pair).to(tl.int64)
        if GLU:
            gu = tl.reshape(acc, (BM, BN // 2, 2))
            g, u = tl.split(gu)
            g = tl.minimum(g, limit)
            u = tl.minimum(tl.maximum(u, -limit), limit)
            h = g / (1.0 + tl.exp(-1.702 * g)) * (u + 1.0)
            cols = tl.program_id(1) * (BN // 2) + tl.arange(0, BN // 2)
            tl.store(y_ptr + dst[:, None] * (N // 2) + cols[None, :], h.to(y_ptr.dtype.element_ty),
                     mask=m_ok[:, None] & (cols < N // 2)[None, :])
        else:
            p = tl.load(p_ptr + dst)
            tl.store(y_ptr + dst[:, None] * N + rn[None, :], acc * p[:, None], mask=m_ok[:, None] & n_ok[None, :])


@triton.jit
def _sum_pairs(y_ptr, out_ptr, D, TOP_K: tl.constexpr, BLOCK: tl.constexpr):
    """out[token] = the sum of its TOP_K rows of y."""
    t = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = cols < D
    s = tl.zeros([BLOCK], tl.float32)
    for i in tl.static_range(TOP_K):
        s += tl.load(y_ptr + (t * TOP_K + i) * D + cols, mask=ok, other=0.0)
    tl.store(out_ptr + t * D + cols, s.to(out_ptr.dtype.element_ty), mask=ok)


def interleave(q: torch.Tensor, e: torch.Tensor, back: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """uint8 q [experts, N, K / 2] and e [experts, N, K / 32] from the file's order into the kernels' (or back); same shapes."""
    E, N, _ = q.shape
    out = []
    for t in (q.view(torch.int32), e):
        n = t.shape[2]
        t = t.reshape(E, -1, n, SLICE) if back else t.reshape(E, -1, SLICE, n)
        out.append(t.transpose(2, 3).contiguous().view(E, N, n))
    return out[0].view(torch.uint8), out[1]


# The CUDA kernels' configurations: rows and columns of a block, as in the switch of mxfp4_mm.cu; then the ones to use, by rows of a tile
# (Step 106 on an L4: gpu/sweep106.py, gpu/tune106.py).
CUDA_MM = [(16, 128), (32, 128), (32, 256), (64, 128), (64, 256)]
CUDA_TILES = {16: 0, 32: 2, 64: 4}


def cuda_rows_per_tile(tokens: int, top_k: int, experts: int) -> int:
    """As `rows_per_tile`, for the CUDA kernels (gpu/tune106.py: all layers in turn, so that no weights are in the cache)."""
    if tokens <= 2:
        return 1
    average = tokens * top_k / experts
    return 16 if average < 4 else 32 if average <= 16 else 64


def best_order(moe) -> str:
    from . import q4_marlin
    if moe.gu_bias.dtype != torch.bfloat16 or os.environ.get("EMBER_MXFP4") == "triton" or q4_marlin.available() is not None:
        return "slices"
    return "lanes"


def to_lanes(q: torch.Tensor, e: torch.Tensor) -> None:
    """uint8 q [experts, N, K / 2] and e [experts, N, K / 32] from the file's order into the CUDA kernels', in place, one expert at a time:
    q as in ember/gpu/q4_marlin.py; e per slice of 32 columns and group of 32 k as 8 x 4 bytes, [column % 8][column // 8]."""
    from .q4_marlin import shuffle_q
    E, N, NG = e.shape
    for i in range(E):
        q[i] = shuffle_q(q[i]).reshape(-1).view(torch.uint8).view(N, -1)
        e[i] = e[i].reshape(N // 32, 4, 8, NG).permute(0, 3, 2, 1).reshape(N, NG)


def rows_per_tile(tokens: int, top_k: int, experts: int) -> int:
    """Pairs per tile: 1 for very few tokens, else 16 to 64, the more an expert gets on average."""
    if tokens <= ONE_BY_ONE:
        return 1
    average = tokens * top_k / experts
    return 16 if average <= 4 else 32 if average <= 16 else 64


@triton.jit
def _plan_order(which_ptr, order_ptr, token_ptr, counts_ptr, first_ptr, P, TOP_K: tl.constexpr, BP: tl.constexpr):
    """One program per expert: it finds its own pairs, and how many pairs come before them."""
    e = tl.program_id(0)
    i = tl.arange(0, BP)
    w = tl.load(which_ptr + i, mask=i < P, other=1 << 20).to(tl.int32)
    mine = w == e
    first = tl.sum((w < e).to(tl.int32), axis=0)
    place = first + tl.cumsum(mine.to(tl.int32), axis=0) - 1
    tl.store(order_ptr + place, i, mask=mine)
    tl.store(token_ptr + place, i // TOP_K, mask=mine)
    tl.store(counts_ptr + e, tl.sum(mine.to(tl.int32), axis=0))
    tl.store(first_ptr + e, first)


@triton.jit
def _plan_tiles(counts_ptr, first_ptr, tiles_ptr, n, E: tl.constexpr, BM: tl.constexpr, BT: tl.constexpr):
    """Tile t belongs to the first expert whose tiles, added to those of all before it, reach beyond t."""
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    ok = t < n
    tiles = (tl.load(counts_ptr + tl.arange(0, E)) + BM - 1) // BM
    done = t[:, None] >= tl.cumsum(tiles, axis=0)[None, :]
    of = tl.sum(done.to(tl.int32), axis=1)
    before = (t - tl.sum(tl.where(done, tiles[None, :], 0), axis=1)) * BM      # this expert's pairs in earlier tiles
    e = tl.minimum(of, E - 1)
    count = tl.minimum(tl.load(counts_ptr + e) - before, BM)
    tl.store(tiles_ptr + 3 * t, e, mask=ok)
    tl.store(tiles_ptr + 3 * t + 1, tl.load(first_ptr + e) + before, mask=ok)
    tl.store(tiles_ptr + 3 * t + 2, tl.where(of < E, count, 0), mask=ok)


SMALL_PLAN = 512                # pairs up to which `plan` is two small kernels instead of ~25 of PyTorch's


def plan(which: torch.Tensor, experts: int, bm: int, cuda: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """which: [T, k], the experts of each token. Returns int32 (tiles [n, 3]: expert, first pair, pairs (0: no tile);
    order [P]: the pairs sorted by expert, as places in the flattened `which`; token [P]: whose they are)."""
    k = which.shape[1]
    e = which.flatten()
    P, dev = e.numel(), e.device
    most = min(P, (P + (bm - 1) * experts) // bm)
    if (P <= SMALL_PLAN or cuda) and experts & (experts - 1) == 0:
        order, token = torch.empty(2, P, dtype=torch.int32, device=dev)
        counts, first = torch.empty(2, experts, dtype=torch.int32, device=dev)
        tiles = torch.empty(most, 3, dtype=torch.int32, device=dev)
        if cuda:                                        # Step 106: any number of pairs
            from .q4_marlin import ext
            ext().mx_sort(e.contiguous(), order, token, counts, first, k)
        else:
            _plan_order[(experts,)](e.contiguous(), order, token, counts, first, P, TOP_K=k, BP=triton.next_power_of_2(P), num_warps=1)
        _plan_tiles[(triton.cdiv(most, 32),)](counts, first, tiles, most, E=experts, BM=bm, BT=32, num_warps=1)
        return tiles, order, token
    ids = torch.arange(P, device=dev)
    # A counting sort: a pair's place is the pairs of smaller experts plus the earlier ones of its own.
    seen = torch.zeros(P, experts, dtype=torch.int32, device=dev).scatter_(1, e[:, None], 1).cumsum(0)
    counts = seen[-1]
    first = counts.cumsum(0) - counts
    place = first[e] + seen.gather(1, e[:, None])[:, 0] - 1
    order = torch.empty_like(ids).scatter_(0, place, ids)
    n_tiles = (counts + bm - 1) // bm
    ends = n_tiles.cumsum(0)
    t = torch.arange(most, device=dev)
    of = torch.searchsorted(ends, t, right=True)
    real = of < experts
    of = of.clamp(max=experts - 1)
    before = (t - (ends - n_tiles)[of]) * bm            # pairs of this expert in its earlier tiles
    count = torch.where(real, (counts[of] - before).clamp(max=bm), 0)
    return torch.stack([of, first[of] + before, count], dim=1).int(), order.int(), (order // k).int()


def run(moe, x: torch.Tensor, p: torch.Tensor, which: torch.Tensor) -> torch.Tensor:
    """x: [T, d]; p, which: [T, k] from moe.route. The experts' weighted sum [T, d]."""
    T, d = x.shape
    k, E = which.shape[1], moe.gu_q.shape[0]
    if moe.order == "lanes":
        return _run_cuda(moe, x, p, which)
    bm = rows_per_tile(T, k, E)
    if bm == 1:                                         # the sizes say it all: nothing to sort
        tiles = order = token = ids = which.contiguous().view(-1)
    else:
        tiles, order, token = plan(which, E, bm)
        ids = torch.arange(T * k, dtype=torch.int32, device=x.device)
    p = p.float().contiguous()                          # by place, like y
    cfg = dict(MATRIX if bm > 1 else VECTOR if T > 1 else ALONE)
    ieee = x.dtype == torch.float32
    N = moe.gu_q.shape[1]
    h = torch.empty(T * k, N // 2, dtype=x.dtype, device=x.device)
    _mx_mm[(tiles.shape[0], triton.cdiv(N, cfg["BN"]))](
        x.contiguous(), moe.gu_q.view(torch.int32), moe.gu_e, moe.gu_bias, h, tiles, token, ids, p, moe.limit, N, d // 8,
        GLU=True, IEEE=ieee, BM=bm, TOP_K=k, SLICE=SLICE if moe.order == "slices" else 1, **cfg)
    y = torch.empty(T * k, d, dtype=torch.float32, device=x.device)
    _mx_mm[(tiles.shape[0], triton.cdiv(d, cfg["BN"]))](
        h, moe.down_q.view(torch.int32), moe.down_e, moe.down_bias, y, tiles, ids, order, p, moe.limit, d, N // 16,
        GLU=False, IEEE=ieee, BM=bm, TOP_K=k, SLICE=SLICE if moe.order == "slices" else 1, **cfg)
    out = torch.empty_like(x)
    _sum_pairs[(T, triton.cdiv(d, 1024))](y, out, d, TOP_K=k, BLOCK=1024)
    return out


def _run_cuda(moe, x: torch.Tensor, p: torch.Tensor, which: torch.Tensor) -> torch.Tensor:
    from .q4_marlin import ext
    T, d = x.shape
    k, E, N = which.shape[1], moe.gu_q.shape[0], moe.gu_q.shape[1]
    bm = cuda_rows_per_tile(T, k, E)
    x, p = x.contiguous(), p.float().contiguous().view(-1)
    h = torch.empty(T * k, N // 2, dtype=x.dtype, device=x.device)
    y = torch.empty(T * k, d, dtype=torch.float32, device=x.device)
    if bm == 1:
        experts = which.contiguous().view(-1)
        ext().mx_mv(x, moe.gu_q, moe.gu_e, moe.gu_bias, h, experts, p, moe.limit, k, True)
        ext().mx_mv(h, moe.down_q, moe.down_e, moe.down_bias, y, experts, p, moe.limit, k, False)
    else:
        tiles, order, token = plan(which, E, bm, cuda=True)
        ids = torch.arange(T * k, dtype=torch.int32, device=x.device)
        cfg = CUDA_TILES[bm]
        ext().mx_mm(x, moe.gu_q, moe.gu_e, moe.gu_bias, h, tiles, token, ids, p, moe.limit, cfg, True)
        ext().mx_mm(h, moe.down_q, moe.down_e, moe.down_bias, y, tiles, ids, order, p, moe.limit, cfg, False)
    out = torch.empty_like(x)
    _sum_pairs[(T, triton.cdiv(d, 1024))](y, out, d, TOP_K=k, BLOCK=1024)
    return out
