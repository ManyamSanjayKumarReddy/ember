"""Decode attention for all users in one GPU kernel, reading the paged KV pool (BUILD_LOG Step 56, F7).

A decode step has one new query per user. For each (user, KV head) one Triton *program* walks the
user's block table, 16 positions at a time, with an online softmax (running max m, running sum l,
running output acc), all in float32, and writes the G query heads that share this KV head.

The KV pool is [blocks, layers, 16, kv_heads, head_dim] (engine/model.py BlockPool). Position p of
user b is in block tables[b, p // 16], slot p % 16.

Debug without a GPU: TRITON_INTERPRET=1 (set before importing this module) runs the kernel on the
CPU with numpy, exactly but slowly; tests/test_gpu_attention.py does that.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _paged_decode(q_ptr, k_ptr, v_ptr, tables_ptr, lens_ptr, out_ptr,
                  layer, scale, table_stride,
                  s_blk, s_layer, s_slot, s_kvh,
                  G: tl.constexpr, G_PAD: tl.constexpr, KVH: tl.constexpr, D: tl.constexpr,
                  BS: tl.constexpr, IEEE: tl.constexpr):
    b = tl.program_id(0)                       # user
    h = tl.program_id(1)                       # KV head
    g = tl.arange(0, G_PAD)                    # query heads sharing this KV head (padded)
    d = tl.arange(0, D)
    s = tl.arange(0, BS)
    g_ok = g < G

    # q: [B, H, D]; query head h*G + g uses KV head h.
    q_rows = (b * KVH * G + h * G + g).to(tl.int64)
    q = tl.load(q_ptr + q_rows[:, None] * D + d[None, :], mask=g_ok[:, None], other=0.0)

    n = tl.load(lens_ptr + b)                  # positions this user can see (incl. the new one)
    m = tl.full([G_PAD], float("-inf"), tl.float32)
    l = tl.zeros([G_PAD], tl.float32)
    acc = tl.zeros([G_PAD, D], tl.float32)
    i = 0
    while i * BS < n:                          # (a while loop: Triton's interpreter can't use a loaded
        blk = tl.load(tables_ptr + b * table_stride + i).to(tl.int64)   # value as a for-loop bound)
        offs = blk * s_blk + layer * s_layer + h * s_kvh + s[:, None] * s_slot + d[None, :]
        s_ok = i * BS + s < n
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
        i += 1
    out = acc / l[:, None]
    tl.store(out_ptr + q_rows[:, None] * D + d[None, :], out.to(out_ptr.dtype.element_ty),
             mask=g_ok[:, None])


def paged_decode_attention(q: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor, layer: int,
                           tables: torch.Tensor, lens: torch.Tensor, scale: float) -> torch.Tensor:
    """q: [B, H, D] (one new token per user, RoPE applied); k_pool, v_pool: [blocks, layers, 16, KVH, D];
    tables: int32 [B, max_blocks] (rows padded with any valid block id); lens: int32 [B], positions each
    user sees, including the new one (>= 1). Returns [B, H, D] in q's dtype."""
    B, H, D = q.shape
    _, _, BS, KVH, D2 = k_pool.shape
    if D2 != D or H % KVH or k_pool.stride() != v_pool.stride() or not k_pool.is_contiguous():
        raise ValueError("pool and query shapes don't match")
    if tables.dtype != torch.int32 or lens.dtype != torch.int32 or tables.shape[0] != B:
        raise ValueError("tables and lens must be int32, one row per user")
    G = H // KVH
    q = q.contiguous()
    out = torch.empty_like(q)
    sb, sl, ss, sk, _ = k_pool.stride()
    _paged_decode[(B, KVH)](q, k_pool, v_pool, tables, lens, out, layer, scale, tables.stride(0),
                            sb, sl, ss, sk, G=G, G_PAD=max(16, triton.next_power_of_2(G)), KVH=KVH,
                            D=D, BS=BS, IEEE=q.dtype == torch.float32)
    return out


def reference(q, k_pool, v_pool, layer, tables, lens, scale, acc=torch.float32):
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
        w = torch.softmax(torch.einsum("hd,nhd->hn", q[b].to(acc), k) * scale, dim=-1)
        out[b] = torch.einsum("hn,nhd->hd", w, v).to(q.dtype)
    return out
