//! One whole transformer layer in Rust: prompt chunks (BUILD_LOG Step 35) and, since
//! Step 41, decode steps too, with int8 or packed GGUF (4/6/8-bit) weights.
//!
//! Why: with PyTorch doing the small ops between our matmuls, the cores idle
//! between kernel calls and clock down (Step 34b). Here one thread pool runs the
//! entire layer, so the cores stay busy and the small ops use all of them too.
//!
//! The math is exactly `Transformer._attention` + `_mlp` in engine/model.py
//! (Llama / Qwen2-style layer: optional QKV bias, no q/k norms):
//!
//! ```text
//! x += Wo · attention(RoPE(Wqkv · rmsnorm(x) + b), KV cache)
//! x += Wdown · (silu(gate) * up),   [gate, up] = Wgate_up · rmsnorm(x)
//! ```

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use rayon::prelude::*;

use crate::kernels::{int8_linear, DEFAULT_CHUNK};
use crate::kquants::{linear_q8, quantize_acts32, Format};
use crate::pool;
use crate::w8a8::{quantize_acts, w8a8_linear};

/// Up to this many rows, int8 weights use the exact W8A16 kernel (decode, speculative
/// verify): the same math as the PyTorch path's. Same value as SMALL_M in engine/quant.py.
pub const SMALL_ROWS: usize = 16;

/// A raw pointer tasks may share, each writing its own disjoint part of the buffer.
#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
// SAFETY: used only where every task writes a disjoint range (see each use).
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

thread_local! {
    /// Attention scores scratch for spinning-pool tasks (one per thread, reused).
    static SCORES: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Below this many multiply-adds (rows x heads x keys x head_dim), decode attention runs on
/// one core (Step 44).
const SMALL_ATTENTION: usize = 1 << 20;

/// Time spent in each phase of `forward_layer`, summed over calls (nanoseconds).
/// Cheap (a clock read per phase per layer); read and reset with `take_profile`.
pub const PHASES: [&str; 8] =
    ["norm", "qkv matmul", "rope+cache", "attention", "o matmul", "gate_up matmul", "silu", "down matmul"];
static PROFILE: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

pub fn take_profile() -> Vec<(&'static str, f64)> {
    PHASES.iter().zip(&PROFILE).map(|(n, a)| (*n, a.swap(0, Ordering::Relaxed) as f64 * 1e-9)).collect()
}

struct Clock(Instant);
impl Clock {
    fn lap(&mut self, phase: usize) {
        let now = Instant::now();
        PROFILE[phase].fetch_add((now - self.0).as_nanos() as u64, Ordering::Relaxed);
        self.0 = now;
    }
}

/// A weight matrix [n, k] in one of the formats the layer can multiply with.
pub enum Weight<'a> {
    /// Our int8 (per-row scales). ≤ SMALL_ROWS rows: W8A16 (exact decode math);
    /// more: W8A8 with activation groups of `group` (wsum = per-group weight sums).
    Int8 { q: &'a [i8], scale: &'a [f32], wsum: &'a [f32], group: usize, n: usize, k: usize },
    /// A GGUF file's packed formats; several parts (e.g. Q, K, V) are stacked row-wise
    /// and share one rounding of the input (W4A8, Step 40b). Part = (raw rows, format, rows).
    Packed { parts: Vec<(&'a [u8], Format, usize)>, n: usize, k: usize },
}

impl Weight<'_> {
    pub fn n(&self) -> usize {
        match self { Weight::Int8 { n, .. } | Weight::Packed { n, .. } => *n }
    }
    pub fn k(&self) -> usize {
        match self { Weight::Int8 { k, .. } | Weight::Packed { k, .. } => *k }
    }
    /// Do the stored arrays have the sizes [n, k] needs?
    fn consistent(&self) -> bool {
        match self {
            Weight::Int8 { q, scale, wsum, group, n, k } => {
                q.len() == n * k && scale.len() == *n && *group > 0 && group % 32 == 0
                    && k % group == 0 && wsum.len() == n * (k / group)
            }
            Weight::Packed { parts, n, k } => {
                k % 32 == 0 && parts.iter().map(|p| p.2).sum::<usize>() == *n
                    && parts.iter().all(|(w, f, rows)| k % f.block() == 0 && w.len() == rows * f.row_bytes(*k))
            }
        }
    }
    /// out[t, n] = self . x[t, k]
    fn apply(&self, x: &[f32], t: usize, out: &mut [f32]) {
        match self {
            Weight::Int8 { q, scale, wsum, group, n, k } => {
                if t <= SMALL_ROWS {
                    int8_linear(x, t, q, scale, *n, *k, out, DEFAULT_CHUNK);
                } else {
                    let a = quantize_acts(x, t, *k, *group);
                    w8a8_linear(&a, q, scale, wsum, *n, out);
                }
            }
            Weight::Packed { parts, n, k } => {
                let a = quantize_acts32(x, t, *k);
                if parts.len() == 1 {
                    let (w, f, rows) = parts[0];
                    linear_q8(&a, w, f, rows, out);
                    return;
                }
                let mut col = 0;
                for &(w, f, rows) in parts {
                    let mut part = vec![0f32; t * rows];
                    linear_q8(&a, w, f, rows, &mut part);
                    for i in 0..t {
                        out[i * n + col..i * n + col + rows].copy_from_slice(&part[i * rows..(i + 1) * rows]);
                    }
                    col += rows;
                }
            }
        }
    }
}

pub struct LayerWeights<'a> {
    pub attn_norm: &'a [f32],
    pub wqkv: Weight<'a>,
    pub bqkv: Option<&'a [f32]>,
    pub wo: Weight<'a>,
    pub mlp_norm: &'a [f32],
    pub w_gate_up: Weight<'a>,
    pub w_down: Weight<'a>,
}

#[derive(Clone, Copy)]
pub struct Dims {
    pub d: usize,       // model width
    pub heads: usize,   // query heads
    pub kv_heads: usize,
    pub head_dim: usize,
    pub inter: usize,   // MLP hidden size
    pub eps: f32,
}

/// Run one layer on t new tokens at positions start..start+t, updating the
/// residual stream x [t, d] in place and writing this layer's keys/values into
/// k_cache / v_cache [max_seq, kv_heads, head_dim]. cos/sin: [t, head_dim/2].
/// Returns an error (and changes nothing) if the shapes don't fit together.
#[allow(clippy::too_many_arguments)]
pub fn forward_layer(x: &mut [f32], t: usize, w: &LayerWeights, dims: Dims,
                     k_cache: &mut [f32], v_cache: &mut [f32], start: usize,
                     cos: &[f32], sin: &[f32]) -> Result<(), String> {
    check(x.len(), t, w, dims, k_cache.len(), v_cache.len(), start, cos.len(), sin.len())?;
    pool::get().install(|| layer_body(x, t, w, dims, k_cache, v_cache, start, cos, sin));
    Ok(())
}

/// Every layer for t rows in one call (Step 44c: one call per decode step instead of one per
/// layer). `layers[i]` uses k_all/v_all[i * layer_len..(i + 1) * layer_len] as its KV cache.
#[allow(clippy::too_many_arguments)]
pub fn forward_layers(x: &mut [f32], t: usize, layers: &[(LayerWeights, Dims)],
                      k_all: &mut [f32], v_all: &mut [f32], layer_len: usize, start: usize,
                      cos: &[f32], sin: &[f32]) -> Result<(), String> {
    if k_all.len() != layers.len() * layer_len || v_all.len() != k_all.len() {
        return Err("KV caches must be [layers, max_seq, kv_heads, head_dim]".into());
    }
    for (w, dims) in layers {
        check(x.len(), t, w, *dims, layer_len, layer_len, start, cos.len(), sin.len())?;
    }
    pool::get().install(|| {
        for (((w, dims), kc), vc) in layers.iter().zip(k_all.chunks_mut(layer_len)).zip(v_all.chunks_mut(layer_len)) {
            layer_body(x, t, w, *dims, kc, vc, start, cos, sin);
        }
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn check(x_len: usize, t: usize, w: &LayerWeights, dims: Dims, k_len: usize, v_len: usize,
         start: usize, cos_len: usize, sin_len: usize) -> Result<(), String> {
    let Dims { d, heads, kv_heads, head_dim: hd, inter, .. } = dims;
    let (qd, kvd) = (heads * hd, kv_heads * hd);
    let nqkv = qd + 2 * kvd;
    let lin_ok = |l: &Weight, n: usize, k: usize| l.n() == n && l.k() == k && l.consistent();
    let checks = [
        (x_len == t * d, "x must be [t, d]"),
        (k_len >= (start + t) * kvd && v_len == k_len, "KV cache too small"),
        (cos_len == t * hd / 2 && sin_len == t * hd / 2, "cos/sin must be [t, head_dim/2]"),
        (kv_heads > 0 && heads % kv_heads == 0 && hd % 2 == 0, "bad head counts"),
        (w.attn_norm.len() == d && w.mlp_norm.len() == d, "norm weights must be [d]"),
        (lin_ok(&w.wqkv, nqkv, d), "wqkv must be [(heads + 2 kv_heads) head_dim, d]"),
        (lin_ok(&w.wo, d, qd), "wo must be [d, heads head_dim]"),
        (lin_ok(&w.w_gate_up, 2 * inter, d), "w_gate_up must be [2 inter, d]"),
        (lin_ok(&w.w_down, d, inter), "w_down must be [d, inter]"),
        (w.bqkv.is_none_or(|b| b.len() == nqkv), "bqkv must match wqkv's rows"),
    ];
    match checks.iter().find(|(ok, _)| !ok) {
        Some((_, msg)) => Err(msg.to_string()),
        None => Ok(()),
    }
}

/// One layer, shapes already checked; runs inside the rayon pool.
#[allow(clippy::too_many_arguments)]
fn layer_body(x: &mut [f32], t: usize, w: &LayerWeights, dims: Dims, k_cache: &mut [f32],
              v_cache: &mut [f32], start: usize, cos: &[f32], sin: &[f32]) {
    let Dims { d, heads, kv_heads, head_dim: hd, inter, eps } = dims;
    let (qd, kvd) = (heads * hd, kv_heads * hd);
    let nqkv = qd + 2 * kvd;
    // ---- attention block -------------------------------------------------
    let mut clock = Clock(Instant::now());
    let mut xn = vec![0f32; t * d];
    rms_norm(x, w.attn_norm, eps, d, &mut xn);
    clock.lap(0);
    let mut qkv = vec![0f32; t * nqkv];
    w.wqkv.apply(&xn, t, &mut qkv);
    clock.lap(1);

    // Bias, then RoPE on every q and k head of every row.
    let half = hd / 2;
    qkv.par_chunks_mut(nqkv).enumerate().for_each(|(i, row)| {
        if let Some(b) = w.bqkv {
            row.iter_mut().zip(b).for_each(|(v, b)| *v += b);
        }
        let (c, s) = (&cos[i * half..(i + 1) * half], &sin[i * half..(i + 1) * half]);
        for head in row[..qd + kvd].chunks_exact_mut(hd) {
            let (x1, x2) = head.split_at_mut(half);
            for j in 0..half {
                let (a, b) = (x1[j], x2[j]);
                x1[j] = a * c[j] - b * s[j];
                x2[j] = b * c[j] + a * s[j];
            }
        }
    });

    // Save this chunk's keys and values in the cache.
    let span = start * kvd..(start + t) * kvd;
    k_cache[span.clone()].par_chunks_mut(kvd).zip(v_cache[span].par_chunks_mut(kvd))
        .zip(qkv.par_chunks(nqkv))
        .for_each(|((kc, vc), row)| {
            kc.copy_from_slice(&row[qd..qd + kvd]);
            vc.copy_from_slice(&row[qd + kvd..]);
        });
    clock.lap(2);

    let mut att = vec![0f32; t * qd];
    attention(&qkv, nqkv, &k_cache[..(start + t) * kvd], &v_cache[..(start + t) * kvd],
              start, dims, &mut att);
    drop(qkv);
    clock.lap(3);

    let mut o = vec![0f32; t * d];
    w.wo.apply(&att, t, &mut o);
    drop(att);
    add_into(x, &o);
    clock.lap(4);

    // ---- MLP block (SwiGLU) ----------------------------------------------
    rms_norm(x, w.mlp_norm, eps, d, &mut xn);
    clock.lap(0);
    let mut gu = vec![0f32; t * 2 * inter];
    w.w_gate_up.apply(&xn, t, &mut gu);
    clock.lap(5);
    let mut hidden = vec![0f32; t * inter];
    // Split each row into pieces, so a single decode row is spread over the cores too.
    let silu = |h: &mut [f32], gate: &[f32], up: &[f32]| {
        for ((h, &g), &u) in h.iter_mut().zip(gate).zip(up) {
            *h = g / (1.0 + (-g).exp()) * u;      // silu(g) * u
        }
    };
    if t <= SMALL_ROWS {
        // decode: each row split into pieces on the spinning pool (Step 44b)
        let piece = inter.div_ceil(8);
        let pieces = inter.div_ceil(piece);
        let h_ptr = SendPtr(hidden.as_mut_ptr());
        let gu = &gu;
        crate::spin::par_for(t * pieces, &|task| {
            let h_ptr = h_ptr;
            let (i, p) = (task / pieces, task % pieces);
            let (c0, c1) = (p * piece, ((p + 1) * piece).min(inter));
            // SAFETY: task (i, p) owns hidden[i * inter + c0..i * inter + c1].
            let h = unsafe { std::slice::from_raw_parts_mut(h_ptr.0.add(i * inter + c0), c1 - c0) };
            let row = &gu[i * 2 * inter..(i + 1) * 2 * inter];
            silu(h, &row[c0..c1], &row[inter + c0..inter + c1]);
        });
    } else {
        hidden.par_chunks_mut(inter).zip(gu.par_chunks(2 * inter)).for_each(|(h, row)| {
            let (gate, up) = row.split_at(inter);
            silu(h, gate, up);
        });
    }
    drop(gu);
    clock.lap(6);
    w.w_down.apply(&hidden, t, &mut o);
    add_into(x, &o);
    clock.lap(7);
}

/// out = x / rms(x) * weight, row by row (float32, like engine/model.py rms_norm).
fn rms_norm(x: &[f32], weight: &[f32], eps: f32, d: usize, out: &mut [f32]) {
    out.par_chunks_mut(d).zip(x.par_chunks(d)).for_each(|(o, r)| {
        let ms = dot(r, r) / d as f32;
        let inv = 1.0 / (ms + eps).sqrt();
        for ((o, &v), &g) in o.iter_mut().zip(r).zip(weight) {
            *o = v * inv * g;
        }
    });
}

fn add_into(x: &mut [f32], y: &[f32]) {
    x.par_chunks_mut(4096).zip(y.par_chunks(4096)).for_each(|(x, y)| {
        x.iter_mut().zip(y).for_each(|(a, b)| *a += b);
    });
}

/// Dot product with 8 independent partial sums: the compiler turns the 8 lanes
/// into one AVX2 register (a single running sum would be one long dependency
/// chain, and float addition order may not be changed for us automatically).
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) {
        for l in 0..8 {
            acc[l] += x[l] * y[l];
        }
    }
    acc.iter().sum::<f32>() + tail
}

/// Rows of queries per attention task. With G query heads per KV head, each key
/// and value is loaded once and used ROWS * G times (Step 35b).
const ROWS: usize = 4;

/// Causal grouped-query attention for the t new rows.
/// qkv: [t, nqkv] (q heads first); keys/values: [start + t, kv_heads, hd];
/// out: [t, heads * hd]. Query row i (position start + i) sees keys 0..=start+i.
fn attention(qkv: &[f32], nqkv: usize, keys: &[f32], values: &[f32], start: usize, dims: Dims,
             out: &mut [f32]) {
    let qd = dims.heads * dims.head_dim;
    #[cfg(target_arch = "x86_64")]
    let simd = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let simd = false;
    if out.len() / qd <= ROWS {
        // Few rows (decode): a block of rows would be a single task, one core doing all of
        // attention. Instead one task per (row, head), so every core helps (Step 41), unless
        // the whole job is so small that handing out tasks costs more than it saves (Step 44:
        // short contexts, e.g. 16 heads x 136 keys x 128 = 280K multiply-adds per pass).
        let heads = dims.heads;
        let work = (out.len() / qd) * heads * (start + out.len() / qd) * dims.head_dim;
        let one = |scores: &mut Vec<f32>, (idx, o): (usize, &mut [f32])| {
            let ctx = Block { qkv, nqkv, keys, values, start, dims, i0: idx / heads };
            #[cfg(target_arch = "x86_64")]
            if simd {
                // SAFETY: AVX2 and FMA were detected just above.
                unsafe { attend_head_avx2(&ctx, idx % heads, scores, o) };
                return;
            }
            attend_head::<false>(&ctx, idx % heads, scores, o);
        };
        if work < SMALL_ATTENTION {
            let mut scores = Vec::new();
            out.chunks_mut(dims.head_dim).enumerate().for_each(|item| one(&mut scores, item));
        } else {
            // on the spinning pool (Step 44b); each task writes its own head's slice of `out`
            let (hd, out_ptr) = (dims.head_dim, SendPtr(out.as_mut_ptr()));
            crate::spin::par_for(out.len() / hd, &|idx| {
                let out_ptr = out_ptr;
                // SAFETY: task idx owns out[idx * hd..(idx + 1) * hd], inside `out`.
                let o = unsafe { std::slice::from_raw_parts_mut(out_ptr.0.add(idx * hd), hd) };
                SCORES.with(|sc| one(&mut sc.borrow_mut(), (idx, o)));
            });
        }
        return;
    }
    // One task per block of ROWS rows (all heads): the work stealing pool evens out
    // that later rows (which see more keys) take longer.
    out.par_chunks_mut(ROWS * qd).enumerate().for_each_init(Vec::new, |scores, (b, o)| {
        let ctx = Block { qkv, nqkv, keys, values, start, dims, i0: b * ROWS };
        #[cfg(target_arch = "x86_64")]
        if simd {
            // SAFETY: AVX2 and FMA were detected just above.
            unsafe { attend_block_avx2(&ctx, scores, o) };
            return;
        }
        attend_block::<false>(&ctx, scores, o);
    });
}

struct Block<'a> {
    qkv: &'a [f32],
    nqkv: usize,
    keys: &'a [f32],
    values: &'a [f32],
    start: usize,
    dims: Dims,
    i0: usize, // first row of this block
}

/// The same code compiled with AVX2 + FMA enabled: the 8-lane loops below become
/// single 256-bit instructions, and mul_add becomes one fused multiply-add.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn attend_block_avx2(ctx: &Block, scores: &mut Vec<f32>, out: &mut [f32]) {
    attend_block::<true>(ctx, scores, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn attend_head_avx2(ctx: &Block, h: usize, scores: &mut Vec<f32>, out: &mut [f32]) {
    attend_head::<true>(ctx, h, scores, out)
}

/// Attention of one query head h of row i0: out [hd].
#[inline(always)]
fn attend_head<const FMA: bool>(c: &Block, h: usize, scores: &mut Vec<f32>, out: &mut [f32]) {
    let Dims { heads, kv_heads, head_dim: hd, .. } = c.dims;
    let (kvh, kvd) = (h / (heads / kv_heads), kv_heads * hd);
    let q = &c.qkv[c.i0 * c.nqkv + h * hd..][..hd];
    let n = c.start + c.i0 + 1;
    let scale = 1.0 / (hd as f32).sqrt();
    scores.clear();
    let mut max = f32::NEG_INFINITY;
    for j in 0..n {
        let s = dot8::<FMA>(q, &c.keys[j * kvd + kvh * hd..][..hd]) * scale;
        max = max.max(s);
        scores.push(s);
    }
    let mut sum = 0f32;
    for s in scores.iter_mut() {
        *s = (*s - max).exp();
        sum += *s;
    }
    out.fill(0.0);
    for (j, &p) in scores.iter().enumerate() {
        let v = &c.values[j * kvd + kvh * hd..][..hd];
        for (o, &v) in out.iter_mut().zip(v) {
            *o = madd::<FMA>(p, v, *o);
        }
    }
    let inv = 1.0 / sum;
    out.iter_mut().for_each(|o| *o *= inv);
}

/// a * b + c; one instruction with FMA, otherwise two (mul_add without hardware
/// FMA would be a slow library call).
#[inline(always)]
fn madd<const FMA: bool>(a: f32, b: f32, c: f32) -> f32 {
    if FMA { a.mul_add(b, c) } else { a * b + c }
}

#[inline(always)]
pub(crate) fn dot8<const FMA: bool>(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    for (x, y) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
        for l in 0..8 {
            acc[l] = madd::<FMA>(x[l], y[l], acc[l]);
        }
    }
    let tail: f32 = a.chunks_exact(8).remainder().iter()
        .zip(b.chunks_exact(8).remainder()).map(|(x, y)| x * y).sum();
    acc.iter().sum::<f32>() + tail
}

/// Attention for rows i0..i0+ROWS (fewer at the end), every head; out: those rows of
/// the output, [rows, heads * hd].
#[inline(always)]
fn attend_block<const FMA: bool>(c: &Block, scores: &mut Vec<f32>, out: &mut [f32]) {
    let Dims { heads, kv_heads, head_dim: hd, .. } = c.dims;
    let (group, kvd, qd) = (heads / kv_heads, kv_heads * hd, heads * hd);
    let rows = out.len() / qd;
    let scale = 1.0 / (hd as f32).sqrt();
    let n_keys = |r: usize| c.start + c.i0 + r + 1;      // keys row r may see
    let n_max = n_keys(rows - 1);
    let nq = rows * group;                               // queries sharing one KV head
    scores.clear();
    scores.resize(nq * n_max, 0.0);
    out.fill(0.0);

    for kvh in 0..kv_heads {
        let q = |r: usize, g: usize| &c.qkv[(c.i0 + r) * c.nqkv + (kvh * group + g) * hd..][..hd];
        // 1. scores[(r, g), j] = q . k_j / sqrt(hd), reading each key once.
        for j in 0..n_max {
            let k = &c.keys[j * kvd + kvh * hd..][..hd];
            for r in (0..rows).filter(|&r| j < n_keys(r)) {
                for g in 0..group {
                    scores[(r * group + g) * n_max + j] = dot8::<FMA>(q(r, g), k) * scale;
                }
            }
        }
        // 2. softmax over each query's visible keys (store normalized weights).
        for r in 0..rows {
            let n = n_keys(r);
            for g in 0..group {
                let s = &mut scores[(r * group + g) * n_max..][..n];
                let max = s.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
                let mut sum = 0f32;
                for v in s.iter_mut() {
                    *v = (*v - max).exp();
                    sum += *v;
                }
                let inv = 1.0 / sum;
                s.iter_mut().for_each(|v| *v *= inv);
            }
        }
        // 3. out[(r, g)] = sum_j p[(r, g), j] * v_j, reading each value once.
        for j in 0..n_max {
            let v = &c.values[j * kvd + kvh * hd..][..hd];
            for r in (0..rows).filter(|&r| j < n_keys(r)) {
                for g in 0..group {
                    let p = scores[(r * group + g) * n_max + j];
                    let o = &mut out[r * qd + (kvh * group + g) * hd..][..hd];
                    for (o, &v) in o.iter_mut().zip(v) {
                        *o = madd::<FMA>(p, v, *o);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rand_vec(n: usize, seed: &mut u64) -> Vec<f32> {
        (0..n).map(|_| {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (*seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        }).collect()
    }

    /// Attention straight from the definition, in f64, one query at a time.
    fn reference(qkv: &[f32], nqkv: usize, keys: &[f32], values: &[f32], start: usize, t: usize,
                 d: Dims) -> Vec<f64> {
        let (hd, kvd, group) = (d.head_dim, d.kv_heads * d.head_dim, d.heads / d.kv_heads);
        let mut out = vec![0f64; t * d.heads * hd];
        for i in 0..t {
            for h in 0..d.heads {
                let kvh = h / group;
                let q = &qkv[i * nqkv + h * hd..][..hd];
                let s: Vec<f64> = (0..=start + i).map(|j| {
                    let k = &keys[j * kvd + kvh * hd..][..hd];
                    q.iter().zip(k).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() / (hd as f64).sqrt()
                }).collect();
                let max = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = s.iter().map(|v| (v - max).exp()).collect();
                let sum: f64 = e.iter().sum();
                for (j, p) in e.iter().enumerate() {
                    for x in 0..hd {
                        out[(i * d.heads + h) * hd + x] += p / sum * values[j * kvd + kvh * hd + x] as f64;
                    }
                }
            }
        }
        out
    }

    #[test]
    fn attention_matches_reference() {
        let mut seed = 7;
        // t not a multiple of ROWS (partial last block); hd = 12 has a dot-product tail;
        // start > 0 means earlier keys are already in the cache. t ≤ ROWS takes the
        // per-(row, head) decode path.
        for (heads, kv_heads, hd, start, t) in
            [(6, 2, 16, 5, 7), (4, 4, 12, 0, 9), (3, 1, 8, 0, 1), (8, 2, 12, 20, 1), (8, 2, 16, 20, 3),
             (16, 2, 64, 2000, 1)] {   // the last one: above SMALL_ATTENTION, parallel decode path
            let d = Dims { d: 0, heads, kv_heads, head_dim: hd, inter: 0, eps: 0.0 };
            let nqkv = (heads + 2 * kv_heads) * hd;
            let qkv = rand_vec(t * nqkv, &mut seed);
            let keys = rand_vec((start + t) * kv_heads * hd, &mut seed);
            let values = rand_vec((start + t) * kv_heads * hd, &mut seed);
            let mut out = vec![0f32; t * heads * hd];
            attention(&qkv, nqkv, &keys, &values, start, d, &mut out);
            let want = reference(&qkv, nqkv, &keys, &values, start, t, d);
            for (o, w) in out.iter().zip(&want) {
                assert!((*o as f64 - w).abs() < 1e-5, "heads={heads} kv={kv_heads} hd={hd}: {o} vs {w}");
            }
        }
    }
}
