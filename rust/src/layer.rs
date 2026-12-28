//! One whole transformer layer in Rust: prompt chunks (BUILD_LOG Step 35) and, since
//! Step 41, decode steps too, with int8 or packed GGUF (4/6/8-bit) weights.
//!
//! Why: with PyTorch doing the small ops between our matmuls, the cores idle
//! between kernel calls and clock down (Step 34b). Here one thread pool runs the
//! entire layer, so the cores stay busy and the small ops use all of them too.
//!
//! The math is exactly `Transformer._attention` + `_mlp` in ember/model/transformer.py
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
/// verify): the same math as the PyTorch path's. Same value as SMALL_M in ember/quant/linear.py.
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

/// Where keys and values live (Step 52): a pool of blocks, k and v each
/// [blocks, layers, block_size, kv_heads, head_dim]. Position p of a sequence is slot p % block_size
/// of block table[p / block_size]. One block holds every layer for its positions, so a sequence's
/// memory moves as whole blocks (sleep, Stage 10). A plain cache [layers, max_seq, kv_heads,
/// head_dim] is the same thing with one block of max_seq positions.
pub struct KvPool<'a> {
    pub k: &'a mut [f32],
    pub v: &'a mut [f32],
    pub block_size: usize,
}

/// One user's (sequence's) part of a batched call (Step 51): its `t` new rows, which sit together
/// in x after the previous users' rows, at positions start..start+t. Its keys and values are in
/// pools[pool], in the blocks its `table` lists (Step 52).
pub struct SeqCache<'a> {
    pub t: usize,
    pub start: usize,
    pub pool: usize,
    pub table: &'a [i32],
}

/// The block table of a plain cache: one block.
pub const ONE_BLOCK: [i32; 1] = [0];

/// Run one layer on t new tokens at positions start..start+t, updating the
/// residual stream x [t, d] in place and writing this layer's keys/values into
/// k_cache / v_cache [max_seq, kv_heads, head_dim]. cos/sin: [t, head_dim/2].
/// Returns an error (and changes nothing) if the shapes don't fit together.
#[allow(clippy::too_many_arguments)]
pub fn forward_layer(x: &mut [f32], t: usize, w: LayerWeights, dims: Dims,
                     k_cache: &mut [f32], v_cache: &mut [f32], start: usize,
                     cos: &[f32], sin: &[f32]) -> Result<(), String> {
    let block_size = k_cache.len() / (dims.kv_heads * dims.head_dim).max(1);
    forward_layers_batch(x, &[(w, dims)], vec![KvPool { k: k_cache, v: v_cache, block_size }],
                         &[SeqCache { t, start, pool: 0, table: &ONE_BLOCK }], cos, sin)
}

/// Every layer for t rows of one sequence in one call (Step 44c: one call per decode step instead of
/// one per layer), with a plain cache k_all/v_all [layers, max_seq, kv_heads, head_dim].
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn forward_layers(x: &mut [f32], t: usize, layers: &[(LayerWeights, Dims)],
                      k_all: &mut [f32], v_all: &mut [f32], start: usize,
                      cos: &[f32], sin: &[f32]) -> Result<(), String> {
    let block_size = k_all.len() / (layers.len() * layers[0].1.kv_heads * layers[0].1.head_dim).max(1);
    forward_layers_batch(x, layers, vec![KvPool { k: k_all, v: v_all, block_size }],
                         &[SeqCache { t, start, pool: 0, table: &ONE_BLOCK }], cos, sin)
}

/// Every layer for several sequences at once (Step 51). x [sum of t, d] holds their new rows,
/// sequence after sequence; cos/sin [sum of t, head_dim/2] each row's own position. The matmuls
/// run once on all rows (the weights are read once for every user); RoPE, the KV cache writes
/// and attention use each sequence's own positions and blocks (Step 52). Each pool must hold
/// layers.len() layers. Returns an error (and changes nothing) if anything doesn't fit, including
/// two sequences that would write the same slot.
pub fn forward_layers_batch(x: &mut [f32], layers: &[(LayerWeights, Dims)], mut pools: Vec<KvPool>,
                            seqs: &[SeqCache], cos: &[f32], sin: &[f32]) -> Result<(), String> {
    let n_layers = layers.len();
    if n_layers == 0 || seqs.is_empty() {
        return Err("need at least one layer and one sequence".into());
    }
    let t: usize = seqs.iter().map(|s| s.t).sum();
    let kvd = layers[0].1.kv_heads * layers[0].1.head_dim;
    for (w, dims) in layers {
        if dims.kv_heads * dims.head_dim != kvd {
            return Err("all layers must have the same KV width".into());
        }
        check(x.len(), t, w, *dims, cos.len(), sin.len())?;
    }
    let block_len = |p: &KvPool| n_layers * p.block_size * kvd;   // floats per block
    for p in &pools {
        if p.block_size == 0 || p.k.len() != p.v.len() || p.k.is_empty() || p.k.len() % block_len(p) != 0 {
            return Err("KV pools must be [blocks, layers, block_size, kv_heads, head_dim], k and v alike".into());
        }
    }
    let mut written = Vec::with_capacity(t);
    for s in seqs {
        let Some(p) = pools.get(s.pool) else { return Err("sequence names a pool that doesn't exist".into()) };
        let (bs, n_blocks) = (p.block_size, p.k.len() / block_len(p));
        let end = s.start + s.t;
        if s.t == 0 {
            return Err("every sequence needs at least one new token".into());
        }
        if s.table.len() * bs < end {
            return Err(format!("block table too short: {} blocks of {bs} for {end} positions", s.table.len()));
        }
        if s.table[..end.div_ceil(bs)].iter().any(|&b| b < 0 || b as usize >= n_blocks) {
            return Err(format!("block table names a block outside the pool (0..{n_blocks})"));
        }
        written.extend((s.start..end).map(|pos| (s.pool, s.table[pos / bs], pos % bs)));
    }
    written.sort_unstable();
    if written.windows(2).any(|w| w[0] == w[1]) {
        return Err("two sequences would write the same KV cache slot".into());
    }
    pool::get().install(|| {
        for (l, (w, dims)) in layers.iter().enumerate() {
            layer_body(x, t, w, *dims, &mut pools, seqs, l, n_layers, cos, sin);
        }
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn check(x_len: usize, t: usize, w: &LayerWeights, dims: Dims, cos_len: usize,
         sin_len: usize) -> Result<(), String> {
    let Dims { d, heads, kv_heads, head_dim: hd, inter, .. } = dims;
    let (qd, kvd) = (heads * hd, kv_heads * hd);
    let nqkv = qd + 2 * kvd;
    let lin_ok = |l: &Weight, n: usize, k: usize| l.n() == n && l.k() == k && l.consistent();
    let checks = [
        (x_len == t * d, "x must be [t, d]"),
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

/// Layer `layer` (of `n_layers` in the pools) on the t rows of all `seqs`; shapes already
/// checked; runs inside the rayon pool.
#[allow(clippy::too_many_arguments)]
fn layer_body(x: &mut [f32], t: usize, w: &LayerWeights, dims: Dims, pools: &mut [KvPool],
              seqs: &[SeqCache], layer: usize, n_layers: usize, cos: &[f32], sin: &[f32]) {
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

    // Save each sequence's new keys and values in its blocks. A plain copy: even a 256-row prompt
    // chunk is 2 x 256 x kvd floats, a few tens of microseconds, next to milliseconds of matmuls.
    let mut r0 = 0;
    for s in seqs {
        let p = &mut pools[s.pool];
        let bs = p.block_size;
        for i in 0..s.t {
            let pos = s.start + i;
            let at = ((s.table[pos / bs] as usize * n_layers + layer) * bs + pos % bs) * kvd;
            let row = &qkv[(r0 + i) * nqkv..(r0 + i + 1) * nqkv];
            p.k[at..at + kvd].copy_from_slice(&row[qd..qd + kvd]);
            p.v[at..at + kvd].copy_from_slice(&row[qd + kvd..]);
        }
        r0 += s.t;
    }
    clock.lap(2);

    let mut att = vec![0f32; t * qd];
    let mut r0 = 0;
    let parts: Vec<Part> = seqs.iter().map(|s| {
        let p = &pools[s.pool];
        let kv = KvView { k: p.k, v: p.v, table: s.table, bs: p.block_size, n_layers, layer, kvd };
        r0 += s.t;
        Part { r0: r0 - s.t, t: s.t, start: s.start, kv }
    }).collect();
    attention_parts(&qkv, nqkv, &parts, dims, &mut att);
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

/// out = x / rms(x) * weight, row by row (float32, like ember/model/transformer.py rms_norm).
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

/// Causal grouped-query attention for the t new rows of one sequence.
/// qkv: [t, nqkv] (q heads first); keys/values: [start + t, kv_heads, hd];
/// out: [t, heads * hd]. Query row i (position start + i) sees keys 0..=start+i.
#[cfg(test)]
fn attention(qkv: &[f32], nqkv: usize, keys: &[f32], values: &[f32], start: usize, dims: Dims,
             out: &mut [f32]) {
    let t = out.len() / (dims.heads * dims.head_dim);
    let kvd = dims.kv_heads * dims.head_dim;
    let kv = KvView { k: keys, v: values, table: &ONE_BLOCK, bs: keys.len() / kvd, n_layers: 1, layer: 0, kvd };
    attention_parts(qkv, nqkv, &[Part { r0: 0, t, start, kv }], dims, out);
}

/// One layer of one sequence's keys and values, read through its block table (Step 52).
#[derive(Clone, Copy)]
struct KvView<'a> {
    k: &'a [f32],      // the whole pool
    v: &'a [f32],
    table: &'a [i32],
    bs: usize,         // positions per block
    n_layers: usize,   // layers per block
    layer: usize,
    kvd: usize,        // kv_heads * head_dim
}

impl KvView<'_> {
    /// Where positions 0..n start in k and v (in floats), walking the table block by block, so
    /// there is no division per key and each block's positions are read contiguously.
    #[inline(always)]
    fn offsets(&self, n: usize) -> impl Iterator<Item = usize> + '_ {
        let (bs, kvd) = (self.bs, self.kvd);
        self.table[..n.div_ceil(bs)].iter().enumerate().flat_map(move |(b, &blk)| {
            let base = (blk as usize * self.n_layers + self.layer) * bs * kvd;
            (0..bs.min(n - b * bs)).map(move |o| base + o * kvd)
        })
    }
}

/// One sequence's rows in a batched attention call: rows r0..r0+t of qkv/out, at positions
/// start..start+t, seeing that sequence's keys/values (positions 0..start+t).
struct Part<'a> {
    r0: usize,
    t: usize,
    start: usize,
    kv: KvView<'a>,
}

/// Attention for several sequences' rows (Step 51); qkv: [rows, nqkv], out: [rows, heads * hd].
fn attention_parts(qkv: &[f32], nqkv: usize, parts: &[Part], dims: Dims, out: &mut [f32]) {
    let (heads, hd) = (dims.heads, dims.head_dim);
    let qd = heads * hd;
    #[cfg(target_arch = "x86_64")]
    let simd = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let simd = false;

    // Few rows (decode): a block of rows would be a single task, one core doing a whole sequence's
    // attention. Instead one task per (row, head), so every core helps (Step 41), and the rows of
    // *all* such sequences go into one job (Step 51), unless the whole job is so small that handing
    // out tasks costs more than it saves (Step 44: short contexts, e.g. 16 heads x 136 keys x 128 =
    // 280K multiply-adds per pass).
    let small: Vec<(&Part, usize)> = parts.iter().filter(|p| p.t <= ROWS)
        .flat_map(|p| (0..p.t).map(move |i| (p, i))).collect();
    if !small.is_empty() {
        let work: usize = small.iter().map(|(p, i)| heads * (p.start + i + 1) * hd).sum();
        let out_ptr = SendPtr(out.as_mut_ptr());
        let one = |scores: &mut Vec<f32>, task: usize| {
            let out_ptr = out_ptr;
            let ((p, i), h) = (small[task / heads], task % heads);
            let ctx = Block { qkv: &qkv[p.r0 * nqkv..(p.r0 + p.t) * nqkv], nqkv, kv: p.kv, start: p.start, dims,
                              i0: i };
            // SAFETY: task (row r0 + i, head h) owns out[(r0 + i) * qd + h * hd..][..hd], inside `out`
            // (rows of different parts and tasks never overlap).
            let o = unsafe { std::slice::from_raw_parts_mut(out_ptr.0.add((p.r0 + i) * qd + h * hd), hd) };
            #[cfg(target_arch = "x86_64")]
            if simd {
                // SAFETY: AVX2 and FMA were detected above.
                unsafe { attend_head_avx2(&ctx, h, scores, o) };
                return;
            }
            attend_head::<false>(&ctx, h, scores, o);
        };
        if work < SMALL_ATTENTION {
            let mut scores = Vec::new();
            (0..small.len() * heads).for_each(|task| one(&mut scores, task));
        } else {
            // on the spinning pool (Step 44b)
            crate::spin::par_for(small.len() * heads, &|task| SCORES.with(|sc| one(&mut sc.borrow_mut(), task)));
        }
    }

    // Many rows (prompt chunks): one task per block of ROWS rows (all heads); the work stealing
    // pool evens out that later rows (which see more keys) take longer.
    for p in parts.iter().filter(|p| p.t > ROWS) {
        let q = &qkv[p.r0 * nqkv..(p.r0 + p.t) * nqkv];
        let o = &mut out[p.r0 * qd..(p.r0 + p.t) * qd];
        o.par_chunks_mut(ROWS * qd).enumerate().for_each_init(Vec::new, |scores, (b, o)| {
            let ctx = Block { qkv: q, nqkv, kv: p.kv, start: p.start, dims, i0: b * ROWS };
            #[cfg(target_arch = "x86_64")]
            if simd {
                // SAFETY: AVX2 and FMA were detected above.
                unsafe { attend_block_avx2(&ctx, scores, o) };
                return;
            }
            attend_block::<false>(&ctx, scores, o);
        });
    }
}

struct Block<'a> {
    qkv: &'a [f32],
    nqkv: usize,
    kv: KvView<'a>,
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
    let kvh = h / (heads / kv_heads);
    let q = &c.qkv[c.i0 * c.nqkv + h * hd..][..hd];
    let n = c.start + c.i0 + 1;
    let scale = 1.0 / (hd as f32).sqrt();
    scores.clear();
    let mut max = f32::NEG_INFINITY;
    for at in c.kv.offsets(n) {
        let s = dot8::<FMA>(q, &c.kv.k[at + kvh * hd..][..hd]) * scale;
        max = max.max(s);
        scores.push(s);
    }
    let mut sum = 0f32;
    for s in scores.iter_mut() {
        *s = (*s - max).exp();
        sum += *s;
    }
    out.fill(0.0);
    for (at, &p) in c.kv.offsets(n).zip(scores.iter()) {
        let v = &c.kv.v[at + kvh * hd..][..hd];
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
    let (group, qd) = (heads / kv_heads, heads * hd);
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
        for (j, at) in c.kv.offsets(n_max).enumerate() {
            let k = &c.kv.k[at + kvh * hd..][..hd];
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
        for (j, at) in c.kv.offsets(n_max).enumerate() {
            let v = &c.kv.v[at + kvh * hd..][..hd];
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

    /// Step 51: attention for several sequences in one call, big enough for the parallel decode
    /// path, with a prompt chunk among them; each matches the reference on its own keys.
    #[test]
    fn attention_parts_match_reference() {
        let mut seed = 3;
        let d = Dims { d: 0, heads: 16, kv_heads: 2, head_dim: 64, inter: 0, eps: 0.0 };
        let (nqkv, kvd, qd) = ((16 + 4) * 64, 2 * 64, 16 * 64);
        let seqs = [(1500, 1), (700, 1), (40, 7), (1200, 3)];     // (start, t)
        let rows: usize = seqs.iter().map(|s| s.1).sum();
        let qkv = rand_vec(rows * nqkv, &mut seed);
        let kv: Vec<(Vec<f32>, Vec<f32>)> = seqs.iter()
            .map(|&(s, t)| (rand_vec((s + t) * kvd, &mut seed), rand_vec((s + t) * kvd, &mut seed))).collect();
        let mut r0 = 0;
        let parts: Vec<Part> = seqs.iter().zip(&kv).map(|(&(start, t), (k, v))| {
            r0 += t;
            let kv = KvView { k, v, table: &ONE_BLOCK, bs: start + t, n_layers: 1, layer: 0, kvd };
            Part { r0: r0 - t, t, start, kv }
        }).collect();
        let mut out = vec![0f32; rows * qd];
        attention_parts(&qkv, nqkv, &parts, d, &mut out);
        for p in &parts {
            let want = reference(&qkv[p.r0 * nqkv..], nqkv, p.kv.k, p.kv.v, p.start, p.t, d);
            for (o, w) in out[p.r0 * qd..(p.r0 + p.t) * qd].iter().zip(&want) {
                assert!((*o as f64 - w).abs() < 1e-5, "part at row {}: {o} vs {w}", p.r0);
            }
        }
    }

    /// A small random 2-layer model with int8 weights: (matrices, norms, bias, dims).
    type Mats = Vec<[(Vec<i8>, Vec<f32>, Vec<f32>); 4]>;
    fn tiny_model(seed: &mut u64) -> (Mats, Vec<Vec<f32>>, Vec<f32>, Dims) {
        let (d, heads, kv_heads, hd, inter) = (64, 4, 2, 16, 96);
        let int8 = |n: usize, k: usize, seed: &mut u64| {
            let q: Vec<i8> = rand_vec(n * k, seed).iter().map(|v| (v * 127.0) as i8).collect();
            let scale: Vec<f32> = rand_vec(n, seed).iter().map(|v| 0.01 + 0.01 * v.abs()).collect();
            (q, scale, vec![0f32; n * (k / 32)])
        };
        let mats = (0..2).map(|_| [
            int8((heads + 2 * kv_heads) * hd, d, seed), int8(d, heads * hd, seed),
            int8(2 * inter, d, seed), int8(d, inter, seed),
        ]).collect();
        let norms = (0..4).map(|_| rand_vec(d, seed)).collect();
        let bias = rand_vec((heads + 2 * kv_heads) * hd, seed);
        (mats, norms, bias, Dims { d, heads, kv_heads, head_dim: hd, inter, eps: 1e-6 })
    }

    fn tiny_layers<'a>(mats: &'a Mats, norms: &'a [Vec<f32>], bias: &'a [f32], dims: Dims)
                       -> Vec<(LayerWeights<'a>, Dims)> {
        fn w(m: &(Vec<i8>, Vec<f32>, Vec<f32>), n: usize, k: usize) -> Weight<'_> {
            Weight::Int8 { q: &m.0, scale: &m.1, wsum: &m.2, group: 32, n, k }
        }
        let Dims { d, heads, kv_heads, head_dim: hd, inter, .. } = dims;
        mats.iter().enumerate().map(|(l, m)| (LayerWeights {
            attn_norm: &norms[2 * l], wqkv: w(&m[0], (heads + 2 * kv_heads) * hd, d), bqkv: Some(bias),
            wo: w(&m[1], d, heads * hd), mlp_norm: &norms[2 * l + 1],
            w_gate_up: w(&m[2], 2 * inter, d), w_down: w(&m[3], d, inter),
        }, dims)).collect()
    }

    /// Step 52: sequences whose positions are scattered over random blocks of one shared pool
    /// (block size 4, so even short sequences span several blocks) give the same outputs and the
    /// same keys/values as plain caches. Bad tables are refused without changing anything.
    #[test]
    fn paged_matches_plain() {
        let mut seed = 5;
        let (mats, norms, bias, dims) = tiny_model(&mut seed);
        let layers = tiny_layers(&mats, &norms, &bias, dims);
        let (n_layers, kvd, bs, n_blocks) = (2, dims.kv_heads * dims.head_dim, 4, 24);
        let seqs = [(5, 1), (0, 6), (9, 2), (3, 1)];           // (start, t), as in the Step 51 test
        let rows: usize = seqs.iter().map(|s| s.1).sum();
        let x0 = rand_vec(rows * dims.d, &mut seed);
        let (cos, sin) = (rand_vec(rows * dims.head_dim / 2, &mut seed), rand_vec(rows * dims.head_dim / 2, &mut seed));

        // Plain caches of 12 positions with random earlier keys/values.
        let max_seq = 12;
        let mut plain: Vec<(Vec<f32>, Vec<f32>)> = seqs.iter().map(|_| {
            (rand_vec(n_layers * max_seq * kvd, &mut seed), rand_vec(n_layers * max_seq * kvd, &mut seed))
        }).collect();
        // The same contents in a shared pool: each sequence gets 3 blocks, in a scrambled order.
        let mut order: Vec<i32> = (0..n_blocks as i32).collect();
        for i in (1..order.len()).rev() {
            let j = (rand_vec(1, &mut seed)[0].abs() * (i + 1) as f32) as usize % (i + 1);
            order.swap(i, j);
        }
        let tables: Vec<Vec<i32>> = (0..seqs.len()).map(|i| order[3 * i..3 * i + 3].to_vec()).collect();
        let block_len = n_layers * bs * kvd;
        let mut pk = rand_vec(n_blocks * block_len, &mut seed);   // unused blocks hold garbage
        let mut pv = rand_vec(n_blocks * block_len, &mut seed);
        let slot = |table: &[i32], l: usize, pos: usize| ((table[pos / bs] as usize * n_layers + l) * bs + pos % bs) * kvd;
        for (i, (k, v)) in plain.iter().enumerate() {
            for l in 0..n_layers {
                for pos in 0..max_seq {
                    let (from, to) = ((l * max_seq + pos) * kvd, slot(&tables[i], l, pos));
                    pk[to..to + kvd].copy_from_slice(&k[from..from + kvd]);
                    pv[to..to + kvd].copy_from_slice(&v[from..from + kvd]);
                }
            }
        }

        let mut x_plain = x0.clone();
        let pools = plain.iter_mut().map(|(k, v)| KvPool { k, v, block_size: max_seq }).collect();
        let batch: Vec<SeqCache> = seqs.iter().enumerate()
            .map(|(i, &(start, t))| SeqCache { t, start, pool: i, table: &ONE_BLOCK }).collect();
        forward_layers_batch(&mut x_plain, &layers, pools, &batch, &cos, &sin).unwrap();

        let mut x_paged = x0.clone();
        let paged: Vec<SeqCache> = seqs.iter().zip(&tables)
            .map(|(&(start, t), table)| SeqCache { t, start, pool: 0, table }).collect();
        fn pool<'a>(k: &'a mut [f32], v: &'a mut [f32], block_size: usize) -> Vec<KvPool<'a>> {
            vec![KvPool { k, v, block_size }]
        }
        forward_layers_batch(&mut x_paged, &layers, pool(&mut pk, &mut pv, bs), &paged, &cos, &sin).unwrap();
        // Same block size, same order of additions: the results are bit-identical.
        assert_eq!(x_plain, x_paged, "outputs differ");
        for (i, (k, v)) in plain.iter().enumerate() {
            for l in 0..n_layers {
                for pos in 0..max_seq {
                    let (a, b) = ((l * max_seq + pos) * kvd, slot(&tables[i], l, pos));
                    assert_eq!(k[a..a + kvd], pk[b..b + kvd], "seq {i} layer {l} pos {pos}: keys differ");
                    assert_eq!(v[a..a + kvd], pv[b..b + kvd], "seq {i} layer {l} pos {pos}: values differ");
                }
            }
        }

        // Refused, and nothing written: two sequences writing one slot; a block outside the pool;
        // a table too short for the positions.
        let before = (pk.clone(), x_paged.clone());
        let clash = [SeqCache { t: 1, start: 5, pool: 0, table: &tables[0] },
                     SeqCache { t: 1, start: 5, pool: 0, table: &tables[0] }];
        let outside: [i32; 3] = [0, 1, n_blocks as i32];
        let bad: [&[SeqCache]; 3] = [&clash, &[SeqCache { t: 1, start: 9, pool: 0, table: &outside }],
                                    &[SeqCache { t: 1, start: 12, pool: 0, table: &tables[0] }]];
        for (b, seqs) in bad.iter().enumerate() {
            let rows: usize = seqs.iter().map(|s| s.t).sum();
            let mut x = x_paged[..rows * dims.d].to_vec();
            let half = dims.head_dim / 2;
            let err = forward_layers_batch(&mut x, &layers, pool(&mut pk, &mut pv, bs), seqs, &cos[..rows * half],
                                           &sin[..rows * half]);
            assert!(err.is_err(), "bad case {b} was accepted");
        }
        assert!(pk == before.0 && x_paged == before.1, "a refused call changed something");
    }

    /// Step 51: several sequences in one call (different positions, a prompt chunk among decode
    /// rows) give the same outputs and caches as running each sequence alone.
    #[test]
    fn batch_matches_one_at_a_time() {
        let mut seed = 11;
        let (mats, norms, bias, dims) = tiny_model(&mut seed);
        let layers = tiny_layers(&mats, &norms, &bias, dims);
        let Dims { d, kv_heads, head_dim: hd, .. } = dims;
        let (n_layers, max_seq) = (2, 16);

        // (start, t): decode rows, a 6-row prompt chunk (> ROWS: the block path), a 2-row step
        let seqs = [(5, 1), (0, 6), (9, 2), (3, 1)];
        let rows: usize = seqs.iter().map(|s| s.1).sum();
        let x0 = rand_vec(rows * d, &mut seed);
        let (cos, sin) = (rand_vec(rows * hd / 2, &mut seed), rand_vec(rows * hd / 2, &mut seed));
        let cache_len = n_layers * max_seq * kv_heads * hd;
        let caches: Vec<(Vec<f32>, Vec<f32>)> =
            seqs.iter().map(|_| (rand_vec(cache_len, &mut seed), rand_vec(cache_len, &mut seed))).collect();

        // all together
        let mut x = x0.clone();
        let mut together = caches.clone();
        let pools = together.iter_mut().map(|(k, v)| KvPool { k, v, block_size: max_seq }).collect();
        let batch: Vec<SeqCache> = seqs.iter().enumerate()
            .map(|(i, &(start, t))| SeqCache { t, start, pool: i, table: &ONE_BLOCK }).collect();
        forward_layers_batch(&mut x, &layers, pools, &batch, &cos, &sin).unwrap();

        // one at a time
        let (mut r0, half) = (0, hd / 2);
        for (i, &(start, t)) in seqs.iter().enumerate() {
            let mut xi = x0[r0 * d..(r0 + t) * d].to_vec();
            let (mut k, mut v) = caches[i].clone();
            forward_layers(&mut xi, t, &layers, &mut k, &mut v, start,
                           &cos[r0 * half..(r0 + t) * half], &sin[r0 * half..(r0 + t) * half]).unwrap();
            for (a, b) in x[r0 * d..(r0 + t) * d].iter().zip(&xi) {
                assert!((a - b).abs() <= 1e-5 * (1.0 + b.abs()), "seq {i}: x {a} vs {b}");
            }
            for (a, b) in together[i].0.iter().zip(&k).chain(together[i].1.iter().zip(&v)) {
                assert!((a - b).abs() <= 1e-5 * (1.0 + b.abs()), "seq {i}: cache {a} vs {b}");
            }
            r0 += t;
        }
    }
}
