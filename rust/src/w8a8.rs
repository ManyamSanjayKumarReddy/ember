//! W8A8 prefill kernel: int8 weights AND int8 activations, using AVX-VNNI
//! (BUILD_LOG Step 33).
//!
//! ```text
//! out[m, n] = wscale[n] * sum_g sx[m, g] * sum_{k in group g} xq[m, k] * q[n, k]
//! ```
//!
//! - Weights: int8, one scale per row (the same `q`, `scale` as W8A16).
//! - Activations: rounded to int8 on the fly, one scale per `group` consecutive
//!   values of a row (Step 33a: per-row scales cost +3.5% perplexity because of
//!   outlier channels; per-128 scales cost +0.5%).
//! - `vpdpbusd` (AVX-VNNI) multiplies 32 unsigned bytes by 32 signed bytes and
//!   adds each group of 4 products into one of 8 int32 lanes: 32 multiply-adds
//!   per instruction, exactly, with no overflow (int32 holds the sums).
//!   It wants one *unsigned* operand, so activations are stored as xq + 128
//!   (1..=255). That adds 128 * sum(q) per group, which we subtract at the end
//!   using per-group weight sums computed once when the weights are loaded.

use rayon::prelude::*;

use crate::pool;

/// Input rows per microkernel call.
pub const MR: usize = 5;
/// Weight rows per microkernel call. MR * NR = 10 independent accumulators:
/// vpdpbusd takes ~5 cycles to produce a result and 2 can start per cycle, so
/// ~10 must be in flight to keep the unit busy.
pub const NR: usize = 2;
/// Weight rows per task handed to the thread pool (16 rows x 1536 = 24 KB:
/// stays in the core's L1/L2 cache while all input rows go past it).
pub const ROWS_PER_TASK: usize = 16;

/// Activations rounded to int8, stored +128 as u8, with their group scales.
pub struct QuantizedActs {
    pub xu8: Vec<u8>,    // [m, k]
    pub scale: Vec<f32>, // [m, k / group]
    pub m: usize,
    pub k: usize,
    pub group: usize,
}

impl QuantizedActs {
    pub fn groups(&self) -> usize {
        self.k / self.group
    }
}

/// Round each group of `group` values of each row to int8 with its own scale
/// max|x| / 127. (Rounds half to even, like torch.round, so the Python
/// simulation in experiments/w8a8_accuracy.py gives identical numbers.)
pub fn quantize_acts(x: &[f32], m: usize, k: usize, group: usize) -> QuantizedActs {
    assert!(group > 0 && group % 32 == 0, "group must be a multiple of 32");
    assert!(k % group == 0, "k must be a multiple of the group size");
    assert_eq!(x.len(), m * k, "x must be [m, k]");
    let groups = k / group;
    let mut xu8 = vec![0u8; m * k];
    let mut scale = vec![0f32; m * groups];
    pool::get().install(|| {
        xu8.par_chunks_mut(k).zip(scale.par_chunks_mut(groups)).enumerate().for_each(
            |(i, (row_q, row_s))| {
                let row = &x[i * k..(i + 1) * k];
                for g in 0..groups {
                    let xs = &row[g * group..(g + 1) * group];
                    let amax = xs.iter().fold(0f32, |a, &v| a.max(v.abs()));
                    let s = amax.max(1e-8) / 127.0;
                    row_s[g] = s;
                    for (o, &v) in row_q[g * group..(g + 1) * group].iter_mut().zip(xs) {
                        *o = ((v / s).round_ties_even().clamp(-127.0, 127.0) as i32 + 128) as u8;
                    }
                }
            },
        );
    });
    QuantizedActs { xu8, scale, m, k, group }
}

/// sum of each group of each weight row, [n, k / group] (exact small integers,
/// stored as f32). Computed once per weight matrix.
pub fn weight_group_sums(q: &[i8], n: usize, k: usize, group: usize) -> Vec<f32> {
    assert!(k % group == 0 && q.len() == n * k);
    q.chunks(group).map(|g| g.iter().map(|&v| v as i32).sum::<i32>() as f32).collect()
}

pub fn has_avx_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avxvnni") && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
mod vnni {
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2,fma,avxvnni")]
    fn hsum(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s = _mm_hadd_ps(s, s);
        let s = _mm_hadd_ps(s, s);
        _mm_cvtss_f32(s)
    }

    /// Raw sums for an R x C block: out[i][j] = sum_g sx[i][g] * sum_k xu8[i][k] * w[j][k]
    /// (still including the +128 offset). Generic over the block size so the
    /// compiler unrolls the loops and keeps every accumulator in a register.
    ///
    /// Safety: AVX2 + FMA + AVX-VNNI available; each x[i] and w[j] points to
    /// groups * group bytes; each sx[i] to `groups` floats; group % 32 == 0.
    #[inline]
    #[target_feature(enable = "avx2,fma,avxvnni")]
    pub unsafe fn block<const R: usize, const C: usize>(
        x: [*const u8; R], w: [*const i8; C], sx: [*const f32; R], groups: usize, group: usize,
    ) -> [[f32; C]; R] {
        let mut facc = [[_mm256_setzero_ps(); C]; R];
        for g in 0..groups {
            let mut iacc = [[_mm256_setzero_si256(); C]; R];
            let mut off = g * group;
            let end = off + group;
            while off < end {
                // SAFETY: off + 32 <= groups * group, within every row (caller's contract).
                unsafe {
                    let wv: [__m256i; C] =
                        std::array::from_fn(|j| _mm256_loadu_si256(w[j].add(off) as *const __m256i));
                    for i in 0..R {
                        let xv = _mm256_loadu_si256(x[i].add(off) as *const __m256i);
                        for j in 0..C {
                            iacc[i][j] = _mm256_dpbusd_avx_epi32(iacc[i][j], xv, wv[j]);
                        }
                    }
                }
                off += 32;
            }
            // End of group: integer sums -> float, times this group's activation scale.
            for i in 0..R {
                // SAFETY: g < groups.
                let s = _mm256_set1_ps(unsafe { *sx[i].add(g) });
                for j in 0..C {
                    facc[i][j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc[i][j]), s, facc[i][j]);
                }
            }
        }
        let mut out = [[0f32; C]; R];
        for i in 0..R {
            for j in 0..C {
                out[i][j] = hsum(facc[i][j]);
            }
        }
        out
    }
}

/// The same raw block sums in plain Rust (reference for tests; fallback).
fn block_scalar(a: &QuantizedActs, q: &[i8], i: usize, r: usize) -> f32 {
    let (k, group) = (a.k, a.group);
    (0..a.groups())
        .map(|g| {
            let s: i32 = (g * group..(g + 1) * group)
                .map(|kk| a.xu8[i * k + kk] as i32 * q[r * k + kk] as i32)
                .sum();
            a.scale[i * a.groups() + g] * s as f32
        })
        .sum()
}

/// Raw pointer that may be shared between threads. Used to let tasks write
/// their own (disjoint) columns of the output directly.
#[derive(Clone, Copy)]
struct SharedOut(*mut f32);
unsafe impl Send for SharedOut {}
unsafe impl Sync for SharedOut {}

/// out[m, n] (row-major) for quantized activations `a` and weights q [n, k].
pub fn w8a8_linear(a: &QuantizedActs, q: &[i8], wscale: &[f32], wsum: &[f32], n: usize,
                   out: &mut [f32]) {
    let (m, k, groups) = (a.m, a.k, a.groups());
    assert_eq!(q.len(), n * k, "q must be [n, k]");
    assert_eq!(wscale.len(), n, "wscale must be [n]");
    assert_eq!(wsum.len(), n * groups, "wsum must be [n, k / group]");
    assert_eq!(out.len(), m * n, "out must be [m, n]");
    let use_simd = has_avx_vnni();
    let out_ptr = SharedOut(out.as_mut_ptr());

    // Final value from raw sums: remove the +128 offset, apply the weight scale.
    let finish = |raw: f32, i: usize, r: usize| -> f32 {
        let offset: f32 = (0..groups).map(|g| a.scale[i * groups + g] * wsum[r * groups + g]).sum();
        wscale[r] * (raw - 128.0 * offset)
    };

    pool::get().install(|| {
        (0..n.div_ceil(ROWS_PER_TASK)).into_par_iter().for_each(|t| {
            let out_ptr = out_ptr; // move the Copy wrapper (not just its field) into the closure
            let (r0, r1) = (t * ROWS_PER_TASK, ((t + 1) * ROWS_PER_TASK).min(n));
            let mut i = 0;
            while i < m {
                let rm = MR.min(m - i);
                let mut r = r0;
                while r < r1 {
                    let rn = NR.min(r1 - r);
                    raw_block(a, q, i, r, rm, rn, use_simd, |di, dj, raw| {
                        // SAFETY: (i + di) < m and (r + dj) < n, so the index is in bounds;
                        // only this task writes columns r0..r1, so no two threads write
                        // the same element.
                        unsafe { *out_ptr.0.add((i + di) * n + r + dj) = finish(raw, i + di, r + dj) };
                    });
                    r += rn;
                }
                i += rm;
            }
        });
    });
}

/// Raw sums of the rm x rn block at (input row i, weight row r), handed to
/// `emit(di, dj, value)` (no heap allocation: this runs thousands of times per call).
#[allow(clippy::too_many_arguments)]
fn raw_block(a: &QuantizedActs, q: &[i8], i: usize, r: usize, rm: usize, rn: usize,
             use_simd: bool, mut emit: impl FnMut(usize, usize, f32)) {
    #[cfg(target_arch = "x86_64")]
    if use_simd {
        let (k, groups, group) = (a.k, a.groups(), a.group);
        macro_rules! go {
            ($R:literal, $C:literal) => {{
                let x: [*const u8; $R] = std::array::from_fn(|di| a.xu8[(i + di) * k..].as_ptr());
                let w: [*const i8; $C] = std::array::from_fn(|dj| q[(r + dj) * k..].as_ptr());
                let sx: [*const f32; $R] = std::array::from_fn(|di| a.scale[(i + di) * groups..].as_ptr());
                // SAFETY: VNNI checked by the caller (use_simd); every row pointer has k =
                // groups * group valid elements; group % 32 == 0 (checked in quantize_acts).
                let o = unsafe { vnni::block::<$R, $C>(x, w, sx, groups, group) };
                for di in 0..$R {
                    for dj in 0..$C {
                        emit(di, dj, o[di][dj]);
                    }
                }
            }};
        }
        match (rm, rn) {
            (5, 2) => go!(5, 2), (4, 2) => go!(4, 2), (3, 2) => go!(3, 2),
            (2, 2) => go!(2, 2), (1, 2) => go!(1, 2), (5, 1) => go!(5, 1),
            (4, 1) => go!(4, 1), (3, 1) => go!(3, 1), (2, 1) => go!(2, 1),
            (1, 1) => go!(1, 1),
            _ => unreachable!("block sizes are at most MR x NR"),
        }
        return;
    }
    for di in 0..rm {
        for dj in 0..rn {
            emit(di, dj, block_scalar(a, q, i + di, r + dj));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
        fn f32(&mut self) -> f32 { self.next() as f32 / u32::MAX as f32 * 2.0 - 1.0 }
        fn i8(&mut self) -> i8 { (self.next() % 255) as i32 as i8 }
    }

    /// Straightforward definition: dequantize both sides and multiply in f64.
    fn reference(a: &QuantizedActs, q: &[i8], ws: &[f32], n: usize) -> Vec<f64> {
        let (m, k, g) = (a.m, a.k, a.group);
        let mut out = vec![0f64; m * n];
        for i in 0..m {
            for r in 0..n {
                let mut s = 0f64;
                for kk in 0..k {
                    let xq = a.xu8[i * k + kk] as i32 - 128;
                    s += a.scale[i * (k / g) + kk / g] as f64 * xq as f64 * q[r * k + kk] as f64;
                }
                out[i * n + r] = s * ws[r] as f64;
            }
        }
        out
    }

    #[test]
    fn quantize_round_trip_error_is_within_half_a_step() {
        let mut g = Lcg(3);
        let (m, k, group) = (3, 256, 128);
        let x: Vec<f32> = (0..m * k).map(|i| g.f32() * if i % 97 == 0 { 50.0 } else { 1.0 }).collect();
        let a = quantize_acts(&x, m, k, group);
        for i in 0..m {
            for kk in 0..k {
                let s = a.scale[i * (k / group) + kk / group];
                let back = (a.xu8[i * k + kk] as i32 - 128) as f32 * s;
                assert!((back - x[i * k + kk]).abs() <= 0.5 * s * 1.0001);
            }
        }
    }

    #[test]
    fn w8a8_matches_reference_for_all_block_shapes() {
        let mut g = Lcg(4);
        // m, n chosen to exercise every remainder of MR = 5 and NR = 2, and partial tasks.
        for (m, n, k, group) in [(1, 1, 32, 32), (7, 3, 64, 32), (13, 37, 256, 128), (5, 16, 384, 128)] {
            let x: Vec<f32> = (0..m * k).map(|_| g.f32()).collect();
            let q: Vec<i8> = (0..n * k).map(|_| g.i8()).collect();
            let ws: Vec<f32> = (0..n).map(|_| g.f32().abs() / 127.0 + 1e-3).collect();
            let a = quantize_acts(&x, m, k, group);
            let wsum = weight_group_sums(&q, n, k, group);
            let mut out = vec![0f32; m * n];
            w8a8_linear(&a, &q, &ws, &wsum, n, &mut out);
            let want = reference(&a, &q, &ws, n);
            let scale = want.iter().fold(0f64, |s, v| s.max(v.abs()));
            for (o, w) in out.iter().zip(&want) {
                assert!((*o as f64 - w).abs() <= 1e-5 * scale, "m={m} n={n} k={k}: {o} vs {w}");
            }
        }
    }
}
