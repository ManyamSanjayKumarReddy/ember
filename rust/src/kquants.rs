//! llama.cpp weight formats, kept packed in memory and unpacked on the fly
//! (BUILD_LOG Stage 8, Step 40).
//!
//! A weight row is a sequence of blocks (32 or 256 weights each). To multiply,
//! we unpack one block into a small float buffer (it stays in the L1 cache),
//! then take its dot product with every input row. Memory traffic is the
//! packed bytes only: 4.5 bits per weight for Q4_K instead of 32 for float32.
//!
//! The unpacking does its float operations in the same order as
//! ember/loading/ggml_quants.py (itself bit-identical to llama.cpp), so the two agree
//! bit for bit; the tests check that.

use rayon::prelude::*;

use crate::layer::dot8;
use crate::pool;

/// The formats implemented here, by their ggml type id.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Q8_0,
    Q4K,
    Q6K,
    /// Q4_K repacked at load time, 8 rows interleaved (x8.rs, Step 49). Not a ggml format: our own
    /// id `Q4K_X8_ID`. Same bytes per row as Q4_K, but rows are stored in groups of 8, so the
    /// per-row code here never sees it: `linear_q8` and `dequantize` hand it to x8.rs.
    Q4Kx8,
}

/// Type id for `Format::Q4Kx8` (outside ggml's range, so it can't clash with a real file's).
pub const Q4K_X8_ID: u32 = 1012;

impl Format {
    pub fn from_ggml(type_id: u32) -> Option<Format> {
        match type_id {
            8 => Some(Format::Q8_0),
            12 => Some(Format::Q4K),
            14 => Some(Format::Q6K),
            Q4K_X8_ID => Some(Format::Q4Kx8),
            _ => None,
        }
    }
    /// Weights per block.
    pub fn block(self) -> usize {
        match self {
            Format::Q8_0 => 32,
            Format::Q4K | Format::Q6K | Format::Q4Kx8 => 256,
        }
    }
    /// Bytes per block.
    pub fn nbytes(self) -> usize {
        match self {
            Format::Q8_0 => 34,
            Format::Q4K | Format::Q4Kx8 => 144,
            Format::Q6K => 210,
        }
    }
    pub fn row_bytes(self, k: usize) -> usize {
        k / self.block() * self.nbytes()
    }
}

/// IEEE half precision (as stored in the files) -> f32, exactly.
#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign // +-0
        } else {
            // subnormal: shift the mantissa up until its leading 1 is in the implicit-bit place
            let (mut e, mut m) = (113u32, man);
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (man << 13) // inf / NaN
    } else {
        sign | ((exp + 112) << 23) | (man << 13) // re-bias the exponent: 127 - 15 = 112
    };
    f32::from_bits(bits)
}

#[inline(always)]
fn f16_at(b: &[u8], i: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[i], b[i + 1]]))
}

/// Unpack one block (`fmt.nbytes()` bytes) into `out[..fmt.block()]`.
#[inline(always)]
pub fn dequant_block(fmt: Format, b: &[u8], out: &mut [f32]) {
    match fmt {
        Format::Q4Kx8 => unreachable!("interleaved Q4_K is handled in x8.rs"),
        Format::Q8_0 => {
            // d (f16) | 32 x int8:  w = d * q
            let d = f16_at(b, 0);
            for (o, &q) in out[..32].iter_mut().zip(&b[2..34]) {
                *o = d * (q as i8) as f32;
            }
        }
        Format::Q4K => {
            // d | dmin | 12 bytes: 8 six-bit scales and mins | 128 bytes of nibbles.
            // Chunk c (32 bytes) holds sub-block 2c in its low nibbles, 2c+1 in its high ones.
            // w = (d * scale_j) * q - (dmin * min_j)
            let (d, dmin) = (f16_at(b, 0), f16_at(b, 2));
            let s = &b[4..16];
            for c in 0..4 {
                let qs = &b[16 + 32 * c..16 + 32 * c + 32];
                for half in 0..2 {
                    let j = 2 * c + half;
                    let (sc, mn) = if j < 4 {
                        (s[j] & 63, s[j + 4] & 63)
                    } else {
                        ((s[j + 4] & 0x0f) | ((s[j - 4] >> 6) << 4), (s[j + 4] >> 4) | ((s[j] >> 6) << 4))
                    };
                    let (ds, ms) = (d * sc as f32, dmin * mn as f32);
                    let o = &mut out[32 * j..32 * j + 32];
                    for (o, &q) in o.iter_mut().zip(qs) {
                        let q = if half == 0 { q & 0x0f } else { q >> 4 };
                        *o = ds * q as f32 - ms;
                    }
                }
            }
        }
        Format::Q6K => {
            // ql (128: low 4 bits) | qh (64: high 2 bits) | 16 x int8 scales | d.
            // Half h, l in 0..32: weights l, l+32, l+64, l+96 of the half come from
            // ql[64h+l] low, ql[64h+l+32] low, ql[64h+l] high, ql[64h+l+32] high,
            // with qh[32h+l] bits 0-1, 2-3, 4-5, 6-7 on top. w = (d * scale) * (q - 32)
            let d = f16_at(b, 208);
            let (ql, qh, sc) = (&b[0..128], &b[128..192], &b[192..208]);
            for h in 0..2 {
                for g in 0..4 {
                    let base = 128 * h + 32 * g;
                    for l in 0..32 {
                        let lowb = ql[64 * h + l + 32 * (g & 1)];
                        let low = if g < 2 { lowb & 0x0f } else { lowb >> 4 };
                        let top = (qh[32 * h + l] >> (2 * g)) & 3;
                        let q = (low | (top << 4)) as i32 - 32;
                        let scale = d * (sc[(base + l) / 16] as i8) as f32;
                        out[base + l] = scale * q as f32;
                    }
                }
            }
        }
    }
}

/// Unpack whole rows: w [n, row_bytes] -> out [n, k].
pub fn dequantize(w: &[u8], fmt: Format, n: usize, k: usize, out: &mut [f32]) {
    assert_eq!(w.len(), n * fmt.row_bytes(k));
    assert_eq!(out.len(), n * k);
    if fmt == Format::Q4Kx8 {
        crate::x8::dequantize(w, n, k, out);
        return;
    }
    let (bl, nb) = (fmt.block(), fmt.nbytes());
    pool::get().install(|| {
        out.par_chunks_mut(k).zip(w.par_chunks(fmt.row_bytes(k))).for_each(|(o, row)| {
            for (ob, bb) in o.chunks_mut(bl).zip(row.chunks(nb)) {
                dequant_block(fmt, bb, ob);
            }
        });
    });
}

/// Weight rows per task.
const ROWS_PER_TASK: usize = 8;

/// out[m, n] = x[m, k] . W[n, k]^T, with W stored in `fmt` (rows of packed blocks).
pub fn quant_linear(x: &[f32], m: usize, w: &[u8], fmt: Format, n: usize, k: usize, out: &mut [f32]) {
    assert!(fmt != Format::Q4Kx8, "the float kernel reads rows one by one: not for interleaved weights");
    assert!(k % fmt.block() == 0, "k must be a multiple of the block size");
    assert_eq!(x.len(), m * k, "x must be [m, k]");
    assert_eq!(w.len(), n * fmt.row_bytes(k), "w must be [n, row_bytes]");
    assert_eq!(out.len(), m * n, "out must be [m, n]");
    #[cfg(target_arch = "x86_64")]
    let simd = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let simd = false;

    // Each task computes whole weight rows for all m inputs: out_t [n, m]. For m = 1 that
    // is already `out`; otherwise transpose at the end (cheap next to the matmul).
    let mut out_t = if m == 1 { Vec::new() } else { vec![0f32; n * m] };
    let target: &mut [f32] = if m == 1 { out } else { &mut out_t };
    pool::get().install(|| {
        target.par_chunks_mut(ROWS_PER_TASK * m).enumerate().for_each(|(t, o)| {
            let r0 = t * ROWS_PER_TASK;
            #[cfg(target_arch = "x86_64")]
            if simd {
                // SAFETY: AVX2 and FMA detected above.
                unsafe { rows_avx2(x, m, w, fmt, k, r0, o) };
                return;
            }
            rows::<false>(x, m, w, fmt, k, r0, o);
        });
    });
    if m > 1 {
        for (r, row) in out_t.chunks(m).enumerate() {
            for (i, &v) in row.iter().enumerate() {
                out[i * n + r] = v;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rows_avx2(x: &[f32], m: usize, w: &[u8], fmt: Format, k: usize, r0: usize, o: &mut [f32]) {
    rows::<true>(x, m, w, fmt, k, r0, o)
}

/// Weight rows r0.. (o.len() / m of them): o[(r - r0) * m + i] = x_i . W_r
#[inline(always)]
fn rows<const FMA: bool>(x: &[f32], m: usize, w: &[u8], fmt: Format, k: usize, r0: usize, o: &mut [f32]) {
    let (bl, nb, rb) = (fmt.block(), fmt.nbytes(), fmt.row_bytes(k));
    let mut buf = [0f32; 256];
    for (dr, acc) in o.chunks_mut(m).enumerate() {
        let row = &w[(r0 + dr) * rb..][..rb];
        acc.fill(0.0);
        for (blk, bb) in row.chunks_exact(nb).enumerate() {
            dequant_block(fmt, bb, &mut buf);
            for (i, a) in acc.iter_mut().enumerate() {
                *a += dot8::<FMA>(&buf[..bl], &x[i * k + blk * bl..][..bl]);
            }
        }
    }
}

// ===================================================================================
// Step 40b: integer dot products (W4A8 with AVX-VNNI), like llama.cpp.
// The input rows are rounded to int8 once (one scale per 32 values); weights are
// never converted to floats: unpacked to bytes and multiplied with vpdpbusd.
// ===================================================================================

/// Input rows rounded to int8, one scale per 32 values, plus per-16-value sums of the
/// *rounded* inputs (for the formats' offset terms: Q4_K's minimums, Q6_K's "-32").
/// Rounded, not exact: then the offset term's rounding error cancels the main term's, and
/// what's left is sum_l w_l * (x_rounded_l - x_l), proportional to the real weights
/// (Step 40c: exact sums cost +1.3% perplexity instead of ~+0.3%).
pub struct Acts8 {
    pub q: Vec<i8>,       // [m, k]
    pub scale: Vec<f32>,  // [m, k / 32]
    pub sum16: Vec<f32>,  // [m, k / 16]
    pub sum32: Vec<f32>,  // [m, k / 32]: Q4_K's offset term in the lean decode kernel (Step 44)
    pub m: usize,
    pub k: usize,
}

/// Round input rows to int8 with one scale per 32 values. (One scale per 128 values was tried
/// for prompts: +0.4% perplexity for only 1.1-1.17x faster prompts; BUILD_LOG Step 42b.)
pub fn quantize_acts32(x: &[f32], m: usize, k: usize) -> Acts8 {
    assert!(k % 32 == 0 && x.len() == m * k);
    let mut a = Acts8 { q: vec![0; m * k], scale: vec![0.0; m * k / 32], sum16: vec![0.0; m * k / 16],
                        sum32: vec![0.0; m * k / 32], m, k };
    let row = |(i, (((q, scale), sum16), sum32)): (usize, (((&mut [i8], &mut [f32]), &mut [f32]), &mut [f32]))| {
        let xr = &x[i * k..][..k];
        for g in 0..k / 32 {
            let xg = &xr[32 * g..][..32];
            let s = xg.iter().fold(0f32, |a, &v| a.max(v.abs())) / 127.0;
            if s > 0.0 {
                for (q, &v) in q[32 * g..][..32].iter_mut().zip(xg) {
                    *q = (v / s).round_ties_even().clamp(-127.0, 127.0) as i8;
                }
            }
            scale[g] = s;
        }
        for (h, sum) in sum16.iter_mut().enumerate() {
            let qsum: i32 = q[16 * h..][..16].iter().map(|&q| q as i32).sum();
            *sum = scale[h / 2] * qsum as f32;
        }
        for (g, sum) in sum32.iter_mut().enumerate() {
            let qsum: i32 = q[32 * g..][..32].iter().map(|&q| q as i32).sum();
            *sum = scale[g] * qsum as f32;
        }
    };
    if m * k >= 1 << 16 {
        // prompt chunks: rows in parallel (a single row is too little work to split)
        pool::get().install(|| {
            a.q.par_chunks_mut(k).zip(a.scale.par_chunks_mut(k / 32)).zip(a.sum16.par_chunks_mut(k / 16))
                .zip(a.sum32.par_chunks_mut(k / 32)).enumerate().for_each(row)
        });
    } else {
        a.q.chunks_mut(k).zip(a.scale.chunks_mut(k / 32)).zip(a.sum16.chunks_mut(k / 16))
            .zip(a.sum32.chunks_mut(k / 32)).enumerate().for_each(row);
    }
    a
}

#[inline(always)]
fn k4_scale_min(s: &[u8], j: usize) -> (u8, u8) {
    if j < 4 {
        (s[j] & 63, s[j + 4] & 63)
    } else {
        ((s[j + 4] & 0x0f) | ((s[j - 4] >> 6) << 4), (s[j + 4] >> 4) | ((s[j] >> 6) << 4))
    }
}

/// Reference version of the W4A8 dot product (plain Rust, integer sums exact):
/// weight row `row` (packed) . input row i of `a`.
pub fn dot_q8_scalar(fmt: Format, row: &[u8], a: &Acts8, i: usize) -> f32 {
    let k = a.k;
    let (xq, sx, s16) = (&a.q[i * k..][..k], &a.scale[i * k / 32..][..k / 32], &a.sum16[i * k / 16..][..k / 16]);
    let isum = |w: &dyn Fn(usize) -> i32, off: usize, n: usize| -> i32 {
        (0..n).map(|l| w(l) * xq[off + l] as i32).sum()
    };
    let mut total = 0f32;
    for (blk, b) in row.chunks_exact(fmt.nbytes()).enumerate() {
        let base = blk * fmt.block();
        match fmt {
        Format::Q4Kx8 => unreachable!("interleaved Q4_K is handled in x8.rs"),
            Format::Q8_0 => {
                let p = isum(&|l| b[2 + l] as i8 as i32, base, 32);
                total += f16_at(b, 0) * sx[base / 32] * p as f32;
            }
            Format::Q4K => {
                let (d, dmin) = (f16_at(b, 0), f16_at(b, 2));
                for j in 0..8 {
                    let (sc, mn) = k4_scale_min(&b[4..16], j);
                    let qs = &b[16 + 32 * (j / 2)..][..32];
                    let p = isum(&|l| (if j % 2 == 0 { qs[l] & 15 } else { qs[l] >> 4 }) as i32, base + 32 * j, 32);
                    let sb = (base + 32 * j) / 32;
                    total += d * sc as f32 * sx[sb] * p as f32
                        - dmin * mn as f32 * (s16[2 * sb] + s16[2 * sb + 1]);
                }
            }
            Format::Q6K => {
                let d = f16_at(b, 208);
                for h in 0..2 {
                    for g in 0..4 {
                        let w = |l: usize| {
                            let lowb = b[64 * h + l + 32 * (g & 1)];
                            let low = if g < 2 { lowb & 15 } else { lowb >> 4 };
                            (low | (((b[128 + 32 * h + l] >> (2 * g)) & 3) << 4)) as i32
                        };
                        let off = base + 128 * h + 32 * g;
                        for half in 0..2 {
                            let sc = b[192 + 8 * h + 2 * g + half] as i8 as f32;
                            let p = isum(&|l| w(16 * half + l), off + 16 * half, 16);
                            total += d * sc * (sx[off / 32] * p as f32 - 32.0 * s16[off / 16 + half]);
                        }
                    }
                }
            }
        }
    }
    total
}

#[cfg(target_arch = "x86_64")]
mod vnni {
    use super::{dot8, f16_at, k4_scale_min, Acts8, Format, Unpacked};
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2,fma,avxvnni")]
    fn hsum(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s = _mm_hadd_ps(s, s);
        let s = _mm_hadd_ps(s, s);
        _mm_cvtss_f32(s)
    }

    /// out[r] = weight row . input rows i0..i0+R. Same math as dot_q8_scalar.
    /// Safety: AVX2 + FMA + AVX-VNNI available; row holds k / block whole blocks; i0 + R <= a.m.
    #[target_feature(enable = "avx2,fma,avxvnni")]
    pub unsafe fn dot_rows<const R: usize>(fmt: Format, row: &[u8], a: &Acts8, i0: usize) -> [f32; R] {
        let k = a.k;
        let xq: [&[i8]; R] = std::array::from_fn(|r| &a.q[(i0 + r) * k..][..k]);
        let sx: [&[f32]; R] = std::array::from_fn(|r| &a.scale[(i0 + r) * k / 32..][..k / 32]);
        let s16: [&[f32]; R] = std::array::from_fn(|r| &a.sum16[(i0 + r) * k / 16..][..k / 16]);
        let mut facc = [_mm256_setzero_ps(); R];   // scaled integer sums, 8 lanes
        let mut off = [0f32; R];                  // offset terms (scalar)
        let m4 = _mm256_set1_epi8(0x0f);
        let m2 = _mm256_set1_epi8(0x03);
        let zero = _mm256_setzero_si256();
        // SAFETY (all loads below): every block is fmt.nbytes() bytes inside `row`, and every
        // 32-value input slice starts at base + offset < k with 32 values available.
        unsafe {
            for (blk, b) in row.chunks_exact(fmt.nbytes()).enumerate() {
                let base = blk * fmt.block();
                let bp = b.as_ptr();
                match fmt {
        Format::Q4Kx8 => unreachable!("interleaved Q4_K is handled in x8.rs"),
                    Format::Q8_0 => {
                        let d = f16_at(b, 0);
                        let w = _mm256_loadu_si256(bp.add(2) as *const __m256i);
                        let aw = _mm256_abs_epi8(w);
                        for r in 0..R {
                            let x = _mm256_loadu_si256(xq[r].as_ptr().add(base) as *const __m256i);
                            // |w| (unsigned) x (x with w's sign) = w * x, summed in groups of 4
                            let p = _mm256_dpbusd_avx_epi32(zero, aw, _mm256_sign_epi8(x, w));
                            facc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(d * sx[r][base / 32]), facc[r]);
                        }
                    }
                    Format::Q4K => {
                        let (d, dmin) = (f16_at(b, 0), f16_at(b, 2));
                        for c in 0..4 {
                            let v = _mm256_loadu_si256(bp.add(16 + 32 * c) as *const __m256i);
                            let lo = _mm256_and_si256(v, m4);
                            let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(v), m4);
                            let (sc0, mn0) = k4_scale_min(&b[4..16], 2 * c);
                            let (sc1, mn1) = k4_scale_min(&b[4..16], 2 * c + 1);
                            let (sb0, sb1) = (base / 32 + 2 * c, base / 32 + 2 * c + 1);
                            for r in 0..R {
                                let xp = xq[r].as_ptr().add(base + 64 * c);
                                let p0 = _mm256_dpbusd_avx_epi32(zero, lo, _mm256_loadu_si256(xp as *const __m256i));
                                let p1 = _mm256_dpbusd_avx_epi32(zero, hi, _mm256_loadu_si256(xp.add(32) as *const __m256i));
                                facc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d * sc0 as f32 * sx[r][sb0]), facc[r]);
                                facc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d * sc1 as f32 * sx[r][sb1]), facc[r]);
                                off[r] += dmin * mn0 as f32 * (s16[r][2 * sb0] + s16[r][2 * sb0 + 1])
                                    + dmin * mn1 as f32 * (s16[r][2 * sb1] + s16[r][2 * sb1 + 1]);
                            }
                        }
                    }
                    Format::Q6K => {
                        let d = f16_at(b, 208);
                        for h in 0..2 {
                            let ql0 = _mm256_loadu_si256(bp.add(64 * h) as *const __m256i);
                            let ql1 = _mm256_loadu_si256(bp.add(64 * h + 32) as *const __m256i);
                            let qh = _mm256_loadu_si256(bp.add(128 + 32 * h) as *const __m256i);
                            // 6-bit weights 0..63 as unsigned bytes: low 4 bits | 2 high bits << 4
                            let top = |shift: i32| -> __m256i {
                                let t = match shift {
                                    0 => qh,
                                    2 => _mm256_srli_epi16::<2>(qh),
                                    4 => _mm256_srli_epi16::<4>(qh),
                                    _ => _mm256_srli_epi16::<6>(qh),
                                };
                                _mm256_slli_epi16::<4>(_mm256_and_si256(t, m2))
                            };
                            let q = [
                                _mm256_or_si256(_mm256_and_si256(ql0, m4), top(0)),
                                _mm256_or_si256(_mm256_and_si256(ql1, m4), top(2)),
                                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(ql0), m4), top(4)),
                                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(ql1), m4), top(6)),
                            ];
                            for (g, &qg) in q.iter().enumerate() {
                                let o = base + 128 * h + 32 * g;
                                let (sa, sb) = (b[192 + 8 * h + 2 * g] as i8 as f32, b[192 + 8 * h + 2 * g + 1] as i8 as f32);
                                // lanes 0-3 sum weights 0-15 (scale sa), lanes 4-7 weights 16-31 (sb)
                                let sv = _mm256_set_m128(_mm_set1_ps(d * sb), _mm_set1_ps(d * sa));
                                for r in 0..R {
                                    let x = _mm256_loadu_si256(xq[r].as_ptr().add(o) as *const __m256i);
                                    let p = _mm256_dpbusd_avx_epi32(zero, qg, x);
                                    let s = _mm256_mul_ps(sv, _mm256_set1_ps(sx[r][o / 32]));
                                    facc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), s, facc[r]);
                                    off[r] += 32.0 * d * (sa * s16[r][o / 16] + sb * s16[r][o / 16 + 1]);
                                }
                            }
                        }
                    }
                }
            }
        }
        std::array::from_fn(|r| hsum(facc[r]) - off[r])
    }

    /// Q4_K's 8 six-bit scales and 8 minimums from its 12 packed bytes, as two 8-byte groups,
    /// with llama.cpp's mask trick (same values as `k4_scale_min` for j = 0..8).
    #[inline(always)]
    fn k4_scales_mins(s: &[u8]) -> (u64, u64) {
        let u = |i: usize| u32::from_le_bytes([s[4 * i], s[4 * i + 1], s[4 * i + 2], s[4 * i + 3]]);
        let (u0, u1, u2) = (u(0), u(1), u(2));
        let (m1, m2, m3) = (0x3f3f3f3f_u32, 0x0f0f0f0f_u32, 0x03030303_u32);
        let sc_lo = u0 & m1;                                      // sc 0-3: low 6 bits
        let sc_hi = (u2 & m2) | (((u0 >> 6) & m3) << 4);          // sc 4-7: 4 bits + 2 top bits
        let mn_lo = u1 & m1;                                      // mn 0-3
        let mn_hi = ((u2 >> 4) & m2) | (((u1 >> 6) & m3) << 4);   // mn 4-7
        ((sc_lo as u64) | ((sc_hi as u64) << 32), (mn_lo as u64) | ((mn_hi as u64) << 32))
    }

    /// Decode kernel for Q4_K / Q6_K (Step 44): same math as `dot_rows`, with the per-32 float
    /// work moved out of the loop. Per super-block of 256 weights and input row: 8 `vpdpbusd`,
    /// a horizontal-add tree down to one integer sum per 16 values (2 vectors), then 2 converts
    /// and 2 FMAs with scales computed 8 at a time; the offset terms are vector FMAs too, and a
    /// row needs one horizontal sum at the very end.
    /// Safety: AVX2 + FMA + AVX-VNNI available; fmt is Q4K or Q6K; row holds whole blocks;
    /// i0 + R <= a.m.
    #[target_feature(enable = "avx2,fma,avxvnni")]
    pub unsafe fn dot_rows_lean<const R: usize>(fmt: Format, row: &[u8], a: &Acts8, i0: usize) -> [f32; R] {
        let k = a.k;
        let mut acc = [_mm256_setzero_ps(); R];
        let (m4, m2, zero) = (_mm256_set1_epi8(0x0f), _mm256_set1_epi8(0x03), _mm256_setzero_si256());
        // after the add tree, lanes 0-3 hold values 0-15 of sub-blocks 0-3 (or 4-7), lanes 4-7
        // values 16-31: per-sub-block numbers are spread with these lane patterns
        let (lo4, hi4) = (_mm256_setr_epi32(0, 1, 2, 3, 0, 1, 2, 3), _mm256_setr_epi32(4, 5, 6, 7, 4, 5, 6, 7));
        let evens_odds = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
        // SAFETY (all loads): every block is fmt.nbytes() bytes inside `row`; input offsets
        // base + 32 * j + 32 <= k, scale/sum offsets stay below k / 32 and k / 16.
        unsafe {
            for (blk, b) in row.chunks_exact(fmt.nbytes()).enumerate() {
                let (base, bp) = (blk * 256, b.as_ptr());
                let mut w = [zero; 8];   // unsigned weights of sub-blocks 0..8
                // weight scales in the lane layout of the add tree (half A: sub-blocks 0-3, B: 4-7),
                // and the offset coefficients in plain order
                let (wa, wb, off_a, off_b);
                match fmt {
                    Format::Q4K => {
                        for c in 0..4 {
                            let v = _mm256_loadu_si256(bp.add(16 + 32 * c) as *const __m256i);
                            w[2 * c] = _mm256_and_si256(v, m4);
                            w[2 * c + 1] = _mm256_and_si256(_mm256_srli_epi16::<4>(v), m4);
                        }
                        let (d, dmin) = (f16_at(b, 0), f16_at(b, 2));
                        let (sc, mn) = k4_scales_mins(&b[4..16]);
                        let scv = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(sc as i64)));
                        let mnv = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(mn as i64)));
                        let dsc = _mm256_mul_ps(scv, _mm256_set1_ps(d));
                        wa = _mm256_permutevar8x32_ps(dsc, lo4);
                        wb = _mm256_permutevar8x32_ps(dsc, hi4);
                        off_a = _mm256_mul_ps(mnv, _mm256_set1_ps(dmin));   // x sums of 32
                        off_b = _mm256_setzero_ps();
                    }
                    _ => {
                        for h in 0..2 {
                            let ql0 = _mm256_loadu_si256(bp.add(64 * h) as *const __m256i);
                            let ql1 = _mm256_loadu_si256(bp.add(64 * h + 32) as *const __m256i);
                            let qh = _mm256_loadu_si256(bp.add(128 + 32 * h) as *const __m256i);
                            let top = |t: __m256i| _mm256_slli_epi16::<4>(_mm256_and_si256(t, m2));
                            w[4 * h] = _mm256_or_si256(_mm256_and_si256(ql0, m4), top(qh));
                            w[4 * h + 1] = _mm256_or_si256(_mm256_and_si256(ql1, m4), top(_mm256_srli_epi16::<2>(qh)));
                            w[4 * h + 2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(ql0), m4),
                                                           top(_mm256_srli_epi16::<4>(qh)));
                            w[4 * h + 3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(ql1), m4),
                                                           top(_mm256_srli_epi16::<6>(qh)));
                        }
                        let d = _mm256_set1_ps(f16_at(b, 208));
                        // 16 signed scales, one per 16 values = one per add-tree lane
                        let s0 = _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(bp.add(192) as *const __m128i))));
                        let s1 = _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(bp.add(200) as *const __m128i))));
                        wa = _mm256_permutevar8x32_ps(s0, evens_odds);
                        wb = _mm256_permutevar8x32_ps(s1, evens_odds);
                        let c32 = _mm256_set1_ps(32.0);
                        off_a = _mm256_mul_ps(s0, c32);   // x sums of 16
                        off_b = _mm256_mul_ps(s1, c32);
                    }
                }
                for r in 0..R {
                    let xp = a.q.as_ptr().add((i0 + r) * k + base);
                    let p: [__m256i; 8] = std::array::from_fn(|j| {
                        _mm256_dpbusd_avx_epi32(zero, w[j], _mm256_loadu_si256(xp.add(32 * j) as *const __m256i))
                    });
                    let ta = _mm256_hadd_epi32(_mm256_hadd_epi32(p[0], p[1]), _mm256_hadd_epi32(p[2], p[3]));
                    let tb = _mm256_hadd_epi32(_mm256_hadd_epi32(p[4], p[5]), _mm256_hadd_epi32(p[6], p[7]));
                    let sx = _mm256_loadu_ps(a.scale.as_ptr().add((i0 + r) * k / 32 + base / 32));
                    let sa = _mm256_mul_ps(wa, _mm256_permutevar8x32_ps(sx, lo4));
                    let sb = _mm256_mul_ps(wb, _mm256_permutevar8x32_ps(sx, hi4));
                    acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ta), sa, acc[r]);
                    acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tb), sb, acc[r]);
                    if fmt == Format::Q4K {
                        let s32 = _mm256_loadu_ps(a.sum32.as_ptr().add((i0 + r) * k / 32 + base / 32));
                        acc[r] = _mm256_fnmadd_ps(off_a, s32, acc[r]);
                    } else {
                        let s16 = a.sum16.as_ptr().add((i0 + r) * k / 16 + base / 16);
                        acc[r] = _mm256_fnmadd_ps(off_a, _mm256_loadu_ps(s16), acc[r]);
                        acc[r] = _mm256_fnmadd_ps(off_b, _mm256_loadu_ps(s16.add(8)), acc[r]);
                    }
                }
            }
        }
        std::array::from_fn(|r| hsum(acc[r]))
    }

    /// out[r][c] = unpacked weight row c0 + c of `up` . input row i0 + r of `a` (Step 42).
    /// SPLIT: the weight scale changes every 16 values (Q6_K), else every 32.
    /// Safety: AVX2 + FMA + AVX-VNNI available; c0 + C rows in `up`, i0 + R <= a.m, k % 32 == 0.
    #[target_feature(enable = "avx2,fma,avxvnni")]
    pub(super) unsafe fn tile<const R: usize, const C: usize, const SPLIT: bool>(
        up: &Unpacked, c0: usize, a: &Acts8, i0: usize) -> [[f32; C]; R] {
        let k = a.k;
        let u: [&[u8]; C] = std::array::from_fn(|c| &up.u[(c0 + c) * k..][..k]);
        let ws: [&[f32]; C] = std::array::from_fn(|c| &up.ws[(c0 + c) * k / 16..][..k / 16]);
        let wo: [&[f32]; C] = std::array::from_fn(|c| &up.wo[(c0 + c) * k / 16..][..k / 16]);
        let xq: [&[i8]; R] = std::array::from_fn(|r| &a.q[(i0 + r) * k..][..k]);
        let sx: [&[f32]; R] = std::array::from_fn(|r| &a.scale[(i0 + r) * k / 32..][..k / 32]);
        let zero = _mm256_setzero_si256();
        let mut acc = [[_mm256_setzero_ps(); C]; R];
        // SAFETY (loads): sb < k / 32, so 32 bytes at 32 * sb and indices 2 * sb + 1 < k / 16
        // are inside the slices above.
        unsafe {
            for sb in 0..k / 32 {
                let wv: [__m256i; C] = std::array::from_fn(|c| _mm256_loadu_si256(u[c].as_ptr().add(32 * sb) as *const __m256i));
                let wsv: [__m256; C] = std::array::from_fn(|c| {
                    if SPLIT {
                        // lanes 0-3 hold values 0-15 of the sub-block, lanes 4-7 values 16-31
                        _mm256_set_m128(_mm_set1_ps(*ws[c].get_unchecked(2 * sb + 1)), _mm_set1_ps(*ws[c].get_unchecked(2 * sb)))
                    } else {
                        _mm256_set1_ps(*ws[c].get_unchecked(2 * sb))
                    }
                });
                for r in 0..R {
                    let x = _mm256_loadu_si256(xq[r].as_ptr().add(32 * sb) as *const __m256i);
                    let sxv = _mm256_set1_ps(*sx[r].get_unchecked(sb));
                    for c in 0..C {
                        let p = _mm256_dpbusd_avx_epi32(zero, wv[c], x);
                        acc[r][c] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_mul_ps(wsv[c], sxv), acc[r][c]);
                    }
                }
            }
        }
        // offset terms: sum over 16-value groups of wo x (sum of the rounded inputs)
        std::array::from_fn(|r| {
            let s16 = &a.sum16[(i0 + r) * k / 16..][..k / 16];
            std::array::from_fn(|c| hsum(acc[r][c]) - dot8::<true>(wo[c], s16))
        })
    }
}

/// Inputs per group sharing one unpacked weight row in the VNNI kernel.
const IN_GROUP: usize = 4;

/// out[m, n] = x[m, k] . W[n, k]^T with x rounded to int8 (one scale per 32 values)
/// and integer dot products (AVX-VNNI; plain Rust otherwise).
pub fn quant_linear_q8(x: &[f32], m: usize, w: &[u8], fmt: Format, n: usize, k: usize, out: &mut [f32]) {
    assert!(k % fmt.block() == 0 && k % 32 == 0, "k must be a multiple of the block size");
    assert_eq!(x.len(), m * k, "x must be [m, k]");
    let a = quantize_acts32(x, m, k);
    linear_q8(&a, w, fmt, n, out);
}

/// out[m, n] = (already rounded) inputs `a` . W[n, k]^T: lets several weight matrices that
/// share an input (Q, K, V) round it only once.
pub fn linear_q8(a: &Acts8, w: &[u8], fmt: Format, n: usize, out: &mut [f32]) {
    let (m, k) = (a.m, a.k);
    assert!(k % fmt.block() == 0, "k must be a multiple of the block size");
    assert_eq!(w.len(), n * fmt.row_bytes(k), "w must be [n, row_bytes]");
    assert_eq!(out.len(), m * n, "out must be [m, n]");
    if fmt == Format::Q4Kx8 {
        crate::x8::linear_q4k_x8(a, w, n, out);
        return;
    }
    let vnni = crate::w8a8::has_avx_vnni();
    if vnni && m > IN_GROUP {
        // Prompt chunks: the blocked kernel (Step 42). Decode keeps the one below.
        linear_q8_tiled(a, w, fmt, n, out);
        return;
    }
    let rb = fmt.row_bytes(k);
    // The lean kernel for the k-quants (Step 44); `dot_rows` for Q8_0.
    let lean = fmt != Format::Q8_0;
    let out_ptr = SharedOut(out.as_mut_ptr());
    // Decode-sized work: on the spinning pool, which keeps the clock up (Step 44b).
    crate::spin::par_for(n.div_ceil(ROWS_PER_TASK), &|t| {
        let out_ptr = out_ptr;
        for r in t * ROWS_PER_TASK..((t + 1) * ROWS_PER_TASK).min(n) {
            let row = &w[r * rb..][..rb];
            let mut acc = [0f32; IN_GROUP];
            let mut i0 = 0;
            while i0 < m {
                let g = IN_GROUP.min(m - i0);
                #[cfg(target_arch = "x86_64")]
                if vnni {
                    macro_rules! go {
                        ($R:literal) => {{
                            // SAFETY: VNNI detected; row is whole blocks; i0 + R <= m.
                            let v = unsafe {
                                if lean { vnni::dot_rows_lean::<$R>(fmt, row, a, i0) }
                                else { vnni::dot_rows::<$R>(fmt, row, a, i0) }
                            };
                            acc[..$R].copy_from_slice(&v);
                        }};
                    }
                    match g { 4 => go!(4), 3 => go!(3), 2 => go!(2), _ => go!(1) }
                } else {
                    for i in 0..g {
                        acc[i] = dot_q8_scalar(fmt, row, a, i0 + i);
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                for i in 0..g {
                    acc[i] = dot_q8_scalar(fmt, row, a, i0 + i);
                }
                for (i, &v) in acc[..g].iter().enumerate() {
                    // SAFETY: i0 + i < m and r < n; each task writes only its own rows' columns.
                    unsafe { *out_ptr.0.add((i0 + i) * n + r) = v };
                }
                i0 += g;
            }
        }
    });
}

// ===================================================================================
// W4A8 for prompt chunks (Step 42): unpack each weight row once per task, then a
// register tile of 2 weight rows x 4 input rows, with input blocks kept in L2.
// ===================================================================================

/// Weight rows a task owns, unpacked into one form that serves every format:
/// w[l] = ws[l / 16] * u[l] - wo[l / 16], u unsigned bytes. The `wo` part multiplies the
/// sum of the inputs, so it is applied once per 16 values, after the integer loop.
#[derive(Default)]
struct Unpacked {
    u: Vec<u8>,    // [rows, k]
    ws: Vec<f32>,  // [rows, k / 16] scales
    wo: Vec<f32>,  // [rows, k / 16] offset coefficients
}

/// Unpack `rows` raw rows (each `fmt.row_bytes(k)` bytes) into `dst`.
fn unpack_rows(fmt: Format, w: &[u8], k: usize, rows: usize, dst: &mut Unpacked) {
    dst.u.resize(rows * k, 0);
    dst.ws.resize(rows * k / 16, 0.0);
    dst.wo.resize(rows * k / 16, 0.0);
    for (r, row) in w.chunks_exact(fmt.row_bytes(k)).take(rows).enumerate() {
        let u = &mut dst.u[r * k..][..k];
        let ws = &mut dst.ws[r * k / 16..][..k / 16];
        let wo = &mut dst.wo[r * k / 16..][..k / 16];
        for (blk, b) in row.chunks_exact(fmt.nbytes()).enumerate() {
            let base = blk * fmt.block();
            match fmt {
        Format::Q4Kx8 => unreachable!("interleaved Q4_K is handled in x8.rs"),
                Format::Q8_0 => {
                    // signed q -> u = q + 128; w = d * q = d * u - 128 * d
                    let d = f16_at(b, 0);
                    for l in 0..32 {
                        u[base + l] = (b[2 + l] as i8 as i16 + 128) as u8;
                    }
                    ws[base / 16..][..2].fill(d);
                    wo[base / 16..][..2].fill(128.0 * d);
                }
                Format::Q4K => {
                    // w = d * sc * q - dmin * mn, per sub-block of 32
                    let (d, dmin) = (f16_at(b, 0), f16_at(b, 2));
                    for j in 0..8 {
                        let (sc, mn) = k4_scale_min(&b[4..16], j);
                        let qs = &b[16 + 32 * (j / 2)..][..32];
                        for l in 0..32 {
                            u[base + 32 * j + l] = if j % 2 == 0 { qs[l] & 15 } else { qs[l] >> 4 };
                        }
                        ws[(base + 32 * j) / 16..][..2].fill(d * sc as f32);
                        wo[(base + 32 * j) / 16..][..2].fill(dmin * mn as f32);
                    }
                }
                Format::Q6K => {
                    // w = d * sc * (q - 32), q 6-bit, one sc per 16 values
                    let d = f16_at(b, 208);
                    for h in 0..2 {
                        for g in 0..4 {
                            let o = base + 128 * h + 32 * g;
                            for l in 0..32 {
                                let lowb = b[64 * h + l + 32 * (g & 1)];
                                let low = if g < 2 { lowb & 15 } else { lowb >> 4 };
                                u[o + l] = low | (((b[128 + 32 * h + l] >> (2 * g)) & 3) << 4);
                            }
                            for half in 0..2 {
                                let sc = b[192 + 8 * h + 2 * g + half] as i8 as f32;
                                ws[o / 16 + half] = d * sc;
                                wo[o / 16 + half] = 32.0 * d * sc;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Weight rows per task (unpacked once, then reused by every input row).
const TILE_TASK_ROWS: usize = 16;
/// Input rows per cache block: 32 x k bytes stay in L2 while the task's weights pass over them.
const TILE_IN_BLOCK: usize = 32;
/// Register tile: TILE_R input rows x TILE_C weight rows.
const TILE_R: usize = 4;
const TILE_C: usize = 2;

#[derive(Clone, Copy)]
struct SharedOut(*mut f32);
// SAFETY: tasks write disjoint output elements (their own weight rows' columns).
unsafe impl Send for SharedOut {}
unsafe impl Sync for SharedOut {}

/// Same result as `linear_q8` (same rounded inputs, same math), organized for many input rows.
fn linear_q8_tiled(a: &Acts8, w: &[u8], fmt: Format, n: usize, out: &mut [f32]) {
    let (m, k) = (a.m, a.k);
    let rb = fmt.row_bytes(k);
    let split = fmt == Format::Q6K;   // a different scale per 16 values, not per 32
    let out_ptr = SharedOut(out.as_mut_ptr());
    pool::get().install(|| {
        (0..n.div_ceil(TILE_TASK_ROWS)).into_par_iter().for_each_init(Unpacked::default, |up, t| {
            let out_ptr = out_ptr;
            let (r0, r1) = (t * TILE_TASK_ROWS, ((t + 1) * TILE_TASK_ROWS).min(n));
            unpack_rows(fmt, &w[r0 * rb..r1 * rb], k, r1 - r0, up);
            for ib in (0..m).step_by(TILE_IN_BLOCK) {
                let ie = (ib + TILE_IN_BLOCK).min(m);
                for c0 in (0..r1 - r0).step_by(TILE_C) {
                    let nc = TILE_C.min(r1 - r0 - c0);
                    for i in (ib..ie).step_by(TILE_R) {
                        let nr = TILE_R.min(ie - i);
                        macro_rules! go {
                            ($R:literal, $C:literal) => {{
                                let o = if split {
                                    // SAFETY: VNNI checked by the caller; rows hold k values, k % 32 == 0.
                                    unsafe { vnni::tile::<$R, $C, true>(up, c0, a, i) }
                                } else {
                                    unsafe { vnni::tile::<$R, $C, false>(up, c0, a, i) }
                                };
                                for di in 0..$R {
                                    for dc in 0..$C {
                                        // SAFETY: i + di < m, r0 + c0 + dc < n; only this task
                                        // writes columns r0..r1.
                                        unsafe { *out_ptr.0.add((i + di) * n + r0 + c0 + dc) = o[di][dc] };
                                    }
                                }
                            }};
                        }
                        match (nr, nc) {
                            (4, 2) => go!(4, 2), (3, 2) => go!(3, 2), (2, 2) => go!(2, 2), (1, 2) => go!(1, 2),
                            (4, 1) => go!(4, 1), (3, 1) => go!(3, 1), (2, 1) => go!(2, 1), (1, 1) => go!(1, 1),
                            _ => unreachable!("tiles are at most TILE_R x TILE_C"),
                        }
                    }
                }
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_conversion_is_exact_for_every_bit_pattern() {
        for h in 0..=u16::MAX {
            let got = f16_to_f32(h);
            let (sign, exp, man) = ((h >> 15) as i32, ((h >> 10) & 0x1f) as i32, (h & 0x3ff) as f64);
            let want = if exp == 0 {
                man * 2f64.powi(-24)
            } else if exp == 31 {
                if man == 0.0 { f64::INFINITY } else { f64::NAN }
            } else {
                (1.0 + man / 1024.0) * 2f64.powi(exp - 15)
            } * if sign == 1 { -1.0 } else { 1.0 };
            if want.is_nan() {
                assert!(got.is_nan(), "{h:#06x}");
            } else {
                assert_eq!(got as f64, want, "{h:#06x}");
                assert_eq!(got.is_sign_negative(), sign == 1, "{h:#06x}");
            }
        }
    }

    #[test]
    fn q8_kernel_matches_its_definition() {
        // SIMD (if available) vs the scalar reference, and the reference vs float64 math on the
        // rounded inputs: sum over blocks of the unpacked weights times sx * xq.
        let mut seed = 5u64;
        let mut byte = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 56) as u8
        };
        for fmt in [Format::Q8_0, Format::Q4K, Format::Q6K] {
            // n = 37: several 16-row tasks and a partial 2-row tile; m = 37: two input blocks
            // of the prompt kernel (Step 42) with a partial 4-row tile; m <= 4: the decode kernel.
            let (n, k) = (37, 512);
            let mut w: Vec<u8> = (0..n * fmt.row_bytes(k)).map(|_| byte()).collect();
            for blk in w.chunks_mut(fmt.nbytes()) {
                let offs: &[usize] = match fmt { Format::Q8_0 => &[0], Format::Q4K => &[0, 2], Format::Q6K => &[208], Format::Q4Kx8 => unreachable!() };
                for &o in offs {
                    blk[o + 1] = 0x20 | (blk[o + 1] & 0x03);
                }
            }
            let mut wf = vec![0f32; n * k];
            dequantize(&w, fmt, n, k, &mut wf);
            for m in [1, 2, 4, 5, 9, 37] {
                let x: Vec<f32> = (0..m * k).map(|_| byte() as f32 / 64.0 - 2.0).collect();
                let a = quantize_acts32(&x, m, k);
                let mut out = vec![0f32; m * n];
                quant_linear_q8(&x, m, &w, fmt, n, k, &mut out);
                for i in 0..m {
                    for r in 0..n {
                        let row = &w[r * fmt.row_bytes(k)..][..fmt.row_bytes(k)];
                        let reference = dot_q8_scalar(fmt, row, &a, i) as f64;
                        // definition: weights unpacked exactly, times the rounded input
                        let exact: f64 = (0..k).map(|c| wf[r * k + c] as f64 * x[i * k + c] as f64).sum();
                        let rounded: f64 = (0..k).map(|c| {
                            wf[r * k + c] as f64 * a.scale[i * k / 32 + c / 32] as f64 * a.q[i * k + c] as f64
                        }).sum();
                        let scale: f64 = (0..k).map(|c| (wf[r * k + c] as f64 * x[i * k + c] as f64).abs()).sum();
                        let got = out[i * n + r] as f64;
                        assert!((got - reference).abs() <= 2e-5 * scale, "{fmt:?} m={m} r={r}: simd {got} vs scalar {reference}");
                        // With the offsets computed from the rounded input too, every format equals
                        // exactly "real weights x rounded input" (up to float summation order).
                        assert!((reference - rounded).abs() <= 2e-5 * scale, "{fmt:?}: {reference} vs {rounded}");
                        // and all formats stay close to the exact product (input rounding error only)
                        assert!((reference - exact).abs() <= 0.02 * scale, "{fmt:?}: {reference} vs exact {exact}");
                    }
                }
            }
        }
    }

    #[test]
    fn linear_matches_dequantize_then_matmul() {
        let mut seed = 11u64;
        let mut byte = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 56) as u8
        };
        for fmt in [Format::Q8_0, Format::Q4K, Format::Q6K] {
            let (n, k) = (19, 512);
            let mut w: Vec<u8> = (0..n * fmt.row_bytes(k)).map(|_| byte()).collect();
            // sane f16 scales (random bits could be inf/NaN): 0x2000..0x23ff ~ 0.0078..0.0156
            for blk in w.chunks_mut(fmt.nbytes()) {
                let offs: &[usize] = match fmt { Format::Q8_0 => &[0], Format::Q4K => &[0, 2], Format::Q6K => &[208], Format::Q4Kx8 => unreachable!() };
                for &o in offs {
                    blk[o + 1] = 0x20 | (blk[o + 1] & 0x03);
                }
            }
            let mut wf = vec![0f32; n * k];
            dequantize(&w, fmt, n, k, &mut wf);
            for m in [1, 3] {
                let x: Vec<f32> = (0..m * k).map(|_| byte() as f32 / 128.0 - 1.0).collect();
                let mut out = vec![0f32; m * n];
                quant_linear(&x, m, &w, fmt, n, k, &mut out);
                for i in 0..m {
                    for r in 0..n {
                        let want: f64 = (0..k).map(|c| x[i * k + c] as f64 * wf[r * k + c] as f64).sum();
                        let scale: f64 = (0..k).map(|c| (x[i * k + c] as f64 * wf[r * k + c] as f64).abs()).sum();
                        let got = out[i * n + r] as f64;
                        assert!((got - want).abs() <= 1e-5 * scale.max(1e-6), "{fmt:?} m={m} r={r}: {got} vs {want}");
                    }
                }
            }
        }
    }
}
