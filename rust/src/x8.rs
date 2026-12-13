//! Q4_K weights repacked so one register holds 8 different weight rows (BUILD_LOG Step 48).
//!
//! The Step 42 prompt kernel keeps 32 consecutive values of *one* row in a register, so each
//! `vpdpbusd` (one sub-block of one row x one input row) needs its own convert, scale and FMA:
//! three float ops per integer op. Here 8 rows are interleaved at load time (like llama.cpp's
//! `block_q4_Kx8`): a 32-bit lane per row, 4 values per lane. An input row's 4 matching values
//! are broadcast to all lanes, so each lane builds a different output and the float work runs
//! once per sub-block for 8 rows at a time.
//!
//! Layout: for each group of 8 rows, for each 256-value super-block, `GROUP_SB_BYTES` bytes:
//!
//! ```text
//!   d[8] f16 | dmin[8] f16 | scales[12 bytes][8 rows] | quants[8 sub-blocks][4 chunks][32]
//! ```
//!
//! `scales` is the file's 12 bytes of packed 6-bit scales and mins, stored as "byte b of each of
//! the 8 rows" so all 8 rows are decoded at once with byte-wise vector ops. Quant byte
//! `4 * row + p` of chunk c of sub-block s holds value `32 s + 8 c + p` of that row in its low
//! nibble and value `32 s + 8 c + 4 + p` in its high nibble. 1152 bytes = 8 x 144: exactly the
//! file's size (a first version pre-decoded the scales, +5.6%, and decode, which reads every
//! byte once, was 5% slower; Step 49).
//!
//! Math: the same as `kquants::dot_q8_scalar` for Q4_K: inputs rounded to int8 with one scale
//! per 32 values, w = d*sc*q - dmin*mn, the offset term using the rounded inputs' sums.

use rayon::prelude::*;

use crate::kquants::{f16_to_f32, Acts8, Format};
use crate::pool;

const ROWS: usize = 8;
const QBYTES: usize = 8 * 4 * 32;                     // quants per group per super-block
const HEADER: usize = 2 * ROWS + 2 * ROWS + 12 * ROWS; // d, dmin (f16), packed scales
pub const GROUP_SB_BYTES: usize = HEADER + QBYTES;    // 1152 = 8 rows x 144

fn scale_min(s: &[u8], j: usize) -> (u8, u8) {
    if j < 4 {
        (s[j] & 63, s[j + 4] & 63)
    } else {
        ((s[j + 4] & 0x0f) | ((s[j - 4] >> 6) << 4), (s[j + 4] >> 4) | ((s[j] >> 6) << 4))
    }
}

/// Bytes of the repacked form of an [n, k] Q4_K matrix.
pub fn repacked_len(n: usize, k: usize) -> usize {
    n / ROWS * (k / 256) * GROUP_SB_BYTES
}

/// Repack raw Q4_K rows w [n, k/256 * 144] (n a multiple of 8) into the interleaved form.
pub fn repack_q4k_x8(w: &[u8], n: usize, k: usize) -> Vec<u8> {
    assert!(n % ROWS == 0 && k % 256 == 0, "n must be a multiple of 8 and k of 256");
    let rb = Format::Q4K.row_bytes(k);
    assert_eq!(w.len(), n * rb);
    let nsb = k / 256;
    let mut out = vec![0u8; repacked_len(n, k)];
    let fill = |(g, dst): (usize, &mut [u8])| {
        for j in 0..nsb {
            let o = &mut dst[j * GROUP_SB_BYTES..][..GROUP_SB_BYTES];
            for r in 0..ROWS {
                let b = &w[(g * ROWS + r) * rb + j * 144..][..144];
                o[2 * r..][..2].copy_from_slice(&b[0..2]);          // d, f16 as in the file
                o[16 + 2 * r..][..2].copy_from_slice(&b[2..4]);     // dmin
                for bb in 0..12 {
                    o[32 + 8 * bb + r] = b[4 + bb];                 // packed scales, byte-major
                }
                for s in 0..8 {
                    let qs = &b[16 + 32 * (s / 2)..][..32];
                    let q = |l: usize| if s % 2 == 0 { qs[l] & 15 } else { qs[l] >> 4 };
                    for c in 0..4 {
                        for p in 0..4 {
                            o[HEADER + 128 * s + 32 * c + 4 * r + p] = q(8 * c + p) | (q(8 * c + 4 + p) << 4);
                        }
                    }
                }
            }
        }
    };
    let per_group = nsb * GROUP_SB_BYTES;
    pool::get().install(|| out.par_chunks_mut(per_group).enumerate().for_each(fill));
    out
}

/// Unpack repacked weights back to float rows out [n, k] (for tests and debugging).
pub fn dequantize(p: &[u8], n: usize, k: usize, out: &mut [f32]) {
    assert!(n % ROWS == 0 && k % 256 == 0 && p.len() == repacked_len(n, k) && out.len() == n * k);
    let nsb = k / 256;
    for row in 0..n {
        let (g, r) = (row / ROWS, row % ROWS);
        for j in 0..nsb {
            let b = &p[(g * nsb + j) * GROUP_SB_BYTES..][..GROUP_SB_BYTES];
            let d = f16_to_f32(u16::from_le_bytes([b[2 * r], b[2 * r + 1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([b[16 + 2 * r], b[16 + 2 * r + 1]]));
            let packed: [u8; 12] = std::array::from_fn(|bb| b[32 + 8 * bb + r]);
            for s in 0..8 {
                let (sc, mn) = scale_min(&packed, s);
                // the same float operations as kquants::dequant_block (bit-identical results)
                let (dl, ml) = (d * sc as f32, dmin * mn as f32);
                for c in 0..4 {
                    for pp in 0..4 {
                        let byte = b[HEADER + 128 * s + 32 * c + 4 * r + pp];
                        let o = &mut out[row * k + 256 * j + 32 * s + 8 * c..];
                        o[pp] = dl * (byte & 15) as f32 - ml;
                        o[4 + pp] = dl * (byte >> 4) as f32 - ml;
                    }
                }
            }
        }
    }
}

/// Reference (plain Rust): output row `row` of group-packed weights . input row i.
pub fn dot_scalar(p: &[u8], n: usize, k: usize, row: usize, a: &Acts8, i: usize) -> f32 {
    assert!(row < n);
    let (g, r) = (row / ROWS, row % ROWS);
    let nsb = k / 256;
    let mut total = 0f32;
    for j in 0..nsb {
        let b = &p[(g * nsb + j) * GROUP_SB_BYTES..][..GROUP_SB_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([b[2 * r], b[2 * r + 1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([b[16 + 2 * r], b[16 + 2 * r + 1]]));
        let packed: [u8; 12] = std::array::from_fn(|bb| b[32 + 8 * bb + r]);
        for s in 0..8 {
            let sb = j * 8 + s;
            let mut isum = 0i32;
            for c in 0..4 {
                for pp in 0..4 {
                    let byte = b[HEADER + 128 * s + 32 * c + 4 * r + pp];
                    let x0 = a.q[i * k + 32 * sb + 8 * c + pp] as i32;
                    let x1 = a.q[i * k + 32 * sb + 8 * c + 4 + pp] as i32;
                    isum += (byte & 15) as i32 * x0 + (byte >> 4) as i32 * x1;
                }
            }
            let (sc, mn) = scale_min(&packed, s);
            let (sc, mn) = (sc as f32, mn as f32);
            total += d * sc * a.scale[i * k / 32 + sb] * isum as f32 - dmin * mn * a.sum32[i * k / 32 + sb];
        }
    }
    total
}

#[cfg(target_arch = "x86_64")]
mod vnni {
    use super::{Acts8, GROUP_SB_BYTES, HEADER};
    use std::arch::x86_64::*;

    /// out[r][0..8] = the 8 rows of group-packed `g` (k / 256 super-blocks) . input rows i0 + r.
    /// Safety: AVX2 + FMA + AVX-VNNI + F16C available; g holds k / 256 * GROUP_SB_BYTES bytes; i0 + R <= a.m.
    /// The 8 rows' 6-bit scales and mins of one super-block, from the byte-major packed form
    /// (12 x 8 bytes at `p`): sc[j], mn[j] = 8 bytes (one per row) in the low half of a register.
    /// The same rule as kquants::k4_scale_min, for 8 rows at once.
    #[inline]
    #[target_feature(enable = "avx2,fma,avxvnni,f16c")]
    unsafe fn scales_mins(p: *const u8) -> ([__m128i; 8], [__m128i; 8]) {
        // SAFETY: p points at 96 readable bytes (caller).
        let s: [__m128i; 12] = std::array::from_fn(|bb| unsafe { _mm_loadl_epi64(p.add(8 * bb) as *const __m128i) });
        let m63 = _mm_set1_epi8(63);
        let m15 = _mm_set1_epi8(15);
        let m3 = _mm_set1_epi8(3);
        // top 2 bits of a byte, moved to bits 4-5 (shifts are per 16 bits; masking keeps bytes apart)
        let top2 = |v: __m128i| _mm_slli_epi16::<4>(_mm_and_si128(_mm_srli_epi16::<6>(v), m3));
        let mut sc = [_mm_setzero_si128(); 8];
        let mut mn = [_mm_setzero_si128(); 8];
        for j in 0..4 {
            sc[j] = _mm_and_si128(s[j], m63);
            mn[j] = _mm_and_si128(s[j + 4], m63);
            sc[j + 4] = _mm_or_si128(_mm_and_si128(s[j + 8], m15), top2(s[j]));
            mn[j + 4] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16::<4>(s[j + 8]), m15), top2(s[j + 4]));
        }
        (sc, mn)
    }

    #[target_feature(enable = "avx2,fma,avxvnni,f16c")]
    pub unsafe fn tile<const R: usize>(g: &[u8], a: &Acts8, i0: usize) -> [[f32; 8]; R] {
        let k = a.k;
        let nsb = k / 256;
        let nib = _mm256_set1_epi8(0x0f);
        let mut acc = [_mm256_setzero_ps(); R];
        // SAFETY: all offsets stay inside g (nsb super-blocks) and inside input rows i0..i0+R
        // (32 * sb + 8 * c + 4 + 4 <= k), as asserted by the caller.
        unsafe {
            for j in 0..nsb {
                let b = g.as_ptr().add(j * GROUP_SB_BYTES);
                let d = _mm256_cvtph_ps(_mm_loadu_si128(b as *const __m128i));
                let dmin = _mm256_cvtph_ps(_mm_loadu_si128(b.add(16) as *const __m128i));
                let (scs, mns) = scales_mins(b.add(32));
                for s in 0..8 {
                    let sb = j * 8 + s;
                    let sc = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(scs[s]));
                    let mn = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(mns[s]));
                    let ws = _mm256_mul_ps(d, sc);
                    let wm = _mm256_mul_ps(dmin, mn);
                    let q = b.add(HEADER + 128 * s);
                    let mut isum = [_mm256_setzero_si256(); R];
                    for c in 0..4 {
                        let w = _mm256_loadu_si256(q.add(32 * c) as *const __m256i);
                        let lo = _mm256_and_si256(w, nib);
                        let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(w), nib);
                        for r in 0..R {
                            let x = a.q.as_ptr().add((i0 + r) * k + 32 * sb + 8 * c);
                            let x0 = _mm256_set1_epi32((x as *const i32).read_unaligned());
                            let x1 = _mm256_set1_epi32((x.add(4) as *const i32).read_unaligned());
                            isum[r] = _mm256_dpbusd_avx_epi32(isum[r], lo, x0);
                            isum[r] = _mm256_dpbusd_avx_epi32(isum[r], hi, x1);
                        }
                    }
                    for r in 0..R {
                        let sx = _mm256_set1_ps(*a.scale.get_unchecked((i0 + r) * k / 32 + sb));
                        let s32 = _mm256_set1_ps(*a.sum32.get_unchecked((i0 + r) * k / 32 + sb));
                        acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum[r]), _mm256_mul_ps(ws, sx), acc[r]);
                        acc[r] = _mm256_fnmadd_ps(wm, s32, acc[r]);
                    }
                }
            }
        }
        std::array::from_fn(|r| {
            let mut o = [0f32; 8];
            // SAFETY: o has 8 floats.
            unsafe { _mm256_storeu_ps(o.as_mut_ptr(), acc[r]) };
            o
        })
    }
}

fn has_f16c() -> bool {
    #[cfg(target_arch = "x86_64")]
    return is_x86_feature_detected!("f16c");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

#[derive(Clone, Copy)]
struct SharedOut(*mut f32);
// SAFETY: each task writes only its own group's 8 columns.
unsafe impl Send for SharedOut {}
unsafe impl Sync for SharedOut {}

/// out[m, n] = rounded inputs `a` . W[n, k]^T, W repacked by `repack_q4k_x8`.
pub fn linear_q4k_x8(a: &Acts8, p: &[u8], n: usize, out: &mut [f32]) {
    let (m, k) = (a.m, a.k);
    assert!(n % ROWS == 0 && k % 256 == 0);
    assert_eq!(p.len(), repacked_len(n, k));
    assert_eq!(out.len(), m * n);
    let per_group = k / 256 * GROUP_SB_BYTES;
    let vnni = crate::w8a8::has_avx_vnni() && has_f16c();
    let out_ptr = SharedOut(out.as_mut_ptr());
    let group = |g: usize| {
        let out_ptr = out_ptr;
        let gp = &p[g * per_group..][..per_group];
        let mut i = 0;
        while i < m {
            let nr = 4.min(m - i);
            let mut rows = [[0f32; 8]; 4];
            #[cfg(target_arch = "x86_64")]
            if vnni {
                macro_rules! go {
                    ($R:literal) => {{
                        // SAFETY: VNNI and F16C detected; gp is one whole group; i + R <= m.
                        let o = unsafe { vnni::tile::<$R>(gp, a, i) };
                        rows[..$R].copy_from_slice(&o);
                    }};
                }
                match nr { 4 => go!(4), 3 => go!(3), 2 => go!(2), _ => go!(1) }
            }
            if !vnni || cfg!(not(target_arch = "x86_64")) {
                for (di, row) in rows[..nr].iter_mut().enumerate() {
                    for (r, v) in row.iter_mut().enumerate() {
                        *v = dot_scalar(p, n, k, g * ROWS + r, a, i + di);
                    }
                }
            }
            for (di, row) in rows[..nr].iter().enumerate() {
                for (r, &v) in row.iter().enumerate() {
                    // SAFETY: i + di < m, g * 8 + r < n; only this task writes group g's columns.
                    unsafe { *out_ptr.0.add((i + di) * n + g * ROWS + r) = v };
                }
            }
            i += nr;
        }
    };
    if m <= 4 {
        // Decode-sized: the spinning pool keeps the clock up (Step 44b). One group of 8 rows per task.
        crate::spin::par_for(n / ROWS, &group);
    } else {
        pool::get().install(|| (0..n / ROWS).into_par_iter().for_each(group));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kquants::{dot_q8_scalar, quantize_acts32};

    #[test]
    fn x8_matches_the_q4k_definition() {
        let mut seed = 7u64;
        let mut byte = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 56) as u8
        };
        let (n, k) = (24, 512);
        let fmt = Format::Q4K;
        let rb = fmt.row_bytes(k);
        let mut w: Vec<u8> = (0..n * rb).map(|_| byte()).collect();
        for blk in w.chunks_mut(fmt.nbytes()) {
            for o in [0, 2] {
                blk[o + 1] = 0x20 | (blk[o + 1] & 0x03);   // sane f16 scales
            }
        }
        let p = repack_q4k_x8(&w, n, k);
        let (mut want, mut got) = (vec![0f32; n * k], vec![0f32; n * k]);
        crate::kquants::dequantize(&w, fmt, n, k, &mut want);
        crate::kquants::dequantize(&p, Format::Q4Kx8, n, k, &mut got);
        assert!(want.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits()), "dequantized x8 != Q4_K");
        for m in [1, 3, 4, 7] {
            let x: Vec<f32> = (0..m * k).map(|_| byte() as f32 / 64.0 - 2.0).collect();
            let a = quantize_acts32(&x, m, k);
            let mut out = vec![0f32; m * n];
            linear_q4k_x8(&a, &p, n, &mut out);
            for i in 0..m {
                for r in 0..n {
                    let want = dot_q8_scalar(fmt, &w[r * rb..][..rb], &a, i) as f64;
                    let scalar = dot_scalar(&p, n, k, r, &a, i) as f64;
                    let scale = 1e-5 * (1.0 + want.abs());
                    assert!((scalar - want).abs() <= scale * 10.0, "scalar m={m} i={i} r={r}: {scalar} vs {want}");
                    let got = out[i * n + r] as f64;
                    assert!((got - want).abs() <= scale * 10.0, "simd m={m} i={i} r={r}: {got} vs {want}");
                }
            }
        }
    }
}
