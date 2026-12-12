//! W8A16 linear layer: int8 weights, float32 activations (BUILD_LOG Step 32).
//!
//! ```text
//! out[m, n] = scale[n] * sum_k x[m, k] * q[n, k]
//! ```
//!
//! Same math as `engine/kernels/int8_linear.cpp`. The difference is how the
//! work is shared between threads: the output rows are cut into small chunks
//! and handed out by rayon's work-stealing pool, so the fast P-cores take more
//! chunks than the slow E-cores instead of everyone waiting for the slowest.

use rayon::prelude::*;

use crate::pool;

/// Output rows per task. Small enough that there are many more tasks than
/// threads (so stealing can balance fast and slow cores), large enough that
/// handing out a task (~a microsecond) is cheap compared with doing it.
pub const DEFAULT_CHUNK: usize = 64;

// ------------------------------------------------------------------ dot product

/// dot(w, x) with int8 `w` widened to float. Plain Rust: the reference the
/// AVX2 version is tested against, and the fallback on CPUs without AVX2.
pub fn dot_i8_f32_scalar(w: &[i8], x: &[f32]) -> f32 {
    w.iter().zip(x).map(|(&a, &b)| a as f32 * b).sum()
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    /// Horizontal sum of the 8 floats in an AVX register.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn hsum(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s = _mm_hadd_ps(s, s);
        let s = _mm_hadd_ps(s, s);
        _mm_cvtss_f32(s)
    }

    /// Widen 8 int8 values (the low 8 bytes of a 128-bit register) to 8 floats.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn i8x8_to_f32(v: __m128i) -> __m256 {
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v))
    }

    /// dot(w, x) for one weight row, 32 weights per loop iteration.
    ///
    /// Safety: the CPU must support AVX2 and FMA, and `w.len() == x.len()`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_i8_f32(w: &[i8], x: &[f32]) -> f32 {
        let len = w.len();
        let (wp, xp) = (w.as_ptr(), x.as_ptr());
        // Four independent accumulators: an FMA takes ~4 cycles to finish, so with
        // a single accumulator each FMA would wait for the previous one.
        let (mut a0, mut a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let (mut a2, mut a3) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let mut k = 0;
        while k + 32 <= len {
            // SAFETY: k + 32 <= len, so all 32 int8 and 32 floats are in bounds.
            unsafe {
                let w32 = _mm256_loadu_si256(wp.add(k) as *const __m256i);
                let lo = _mm256_castsi256_si128(w32);
                let hi = _mm256_extracti128_si256::<1>(w32);
                a0 = _mm256_fmadd_ps(i8x8_to_f32(lo), _mm256_loadu_ps(xp.add(k)), a0);
                a1 = _mm256_fmadd_ps(i8x8_to_f32(_mm_srli_si128::<8>(lo)), _mm256_loadu_ps(xp.add(k + 8)), a1);
                a2 = _mm256_fmadd_ps(i8x8_to_f32(hi), _mm256_loadu_ps(xp.add(k + 16)), a2);
                a3 = _mm256_fmadd_ps(i8x8_to_f32(_mm_srli_si128::<8>(hi)), _mm256_loadu_ps(xp.add(k + 24)), a3);
            }
            k += 32;
        }
        let mut sum = hsum(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
        for i in k..len {
            sum += w[i] as f32 * x[i]; // leftover tail
        }
        sum
    }
}

fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        // The macro caches its answer, so this is cheap to call often.
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// dot(w, x): AVX2 when the CPU has it, otherwise plain Rust.
#[inline]
pub fn dot_i8_f32(w: &[i8], x: &[f32]) -> f32 {
    assert_eq!(w.len(), x.len(), "dot: length mismatch");
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: AVX2 + FMA checked just above; lengths checked by the assert.
        return unsafe { avx2::dot_i8_f32(w, x) };
    }
    dot_i8_f32_scalar(w, x)
}

// ------------------------------------------------------------------ linear layer

/// out[m, n] = scale[n] * dot(q[n, :], x[m, :]), all arrays row-major.
///
/// Parallel over chunks of `chunk` output rows (weight rows). Each weight row is
/// read from memory once and applied to all `m` inputs.
pub fn int8_linear(x: &[f32], m: usize, q: &[i8], scale: &[f32], n: usize, k: usize,
                   out: &mut [f32], chunk: usize) {
    assert_eq!(x.len(), m * k, "x must be [m, k]");
    assert_eq!(q.len(), n * k, "q must be [n, k]");
    assert_eq!(scale.len(), n, "scale must be [n]");
    assert_eq!(out.len(), m * n, "out must be [m, n]");
    let chunk = chunk.max(1);

    // Work on the transposed output [n, m], where a chunk of weight rows owns a
    // contiguous slice; for m = 1 (decode) it is already the final layout.
    if m == 1 {
        rows_transposed(x, 1, q, scale, k, out, chunk);
    } else {
        let mut out_t = vec![0.0f32; m * n];
        rows_transposed(x, m, q, scale, k, &mut out_t, chunk);
        for r in 0..n {
            for i in 0..m {
                out[i * n + r] = out_t[r * m + i];
            }
        }
    }
}

/// out_t[n, m] = scale[n] * dot(q[n, :], x[m, :]), in parallel over row chunks.
fn rows_transposed(x: &[f32], m: usize, q: &[i8], scale: &[f32], k: usize,
                   out_t: &mut [f32], chunk: usize) {
    pool::get().install(|| {
        out_t.par_chunks_mut(chunk * m).enumerate().for_each(|(c, block)| {
            for (j, row_out) in block.chunks_mut(m).enumerate() {
                let r = c * chunk + j;
                let w = &q[r * k..(r + 1) * k];
                for (i, o) in row_out.iter_mut().enumerate() {
                    *o = scale[r] * dot_i8_f32(w, &x[i * k..(i + 1) * k]);
                }
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Small deterministic random numbers (no extra crates needed for tests).
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
        fn f32(&mut self) -> f32 { self.next() as f32 / u32::MAX as f32 * 2.0 - 1.0 }
        fn i8(&mut self) -> i8 { (self.next() % 255) as i32 as i8 }
    }

    fn close(a: f32, b: f32) -> bool { (a - b).abs() <= 1e-4 * (1.0 + a.abs().max(b.abs())) }

    #[test]
    fn simd_dot_matches_scalar_for_all_tail_lengths() {
        let mut g = Lcg(1);
        for k in [0usize, 1, 7, 31, 32, 33, 63, 64, 100, 1536, 1537, 8960] {
            let w: Vec<i8> = (0..k).map(|_| g.i8()).collect();
            let x: Vec<f32> = (0..k).map(|_| g.f32()).collect();
            let (a, b) = (dot_i8_f32(&w, &x), dot_i8_f32_scalar(&w, &x));
            assert!(close(a, b), "k={k}: simd {a} vs scalar {b}");
        }
    }

    #[test]
    fn linear_matches_naive() {
        let mut g = Lcg(2);
        for (m, n, k, chunk) in [(1, 100, 33, 64), (1, 1000, 1536, 7), (3, 130, 64, 16), (5, 64, 100, 1)] {
            let x: Vec<f32> = (0..m * k).map(|_| g.f32()).collect();
            let q: Vec<i8> = (0..n * k).map(|_| g.i8()).collect();
            let s: Vec<f32> = (0..n).map(|_| g.f32().abs() / 127.0).collect();
            let mut out = vec![0.0; m * n];
            int8_linear(&x, m, &q, &s, n, k, &mut out, chunk);
            for i in 0..m {
                for r in 0..n {
                    let want = s[r] * dot_i8_f32_scalar(&q[r * k..(r + 1) * k], &x[i * k..(i + 1) * k]);
                    assert!(close(out[i * n + r], want), "m={m} n={n} k={k} [{i},{r}]");
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "q must be [n, k]")]
    fn rejects_wrong_shapes() {
        let mut out = vec![0.0; 2];
        int8_linear(&[0.0; 4], 1, &[0; 7], &[1.0; 2], 2, 4, &mut out, 64);
    }
}
