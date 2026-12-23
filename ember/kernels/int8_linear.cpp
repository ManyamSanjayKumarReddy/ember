// W8A16 linear layer: int8 weights, float32 activations.
//
//     out[m, n] = scale[n] * sum_k x[m, k] * q[n, k]
//
// Two strategies, chosen by the number of input rows M:
//   M == 1 (decode): memory-bound. Stream each int8 weight row once, widen to
//                    float in registers, multiply-add with x. Hand-written AVX2.
//   M <= SMALL_M (a few sequences decoding together, short prefills): read each
//                    int8 weight row once, apply it to all M inputs while it's
//                    hot in cache (BUILD_LOG Step 21).
//   M  > SMALL_M (long prefill): compute-bound. int8_unpack converts a cache-sized tile
//                    of weight rows to float32, PyTorch's BLAS multiplies (kernels/__init__.py).
//
// Plain C functions, called with ctypes (Step 116): one file for every PyTorch and Python version.

#include <immintrin.h>
#include "parallel.h"

GompParallel gomp_parallel = nullptr;
OmpInt omp_threads = nullptr, omp_id = nullptr, omp_most = nullptr;

extern "C" void ember_openmp(GompParallel parallel, OmpInt threads, OmpInt id, OmpInt most) {
    omp_threads = threads, omp_id = id, omp_most = most, gomp_parallel = parallel;
}

namespace {

// Horizontal sum of the 8 floats in an AVX register.
inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// Widen 8 int8 values (the low 8 bytes of a 128-bit register) to 8 floats.
inline __m256 i8x8_to_f32(__m128i v) {
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
}

// dot(q_row, x) for one weight row of length K.
inline float dot_i8_f32(const int8_t* w, const float* x, int64_t K) {
    // Four independent accumulators: an FMA takes ~4 cycles to finish, so with
    // a single accumulator each FMA would wait for the previous one.
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    int64_t k = 0;
    for (; k + 32 <= K; k += 32) {
        __m256i w32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + k)); // 32 x int8
        __m128i lo = _mm256_castsi256_si128(w32);
        __m128i hi = _mm256_extracti128_si256(w32, 1);
        a0 = _mm256_fmadd_ps(i8x8_to_f32(lo),                   _mm256_loadu_ps(x + k),      a0);
        a1 = _mm256_fmadd_ps(i8x8_to_f32(_mm_srli_si128(lo, 8)), _mm256_loadu_ps(x + k + 8),  a1);
        a2 = _mm256_fmadd_ps(i8x8_to_f32(hi),                   _mm256_loadu_ps(x + k + 16), a2);
        a3 = _mm256_fmadd_ps(i8x8_to_f32(_mm_srli_si128(hi, 8)), _mm256_loadu_ps(x + k + 24), a3);
    }
    float sum = hsum(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    for (; k < K; ++k) sum += static_cast<float>(w[k]) * x[k];   // leftover tail
    return sum;
}

// dot(q_row, x[m]) for MB input rows at once. The int8 -> float conversion of
// each 8 weights is done once and reused for all MB rows; MB independent
// accumulators keep the FMA units busy. Templated so the compiler fully
// unrolls the m-loop and keeps all accumulators in registers (AVX2 has 16).
template <int MB>
inline void dot_i8_f32_rows(const int8_t* w, const float* x, int64_t K, float* out) {
    __m256 acc[MB];
    for (int m = 0; m < MB; ++m) acc[m] = _mm256_setzero_ps();
    int64_t k = 0;
    for (; k + 8 <= K; k += 8) {
        const __m256 wf = i8x8_to_f32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + k)));
        for (int m = 0; m < MB; ++m)
            acc[m] = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x + m * K + k), acc[m]);
    }
    for (int m = 0; m < MB; ++m) {
        float sum = hsum(acc[m]);
        for (int64_t kk = k; kk < K; ++kk) sum += static_cast<float>(w[kk]) * x[m * K + kk];
        out[m] = sum;
    }
}

void dot_rows_dispatch(int mb, const int8_t* w, const float* x, int64_t K, float* out) {
    switch (mb) {
        case 1: dot_i8_f32_rows<1>(w, x, K, out); break;
        case 2: dot_i8_f32_rows<2>(w, x, K, out); break;
        case 3: dot_i8_f32_rows<3>(w, x, K, out); break;
        case 4: dot_i8_f32_rows<4>(w, x, K, out); break;
        case 5: dot_i8_f32_rows<5>(w, x, K, out); break;
        case 6: dot_i8_f32_rows<6>(w, x, K, out); break;
        case 7: dot_i8_f32_rows<7>(w, x, K, out); break;
        default: dot_i8_f32_rows<8>(w, x, K, out); break;
    }
}

}  // namespace

// out [N, M]: transposed, so that each weight row writes one piece of memory.
extern "C" void int8_small(const float* x, const int8_t* q, const float* scale, float* out, int64_t M, int64_t N, int64_t K) {
    parallel_for(N, 16, [=](int64_t begin, int64_t end) {
        for (int64_t n = begin; n < end; ++n) {
            const int8_t* w = q + n * K;       // K bytes: stays in L1 across row groups
            float* o = out + n * M;
            for (int64_t m0 = 0; m0 < M; m0 += 8) {
                const int mb = static_cast<int>(M - m0 < 8 ? M - m0 : 8);
                dot_rows_dispatch(mb, w, x + m0 * K, K, o + m0);
                for (int j = 0; j < mb; ++j) o[m0 + j] *= scale[n];
            }
        }
    });
}

// Decode path: one dot product per output, split across threads. Grain 16: each task handles at least 16 rows, so
// the per-task scheduling cost stays small compared to the work.
extern "C" void int8_one(const float* x, const int8_t* q, const float* scale, float* out, int64_t N, int64_t K) {
    parallel_for(N, 16, [=](int64_t begin, int64_t end) {
        for (int64_t n = begin; n < end; ++n) out[n] = scale[n] * dot_i8_f32(q + n * K, x, K);
    });
}

// Weight rows as float32: out [N, K].
extern "C" void int8_unpack(const int8_t* q, const float* scale, float* out, int64_t N, int64_t K) {
    parallel_for(N, 8, [=](int64_t begin, int64_t end) {
        for (int64_t r = begin; r < end; ++r) {
            const int8_t* src = q + r * K;
            float* dst = out + r * K;
            const float s = scale[r];
            for (int64_t k = 0; k < K; ++k) dst[k] = static_cast<float>(src[k]) * s;
        }
    });
}
