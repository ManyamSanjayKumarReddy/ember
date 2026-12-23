// Linear layer with MXFP4 weights (BUILD_LOG Step 104), float32 activations.
//
//     out[m, n] = sum_g 2^(e[n, g] - 127) * sum_{k in g} x[m, k] * value(code[n, k])       groups g of 32
//
// q: two codes per byte, the first in the low half. Twice every value is a small integer (0 1 2 3 4 6 8 12 and the
// negatives), so one byte shuffle looks up 16 codes. A row is unpacked once and used for all inputs while it is in L1;
// for many inputs (prompts) a tile of rows is unpacked and the BLAS multiplies (kernels/__init__.py).

#include <immintrin.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include "parallel.h"

namespace {

inline float two_to(int e) {                    // 2^(e - 128): the 1 extra undoes the doubled values
    if (e >= 2) {
        const uint32_t bits = static_cast<uint32_t>(e - 1) << 23;
        float f;
        std::memcpy(&f, &bits, 4);
        return f;
    }
    return std::ldexp(1.0f, e - 128);
}

void unpack_row(const uint8_t* q, const uint8_t* e, int64_t K, float* out) {
    const __m128i table = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i low = _mm_set1_epi8(15);
    for (int64_t g = 0; g < K / 32; ++g) {
        const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + g * 16));
        const __m128i lo = _mm_shuffle_epi8(table, _mm_and_si128(b, low));
        const __m128i hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(b, 4), low));
        const __m128i v[2] = {_mm_unpacklo_epi8(lo, hi), _mm_unpackhi_epi8(lo, hi)};
        const __m256 s = _mm256_set1_ps(two_to(e[g]));
        for (int j = 0; j < 4; ++j) {
            const __m128i part = j & 1 ? _mm_srli_si128(v[j / 2], 8) : v[j / 2];
            _mm256_storeu_ps(out + g * 32 + j * 8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(part)), s));
        }
    }
}

inline float dot(const float* w, const float* x, int64_t K) {       // K is a multiple of 32
    __m256 a[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int64_t k = 0; k < K; k += 32)
        for (int j = 0; j < 4; ++j)
            a[j] = _mm256_fmadd_ps(_mm256_loadu_ps(w + k + j * 8), _mm256_loadu_ps(x + k + j * 8), a[j]);
    alignas(32) float s[8];
    _mm256_store_ps(s, _mm256_add_ps(_mm256_add_ps(a[0], a[1]), _mm256_add_ps(a[2], a[3])));
    return s[0] + s[1] + s[2] + s[3] + s[4] + s[5] + s[6] + s[7];
}

}  // namespace

extern "C" void mxfp4_unpack(const uint8_t* q, const uint8_t* e, float* out, int64_t N, int64_t K) {
    parallel_for(N, 16, [=](int64_t a, int64_t b) {
        for (int64_t n = a; n < b; ++n) unpack_row(q + n * K / 2, e + n * K / 32, K, out + n * K);
    });
}

// out [N, M]
extern "C" void mxfp4_small(const float* x, const uint8_t* q, const uint8_t* e, float* out, int64_t M, int64_t N, int64_t K) {
    parallel_for(N, 16, [=](int64_t a, int64_t b) {
        float* row = static_cast<float*>(std::malloc(K * sizeof(float)));
        for (int64_t n = a; n < b; ++n) {
            unpack_row(q + n * K / 2, e + n * K / 32, K, row);
            for (int64_t m = 0; m < M; ++m) out[n * M + m] = dot(row, x + m * K, K);
        }
        std::free(row);
    });
}
