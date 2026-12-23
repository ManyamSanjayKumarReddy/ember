// Linear layer with MXFP4 weights (BUILD_LOG Step 104), float32 activations.
//
//     out[m, n] = sum_g 2^(e[n, g] - 127) * sum_{k in g} x[m, k] * value(code[n, k])       groups g of 32
//
// q: two codes per byte, the first in the low half. Twice every value is a small integer (0 1 2 3 4 6 8 12 and the
// negatives), so one byte shuffle looks up 16 codes. A row is unpacked once and used for all inputs while it is in L1;
// for many inputs (prompts) a tile of rows is unpacked and the BLAS multiplies.

#include <torch/extension.h>
#include <ATen/Parallel.h>
#include <immintrin.h>
#include <cstring>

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

torch::Tensor mxfp4_unpack(torch::Tensor q, torch::Tensor e) {
    TORCH_CHECK(q.is_contiguous() && e.is_contiguous() && q.size(1) == 16 * e.size(1), "q [N, K/2], e [N, K/32]");
    const int64_t N = q.size(0), K = 2 * q.size(1);
    auto out = torch::empty({N, K}, torch::kFloat32);
    float* op = out.data_ptr<float>();
    const uint8_t *qp = q.data_ptr<uint8_t>(), *ep = e.data_ptr<uint8_t>();
    at::parallel_for(0, N, 16, [&](int64_t a, int64_t b) {
        for (int64_t n = a; n < b; ++n) unpack_row(qp + n * K / 2, ep + n * K / 32, K, op + n * K);
    });
    return out;
}

torch::Tensor mxfp4_linear(torch::Tensor x, torch::Tensor q, torch::Tensor e) {
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == torch::kFloat32, "x must be [M, K] float32");
    TORCH_CHECK(q.is_contiguous() && e.is_contiguous() && 2 * q.size(1) == x.size(1) && 32 * e.size(1) == x.size(1),
                "q [N, K/2], e [N, K/32]");
    x = x.contiguous();
    const int64_t M = x.size(0), K = x.size(1), N = q.size(0);
    auto outT = torch::empty({N, M}, torch::kFloat32);
    if (M > 16) {
        constexpr int64_t TILE = 256;
        auto xT = x.t();
        for (int64_t n0 = 0; n0 < N; n0 += TILE) {
            const int64_t n = std::min(TILE, N - n0);
            auto dst = outT.narrow(0, n0, n);
            at::mm_out(dst, mxfp4_unpack(q.narrow(0, n0, n), e.narrow(0, n0, n)), xT);
        }
        return outT.t().contiguous();
    }
    const float* xp = x.data_ptr<float>();
    float* op = outT.data_ptr<float>();
    const uint8_t *qp = q.data_ptr<uint8_t>(), *ep = e.data_ptr<uint8_t>();
    at::parallel_for(0, N, 16, [&](int64_t a, int64_t b) {
        std::vector<float> row(K);
        for (int64_t n = a; n < b; ++n) {
            unpack_row(qp + n * K / 2, ep + n * K / 32, K, row.data());
            for (int64_t m = 0; m < M; ++m) op[n * M + m] = dot(row.data(), xp + m * K, K);
        }
    });
    return outT.t().contiguous();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("linear", &mxfp4_linear, "x [M, K] f32, q uint8 [N, K/2], e uint8 [N, K/32] -> [M, N]");
    m.def("unpack", &mxfp4_unpack, "q uint8 [N, K/2], e uint8 [N, K/32] -> f32 [N, K]");
}
