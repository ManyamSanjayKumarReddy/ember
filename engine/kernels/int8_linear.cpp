// W8A16 linear layer: int8 weights, float32 activations.
//
//     out[m, n] = scale[n] * sum_k x[m, k] * q[n, k]
//
// Two strategies, chosen by the number of input rows M:
//   M == 1 (decode): memory-bound. Stream each int8 weight row once, widen to
//                    float in registers, multiply-add with x. Hand-written AVX2.
//   M  > 1 (prefill): compute-bound. Convert a cache-sized tile of weight rows
//                    to float32 and let the optimized BLAS (MKL) do the matmul.

#include <torch/extension.h>
#include <ATen/Parallel.h>
#include <immintrin.h>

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

}  // namespace

torch::Tensor int8_linear(torch::Tensor x, torch::Tensor q, torch::Tensor scale) {
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == torch::kFloat32, "x must be [M, K] float32");
    TORCH_CHECK(q.dim() == 2 && q.scalar_type() == torch::kInt8, "q must be [N, K] int8");
    TORCH_CHECK(scale.scalar_type() == torch::kFloat32, "scale must be float32");
    TORCH_CHECK(x.size(1) == q.size(1), "K mismatch");
    x = x.contiguous();
    q = q.contiguous();
    scale = scale.contiguous();

    const int64_t M = x.size(0), K = x.size(1), N = q.size(0);
    const int8_t* qp = q.data_ptr<int8_t>();
    const float* sp = scale.data_ptr<float>();

    if (M == 1) {
        // ---- Decode path: one dot product per output, split across threads.
        auto out = torch::empty({1, N}, x.options());
        const float* xp = x.data_ptr<float>();
        float* op = out.data_ptr<float>();
        // grain size 16: each task handles at least 16 rows, so the
        // per-task scheduling cost stays small compared to the work.
        at::parallel_for(0, N, 16, [&](int64_t begin, int64_t end) {
            for (int64_t n = begin; n < end; ++n)
                op[n] = sp[n] * dot_i8_f32(qp + n * K, xp, K);
        });
        return out;
    }

    // ---- Prefill path: tile-wise dequantize + BLAS.
    // We compute out^T ([N, M]) so each tile's result is a contiguous block of rows.
    constexpr int64_t TILE = 256;
    auto outT = torch::empty({N, M}, x.options());
    auto tile = torch::empty({TILE, K}, x.options());
    float* tp = tile.data_ptr<float>();
    auto xT = x.t();
    for (int64_t n0 = 0; n0 < N; n0 += TILE) {
        const int64_t n = std::min(TILE, N - n0);
        at::parallel_for(0, n, 8, [&](int64_t begin, int64_t end) {
            for (int64_t r = begin; r < end; ++r) {
                const int8_t* src = qp + (n0 + r) * K;
                float* dst = tp + r * K;
                const float s = sp[n0 + r];
                for (int64_t k = 0; k < K; ++k) dst[k] = static_cast<float>(src[k]) * s;
            }
        });
        auto dst = outT.narrow(0, n0, n);
        at::mm_out(dst, tile.narrow(0, 0, n), xT);   // [n, K] @ [K, M] -> [n, M]
    }
    return outT.t().contiguous();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("int8_linear", &int8_linear, "W8A16 linear: x[M,K] f32, q[N,K] i8, scale[N] f32");
}
