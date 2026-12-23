// Step 106: gpt-oss's experts on tensor cores (BUILD_LOG Step 106). Built into the same module as q4_marlin.cu.
//
//   y[to, N] = x[from, K] . W_expert[N, K]^T + b,   W in MXFP4: 4-bit floats, 32 neighbours along K share a power of two
//
// q: per expert, slice of 32 columns and group of 32 k, 32 lanes x 4 words, exactly q4_marlin.cu's order (its header has the
// map). e: per expert, slice and group 8 x 4 bytes [g][j], the scale of column 8j + g of the slice, so a lane finds the
// scales of its four words in one 32-bit word.
//
// A code (sign, 2 bits exponent, 1 bit fraction) with its bits at the matching places of a bf16 is the value times 2^-126,
// 0.5 included, which has no leading 1 there. Times 2^(e - 65) it is the weight times 2^-64, exactly; the sums get the
// 2^64 back. Good for e from 65 to 192 (engine/mxfp4.py checks it).
//
// GLU: columns 2j and 2j + 1 are gate and up of hidden unit j. They end up in the same lane, which writes the gated unit.

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cstdint>
#include "tensor_core.cuh"

namespace {

constexpr float BACK = 18446744073709551616.f;  // 2^64

// Fragment register i of a word: two weights of one column, times 2^-64. s: the scale's bf16 bits, twice.
__device__ __forceinline__ uint32_t weights(uint32_t w, int i, uint32_t s) {
  const uint32_t v = w << (12 - 4 * i);
  const uint32_t h = (v & 0x80008000u) | ((v >> 6) & 0x01C001C0u);
  uint32_t r;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(h), "r"(s), "r"(0u));
  return r;
}

__device__ __forceinline__ float glu(float g, float u, float limit) {
  g = fminf(g, limit);
  u = fminf(fmaxf(u, -limit), limit);
  return g / (1.f + __expf(-1.702f * g)) * (u + 1.f);
}

// ------------------------------------------------------------------------------------------------ many rows
// A warp holds MT * 16 rows x NT * 8 columns, a block WM x WN warps; STAGES chunks of GPC * 32 k are on their way at once.
template <int MT, int NT, int STAGES, int GPC, int WM, int WN>
struct Shape {
  static constexpr int BM = WM * MT * 16, BN = WN * NT * 8, KC = GPC * 32, APAD = KC + 8, SLICES = BN / 32;
  static constexpr int A_BYTES = BM * APAD * 2, W_BYTES = SLICES * GPC * 512, S_BYTES = SLICES * GPC * 32;
  static constexpr int STAGE_BYTES = A_BYTES + W_BYTES + S_BYTES;
  static constexpr int SMEM = STAGES * STAGE_BYTES + BM * 4;  // + the row numbers of x
};

// Block (tile, BN columns). tiles[t] = (expert, first pair, pairs); pair i reads row from[i] of x and writes row to[i] of y.
template <int MT, int NT, int STAGES, int GPC, int WM, int WN, bool GLU>
__global__ void __launch_bounds__(WM * WN * 32) mx_mm_kernel(
    const __nv_bfloat16* __restrict__ x, const uint4* __restrict__ qp, const uint4* __restrict__ ep,
    const __nv_bfloat16* __restrict__ bias, void* __restrict__ y, const int* __restrict__ tiles,
    const int* __restrict__ from, const int* __restrict__ to, const float* __restrict__ p, float limit, int N, int K) {
  using L = Shape<MT, NT, STAGES, GPC, WM, WN>;
  constexpr int THREADS = WM * WN * 32, BM = L::BM, KC = L::KC, APAD = L::APAD, SLICES = L::SLICES, WPS = 4 / NT;
  static_assert(L::BN % 32 == 0 && WN % WPS == 0, "a block holds whole 32-column slices");
  static_assert(L::STAGE_BYTES % 16 == 0 && KC % 8 == 0, "alignment");

  const int* tile = tiles + 3 * blockIdx.x;
  const int expert = tile[0], first = tile[1], count = tile[2];
  if (count <= 0) return;

  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int NG = K / 32, NCH = (NG + GPC - 1) / GPC, slices = N / 32;
  const int wm = warp / WN, wn = warp % WN, arow = wm * MT * 16;
  const int slice_local = wn / WPS, word_off = (wn % WPS) * NT, slice0 = blockIdx.y * SLICES, slice = slice0 + slice_local;
  const int tiles16 = slice < slices ? min(MT, max(0, (count - arow + 15) / 16)) : 0;  // 16-row parts with any row in them
  const int rows16 = min(BM, (count + 15) / 16 * 16);                                  // rows worth loading (or zeroing)
  const size_t w0 = (size_t)expert * slices * NG;
  int* rows = reinterpret_cast<int*>(smem + STAGES * L::STAGE_BYTES);
  for (int r = tid; r < BM; r += THREADS) rows[r] = r < count ? from[first + r] : -1;
  __syncthreads();

  auto load = [&](int c, int s) {
    unsigned char* base = smem + s * L::STAGE_BYTES;
    for (int i = tid; i < rows16 * (KC / 8); i += THREADS) {
      const int r = i / (KC / 8), k = c * KC + i % (KC / 8) * 8, row = rows[r];
      const bool ok = row >= 0 && k < K;
      cp_async16(base + (r * APAD + i % (KC / 8) * 8) * 2, x + (ok ? (size_t)row * K + k : 0), ok);
    }
#pragma unroll
    for (int i = tid; i < SLICES * GPC * 32; i += THREADS) {
      const int sl = slice0 + i / (GPC * 32), g = c * GPC + i / 32 % GPC;
      const bool ok = sl < slices && g < NG;
      cp_async16(base + L::A_BYTES + i * 16, qp + (ok ? (w0 + (size_t)sl * NG + g) * 32 + i % 32 : 0), ok);
    }
#pragma unroll
    for (int i = tid; i < SLICES * GPC * 2; i += THREADS) {
      const int sl = slice0 + i / (GPC * 2), g = c * GPC + i / 2 % GPC;
      const bool ok = sl < slices && g < NG;
      cp_async16(base + L::A_BYTES + L::W_BYTES + i * 16, ep + (ok ? (w0 + (size_t)sl * NG + g) * 2 + i % 2 : 0), ok);
    }
  };

  float acc[MT][NT][4];
#pragma unroll
  for (int a = 0; a < MT; ++a)
#pragma unroll
    for (int b = 0; b < NT; ++b)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[a][b][i] = 0.f;

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < NCH) load(s, s);
    cp_async_commit();
  }
  for (int c = 0; c < NCH; ++c) {
    cp_async_wait<STAGES - 2>();
    __syncthreads();  // chunk c is in shared memory; everyone is done with chunk c-1's place
    if (c + STAGES - 1 < NCH) load(c + STAGES - 1, (c + STAGES - 1) % STAGES);
    cp_async_commit();
    if (tiles16 == 0) continue;
    const unsigned char* base = smem + c % STAGES * L::STAGE_BYTES;
    const __nv_bfloat16* As = reinterpret_cast<const __nv_bfloat16*>(base) + (arow + (lane & 15)) * APAD + (lane >> 4) * 8;
    const uint32_t* Ws = reinterpret_cast<const uint32_t*>(base + L::A_BYTES) + (slice_local * GPC * 32 + lane) * 4 + word_off;
    const uint32_t* Ss = reinterpret_cast<const uint32_t*>(base + L::A_BYTES + L::W_BYTES) + slice_local * GPC * 8 + (lane >> 2);
    uint32_t af[2][MT][4];
#pragma unroll
    for (int a = 0; a < MT; ++a)
      if (a < tiles16) ldmatrix_x4(af[0][a], As + a * 16 * APAD);
#pragma unroll
    for (int kk = 0; kk < 2 * GPC; ++kk) {
      const int gi = kk >> 1, cur = kk & 1;
      if (kk + 1 < 2 * GPC) {  // the next inputs, before this product (Step 89b)
#pragma unroll
        for (int a = 0; a < MT; ++a)
          if (a < tiles16) ldmatrix_x4(af[cur ^ 1][a], As + a * 16 * APAD + (kk + 1) * 16);
      }
      const uint32_t e4 = Ss[gi * 8];
#pragma unroll
      for (int b = 0; b < NT; ++b) {
        const uint32_t w = Ws[gi * 128 + b], s = ((e4 >> (8 * (word_off + b)) & 255u) + 62u) * 0x00800080u;
        const uint32_t b0 = weights(w, 2 * cur, s), b1 = weights(w, 2 * cur + 1, s);
#pragma unroll
        for (int a = 0; a < MT; ++a)
          if (a < tiles16) mma_bf16(acc[a][b], af[cur][a], b0, b1);
      }
    }
  }
  cp_async_wait<0>();

  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int b = 0; b < NT; ++b) {
    if (tiles16 == 0) break;
    const int col = slice * 32 + (word_off + b) * 8 + 2 * t;
    const float b0 = __bfloat162float(bias[(size_t)expert * N + col]), b1 = __bfloat162float(bias[(size_t)expert * N + col + 1]);
#pragma unroll
    for (int a = 0; a < MT; ++a)
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int r = arow + a * 16 + half * 8 + g;
        if (r >= count) continue;
        const size_t dst = to[first + r];
        const float v0 = acc[a][b][2 * half] * BACK + b0, v1 = acc[a][b][2 * half + 1] * BACK + b1;
        if constexpr (GLU) {
          reinterpret_cast<__nv_bfloat16*>(y)[dst * (N / 2) + col / 2] = __float2bfloat16(glu(v0, v1, limit));
        } else {
          *reinterpret_cast<float2*>(reinterpret_cast<float*>(y) + dst * N + col) = make_float2(v0 * p[dst], v1 * p[dst]);
        }
      }
  }
}

template <int MT, int NT, int STAGES, int GPC, int WM, int WN>
void launch_mm(const torch::Tensor& x, const torch::Tensor& q, const torch::Tensor& e, const torch::Tensor& b,
               torch::Tensor& y, const torch::Tensor& tiles, const torch::Tensor& from, const torch::Tensor& to,
               const torch::Tensor& p, float limit, bool is_glu) {
  using L = Shape<MT, NT, STAGES, GPC, WM, WN>;
  const int N = q.size(1), K = q.size(2) * 2;
  auto k = is_glu ? mx_mm_kernel<MT, NT, STAGES, GPC, WM, WN, true> : mx_mm_kernel<MT, NT, STAGES, GPC, WM, WN, false>;
  static bool set[2] = {false, false};
  if (!set[is_glu]) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, L::SMEM));
    set[is_glu] = true;
  }
  const dim3 grid(tiles.size(0), (N + L::BN - 1) / L::BN);
  k<<<grid, WM * WN * 32, L::SMEM, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const uint4*>(q.data_ptr()),
      reinterpret_cast<const uint4*>(e.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()), y.data_ptr(),
      tiles.data_ptr<int>(), from.data_ptr<int>(), to.data_ptr<int>(), p.data_ptr<float>(), limit, N, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ------------------------------------------------------------------------------------------------ one row at a time
// Block (pair, slice). Memory sets the speed here, and enough readers have to be on their way: WARPS warps share a slice, each
// with its part of the groups, UN of them (512 bytes each) per loop step. Programs of different pairs start side by side.
template <int WARPS, int UN, bool GLU>
__global__ void __launch_bounds__(WARPS * 32) mx_mv_kernel(
    const __nv_bfloat16* __restrict__ x, const uint4* __restrict__ qp, const uint32_t* __restrict__ ep,
    const __nv_bfloat16* __restrict__ bias, void* __restrict__ y, const int64_t* __restrict__ experts,
    const float* __restrict__ p, float limit, int top_k, int N, int K) {
  __shared__ float parts[WARPS * 32];
  const int pair = blockIdx.x, slice = blockIdx.y, NG = K / 32, share = (NG + WARPS - 1) / WARPS;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const size_t expert = experts[pair], w0 = (expert * (N / 32) + slice) * NG;
  const uint32_t* row = reinterpret_cast<const uint32_t*>(x + (size_t)(GLU ? pair / top_k : pair) * K);  // down reads h, a row per pair
  const int g0 = warp * share, g1 = min(NG, g0 + share);
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
  for (int gr = g0; gr < g1; gr += UN) {
    uint4 w[UN];
    uint32_t e4[UN];
#pragma unroll
    for (int u = 0; u < UN; ++u) {
      const size_t at = w0 + min(gr + u, g1 - 1);
      asm volatile("ld.global.L1::evict_first.v4.u32 {%0,%1,%2,%3}, [%4];\n"  // read once: first to leave the cache
                   : "=r"(w[u].x), "=r"(w[u].y), "=r"(w[u].z), "=r"(w[u].w) : "l"(qp + at * 32 + lane));
      e4[u] = ep[at * 8 + g];
    }
#pragma unroll
    for (int u = 0; u < UN; ++u) {
      if (gr + u >= g1) break;
      float xv[8];  // the inputs of nibbles 0 to 7
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t two = row[(gr + u) * 16 + t + 4 * i];
        xv[i] = __uint_as_float(two << 16);
        xv[i + 4] = __uint_as_float(two & 0xffff0000u);
      }
      const uint32_t ws[4] = {w[u].x, w[u].y, w[u].z, w[u].w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float dot = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const uint32_t v = ws[j] << (28 - 4 * i);
          dot += __uint_as_float((v & 0x80000000u) | ((v >> 6) & 0x01C00000u)) * xv[i];
        }
        acc[j] += dot * __uint_as_float(((e4[u] >> (8 * j) & 255u) + 62u) << 23);
      }
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {  // the four lanes of a column
    acc[j] += __shfl_xor_sync(0xffffffffu, acc[j], 1);
    acc[j] += __shfl_xor_sync(0xffffffffu, acc[j], 2);
  }
  parts[tid] = acc[t];  // of the four columns it knows, a lane goes on with one
  __syncthreads();
  if (warp != 0) return;
  float v = 0.f;
#pragma unroll
  for (int o = 0; o < WARPS; ++o) v += parts[lane + 32 * o];
  const int col = slice * 32 + 8 * t + g;
  v = v * BACK + __bfloat162float(bias[expert * N + col]);
  if constexpr (GLU) {
    const float up = __shfl_xor_sync(0xffffffffu, v, 4);
    if ((g & 1) == 0) reinterpret_cast<__nv_bfloat16*>(y)[(size_t)pair * (N / 2) + col / 2] = __float2bfloat16(glu(v, up, limit));
  } else {
    reinterpret_cast<float*>(y)[(size_t)pair * N + col] = v * p[pair];
  }
}

// ------------------------------------------------------------------------------------------------ the order of the pairs
// A counting sort. Block (expert): 4 warps walk through a quarter of all pairs each, twice: how many belong to smaller experts and
// how many to this one; then every pair of this expert to its place. order[place] = pair, token[place] = whose it is.
__global__ void __launch_bounds__(128) mx_sort_kernel(const int64_t* __restrict__ which, int* __restrict__ order,
    int* __restrict__ token, int* __restrict__ counts, int* __restrict__ first, int P, int top_k) {
  __shared__ int less[4], mine[4];
  const int expert = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, part = (P + 127) / 128 * 32;
  const int begin = min(P, warp * part), end = min(P, begin + part);
  int l = 0, n = 0;
  for (int i = begin; i < end; i += 32) {
    const int e = i + lane < end ? (int)which[i + lane] : 1 << 20;
    l += __popc(__ballot_sync(0xffffffffu, e < expert));
    n += __popc(__ballot_sync(0xffffffffu, e == expert));
  }
  if (lane == 0) { less[warp] = l; mine[warp] = n; }
  __syncthreads();
  const int before = less[0] + less[1] + less[2] + less[3];
  int place = before;
  for (int w = 0; w < warp; ++w) place += mine[w];
  if (threadIdx.x == 0) { counts[expert] = mine[0] + mine[1] + mine[2] + mine[3]; first[expert] = before; }
  for (int i = begin; i < end; i += 32) {
    const bool is = i + lane < end && which[i + lane] == expert;
    const uint32_t mask = __ballot_sync(0xffffffffu, is);
    if (is) {
      const int at = place + __popc(mask & ((1u << lane) - 1u));
      order[at] = i + lane;
      token[at] = (i + lane) / top_k;
    }
    place += __popc(mask);
  }
}

void check(const torch::Tensor& x, const torch::Tensor& q, const torch::Tensor& e, const torch::Tensor& b,
           const torch::Tensor& y, bool is_glu) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.is_contiguous() && x.dim() == 2, "x: bf16 [rows, K]");
  TORCH_CHECK(q.dim() == 3 && q.is_contiguous() && e.is_contiguous() && q.size(1) % 32 == 0 && q.size(2) * 2 == x.size(1) &&
              x.size(1) % 32 == 0 && e.numel() * 16 == q.numel(), "q: uint8 [experts, N, K / 2], e: uint8 [experts, N, K / 32]");
  TORCH_CHECK(b.scalar_type() == torch::kBFloat16 && b.is_contiguous(), "b: bf16 [experts, N]");
  TORCH_CHECK(y.is_contiguous() && y.scalar_type() == (is_glu ? torch::kBFloat16 : torch::kFloat32), "y");
}

}  // namespace

// The configurations: engine/gpu_mxfp4.py lists the same ones, in this order. Step 106 also measured 64 and 256 columns for few
// rows, 96 and 128 rows, more stages and smaller chunks: slower or the same.
void mx_mm(torch::Tensor x, torch::Tensor q, torch::Tensor e, torch::Tensor b, torch::Tensor y, torch::Tensor tiles,
           torch::Tensor from, torch::Tensor to, torch::Tensor p, double limit, int64_t cfg, bool is_glu) {
  check(x, q, e, b, y, is_glu);
  const c10::cuda::CUDAGuard guard(x.device());
#define CASE(i, ...) case i: launch_mm<__VA_ARGS__>(x, q, e, b, y, tiles, from, to, p, limit, is_glu); break
  switch (cfg) {               // rows x columns of a block, warps, stages
    CASE(0, 1, 4, 3, 2, 1, 4);   // 16 x 128, 4, 3
    CASE(1, 2, 4, 3, 2, 1, 4);   // 32 x 128, 4, 3
    CASE(2, 2, 4, 3, 2, 1, 8);   // 32 x 256, 8, 3
    CASE(3, 4, 4, 2, 2, 1, 4);   // 64 x 128, 4, 2
    CASE(4, 4, 4, 2, 2, 1, 8);   // 64 x 256, 8, 2
    default: TORCH_CHECK(false, "unknown configuration ", cfg);
  }
#undef CASE
}

void mx_mv(torch::Tensor x, torch::Tensor q, torch::Tensor e, torch::Tensor b, torch::Tensor y, torch::Tensor experts,
           torch::Tensor p, double limit, int64_t top_k, bool is_glu) {
  check(x, q, e, b, y, is_glu);
  TORCH_CHECK(experts.scalar_type() == torch::kInt64 && experts.is_contiguous(), "experts: int64 [pairs]");
  const c10::cuda::CUDAGuard guard(x.device());
  auto k = is_glu ? mx_mv_kernel<4, 4, true> : mx_mv_kernel<4, 4, false>;
  const int N = q.size(1), K = q.size(2) * 2;
  k<<<dim3(experts.numel(), N / 32), 128, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const uint4*>(q.data_ptr()),
      reinterpret_cast<const uint32_t*>(e.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()), y.data_ptr(),
      experts.data_ptr<int64_t>(), p.data_ptr<float>(), (float)limit, (int)top_k, N, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void mx_sort(torch::Tensor which, torch::Tensor order, torch::Tensor token, torch::Tensor counts, torch::Tensor first, int64_t top_k) {
  TORCH_CHECK(which.is_cuda() && which.scalar_type() == torch::kInt64 && which.is_contiguous(), "which: int64 [pairs]");
  const c10::cuda::CUDAGuard guard(which.device());
  mx_sort_kernel<<<counts.numel(), 128, 0, c10::cuda::getCurrentCUDAStream()>>>(which.data_ptr<int64_t>(), order.data_ptr<int>(),
      token.data_ptr<int>(), counts.data_ptr<int>(), first.data_ptr<int>(), (int)which.numel(), (int)top_k);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
