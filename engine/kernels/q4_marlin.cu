// Step 82: Ember's Marlin-style 4-bit matmul (BUILD_LOG Step 82, CONCEPTS "Tensor core instructions by hand").
//
//   y[M, N] = x[M, K] . W[N, K]^T,   W in groups of 32 along K: w = q*s + m (q 4-bit, s and m fp16)
//
// The weights are pre-shuffled once (engine/q4_marlin.py, `shuffle`) into mma.sync.m16n8k16's B fragment order:
// for each slice of 32 output columns and each group of 32 k, lane l of a warp holds 16 bytes (4 words). Word j is
// column tile j (columns 8j..8j+7 of the slice); the lane's column in it is l/4, and with t = l%4 its 8 nibbles are
//   slot i   (bits 4i..4i+3)    = q[k = P_i]      slot i+4 (bits 16+4i..) = q[k = P_i + 1]
//   P = (2t, 2t+8, 16+2t, 24+2t)                 (k within the group)
// so ((w >> 4i) & 0x000F000F) | 0x43004300 is the bf16 pair (128+q[P_i], 128+q[P_i+1]): fragment register i
// (i = 0, 1: the group's first k16 half, b0 and b1; i = 2, 3: its second half).
//
// Scale after the dot, per group, in float32: the group's two mma results go into `tmp`, then
//   acc += s * tmp + m * xsum        (xsum[row, group] = sum of x over the group, computed by the caller)
// Split-K (out float32 [splits, M, N]): each split writes its partial sums to its own slice; the caller adds the
// slices in a fixed order and the bias (deterministic, unlike atomic adds: Step 82b).
//
// Step 89: FOLD configurations turn each weight into its bf16 value s*q + m in registers before the mma (Marlin's
// way: one bf16 rounding per weight, as an unpacked matrix has), so the tensor cores accumulate straight into
// `acc`: no per-group float32 pass, no `tmp`, no xsum. And a block's warps can tile rows as well as columns
// (WM x WN warps): each warp then owns MT*16 rows x NT*8 columns of the block's tile.

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {


__device__ __forceinline__ uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// 16-byte global -> shared copy that does not wait; valid = false fills the 16 bytes with zeros.
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool valid) {
  int n = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(dst)), "l"(src), "r"(n));
}
// 8-byte variant (the row sums when a chunk holds 2 groups); .ca: the 8-byte form must go through L1.
__device__ __forceinline__ void cp_async8(void* dst, const void* src, bool valid) {
  int n = valid ? 8 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(smem_addr(dst)), "l"(src), "r"(n));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_addr(p)));
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Fragment register i of a shuffled word: the bf16 pair (q, q') (exact: 128 + q, minus 128).
__device__ __forceinline__ uint32_t dequant(uint32_t w, int i) {
  uint32_t v = ((w >> (4 * i)) & 0x000F000Fu) | 0x43004300u;
  __nv_bfloat162 h = *reinterpret_cast<__nv_bfloat162*>(&v);
  h = __hsub2(h, __nv_bfloat162(__float2bfloat16(128.f), __float2bfloat16(128.f)));
  return *reinterpret_cast<uint32_t*>(&h);
}

// Step 89 (FOLD): the bf16 pair (s*q + m, s*q' + m) of the same column; q - 128 is exact, then one fma.
__device__ __forceinline__ uint32_t dequant_fold(uint32_t w, int i, __nv_bfloat162 s, __nv_bfloat162 m) {
  uint32_t v = ((w >> (4 * i)) & 0x000F000Fu) | 0x43004300u;
  __nv_bfloat162 h = *reinterpret_cast<__nv_bfloat162*>(&v);
  h = __hsub2(h, __nv_bfloat162(__float2bfloat16(128.f), __float2bfloat16(128.f)));
  h = __hfma2(h, s, m);
  return *reinterpret_cast<uint32_t*>(&h);
}

// Shared memory of one configuration (the kernel's layout, and what `launch` asks for).
template <int MT, int NT, int STAGES, int GPC, int WM, int WN, bool FOLD>
struct Layout {
  static constexpr int BM = WM * MT * 16, BN = WN * NT * 8, KC = GPC * 32, APAD = KC + 8;
  static constexpr int A_BYTES = BM * APAD * 2;
  static constexpr int W_BYTES = (BN / 32) * GPC * 32 * 16;
  static constexpr int S_BYTES = GPC * (BN / 2) * 8;
  static constexpr int X_BYTES = FOLD ? 0 : BM * GPC * 4;
  static constexpr int STAGE_BYTES = A_BYTES + W_BYTES + S_BYTES + X_BYTES;
  static constexpr int SMEM = STAGES * STAGE_BYTES;
};

// MT: 16-row tiles per warp; NT: 8-column tiles per warp (4: a warp owns a 32-column slice, 2: two warps share
// one); STAGES: cp.async pipeline depth; GPC: groups (32 k) per chunk; WM x WN warps (rows x columns, Step 89;
// before: 1 x 4); FOLD: scales applied to the weights before the mma (Step 89).
template <int MT, int NT, int STAGES, int GPC, int WM, int WN, bool FOLD, bool SPLIT>
__global__ void __launch_bounds__(WM * WN * 32) q4m_kernel(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ xsum, const uint4* __restrict__ wp,
    const uint2* __restrict__ sp, const __nv_bfloat16* __restrict__ bias, void* __restrict__ out, int M, int N,
    int K, int chunks_per_split) {
  using L = Layout<MT, NT, STAGES, GPC, WM, WN, FOLD>;
  constexpr int THREADS = WM * WN * 32;
  constexpr int BM = L::BM, BN = L::BN, KC = L::KC;
  constexpr int SLICES = BN / 32;
  constexpr int WPS = 4 / NT;  // warps per 32-column slice
  constexpr int APAD = L::APAD;  // shared row stride in bf16: +16 bytes, conflict-free ldmatrix
  constexpr int A_BYTES = L::A_BYTES, W_BYTES = L::W_BYTES, S_BYTES = L::S_BYTES;
  constexpr int STAGE_BYTES = L::STAGE_BYTES;
  static_assert(BN % 32 == 0 && WN % WPS == 0, "a block holds whole 32-column slices");
  static_assert(A_BYTES % 16 == 0 && STAGE_BYTES % 16 == 0, "alignment");
  static_assert(GPC == 2 || GPC == 4, "row sums are copied 8 or 16 bytes at a time");

  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int n_block = blockIdx.x, m0 = blockIdx.z * BM;
  const int NG = K / 32, NCH = NG / GPC;
  const int c_begin = blockIdx.y * chunks_per_split;
  const int c_end = min(NCH, c_begin + chunks_per_split);
  const int wm = warp / WN, wn = warp % WN, arow = wm * MT * 16;  // this warp's rows within the block
  const int slice_local = wn / WPS, word_off = (wn % WPS) * NT;
  const int slice = n_block * SLICES + slice_local;
  const bool live = slice * 32 < N;

  auto stage_ptr = [&](int s) { return smem + s * STAGE_BYTES; };

  auto load = [&](int c, int s) {
    unsigned char* base = stage_ptr(s);
    __nv_bfloat16* As = reinterpret_cast<__nv_bfloat16*>(base);
    uint4* Ws = reinterpret_cast<uint4*>(base + A_BYTES);
    uint2* Ss = reinterpret_cast<uint2*>(base + A_BYTES + W_BYTES);
    float* Xs = reinterpret_cast<float*>(base + A_BYTES + W_BYTES + S_BYTES);
    const int k0 = c * KC;
#pragma unroll
    for (int i = tid; i < BM * (KC / 8); i += THREADS) {
      const int r = i / (KC / 8), cc = i % (KC / 8), row = m0 + r;
      const bool ok = row < M;
      cp_async16(As + r * APAD + cc * 8, x + (size_t)(ok ? row : 0) * K + k0 + cc * 8, ok);
    }
#pragma unroll
    for (int i = tid; i < SLICES * GPC * 32; i += THREADS) {
      const int sl = i / (GPC * 32), j = i % (GPC * 32), gs = n_block * SLICES + sl;
      const bool ok = gs * 32 < N;
      cp_async16(Ws + i, wp + ((size_t)(ok ? gs : 0) * NG + c * GPC) * 32 + j, ok);
    }
#pragma unroll
    for (int i = tid; i < GPC * (BN / 4); i += THREADS) {
      const int g = i / (BN / 4), j = i % (BN / 4), pair = n_block * (BN / 2) + j * 2;
      const bool ok = pair * 2 < N;
      cp_async16(Ss + g * (BN / 2) + j * 2, sp + (size_t)(c * GPC + g) * (N / 2) + (ok ? pair : 0), ok);
    }
    if constexpr (!FOLD) {
      for (int r = tid; r < BM; r += THREADS) {
        const int row = m0 + r;
        const bool ok = row < M;
        const float* src = xsum + (size_t)(ok ? row : 0) * NG + c * GPC;
        if constexpr (GPC == 4) cp_async16(Xs + r * GPC, src, ok);
        else cp_async8(Xs + r * GPC, src, ok);
      }
    }
  };

  float acc[MT][NT][4];
#pragma unroll
  for (int a = 0; a < MT; ++a)
#pragma unroll
    for (int b = 0; b < NT; ++b)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[a][b][e] = 0.f;

  const int g = lane >> 2, t = lane & 3;

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (c_begin + s < c_end) load(c_begin + s, s);
    cp_async_commit();
  }

  for (int c = c_begin; c < c_end; ++c) {
    cp_async_wait<STAGES - 2>();
    __syncthreads();  // chunk c is in shared memory; everyone is done with chunk c-1's buffer
    {
      const int cn = c + STAGES - 1;
      if (cn < c_end) load(cn, (cn - c_begin) % STAGES);
      cp_async_commit();
    }
    if (!live) continue;
    unsigned char* base = stage_ptr((c - c_begin) % STAGES);
    const __nv_bfloat16* As = reinterpret_cast<const __nv_bfloat16*>(base);
    const uint32_t* Ww = reinterpret_cast<const uint32_t*>(base + A_BYTES);
    const uint2* Ss = reinterpret_cast<const uint2*>(base + A_BYTES + W_BYTES);
    const float* Xs = reinterpret_cast<const float*>(base + A_BYTES + W_BYTES + S_BYTES);
    uint32_t afb[2][FOLD ? MT : 1][4];  // FOLD: A fragments, double-buffered across the chunk's k16 steps
    if constexpr (FOLD) {
#pragma unroll
      for (int a = 0; a < MT; ++a)
        ldmatrix_x4(afb[0][a], As + (arow + a * 16 + (lane & 15)) * APAD + (lane >> 4) * 8);
    }

#pragma unroll
    for (int gi = 0; gi < GPC; ++gi) {
      uint32_t w[NT];
      const uint32_t* wsrc = Ww + ((slice_local * GPC + gi) * 32 + lane) * 4 + word_off;
      if constexpr (NT == 4) {
        const uint4 v = *reinterpret_cast<const uint4*>(wsrc);
        w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
      } else {
        const uint2 v = *reinterpret_cast<const uint2*>(wsrc);
        w[0] = v.x; w[1] = v.y;
      }
      if constexpr (FOLD) {
        // this lane's B-fragment column in each column tile: 8*(word_off+b) + g of the slice
        __nv_bfloat162 sc[NT], mn[NT];
#pragma unroll
        for (int b = 0; b < NT; ++b) {
          const uint2 sv = Ss[gi * (BN / 2) + slice_local * 16 + (word_off + b) * 4 + (g >> 1)];
          const __half2 s2 = *reinterpret_cast<const __half2*>(&sv.x), m2 = *reinterpret_cast<const __half2*>(&sv.y);
          const float s = (g & 1) ? __high2float(s2) : __low2float(s2);
          const float m = (g & 1) ? __high2float(m2) : __low2float(m2);
          sc[b] = __float2bfloat162_rn(s);
          mn[b] = __float2bfloat162_rn(m);
        }
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          // Step 89b: the A fragments of the next k16 step are loaded before this step's mma (the asm statements
          // are volatile: the compiler keeps their order, so the overlap has to be written out)
          const int cur = (gi * 2 + kk) & 1;
          if (gi * 2 + kk + 1 < 2 * GPC) {
            const int ng = (gi * 2 + kk + 1) >> 1, nk = (gi * 2 + kk + 1) & 1;
#pragma unroll
            for (int a = 0; a < MT; ++a)
              ldmatrix_x4(afb[cur ^ 1][a],
                          As + (arow + a * 16 + (lane & 15)) * APAD + ng * 32 + nk * 16 + (lane >> 4) * 8);
          }
#pragma unroll
          for (int b = 0; b < NT; ++b) {
            const uint32_t b0 = dequant_fold(w[b], 2 * kk, sc[b], mn[b]);
            const uint32_t b1 = dequant_fold(w[b], 2 * kk + 1, sc[b], mn[b]);
#pragma unroll
            for (int a = 0; a < MT; ++a) mma_bf16(acc[a][b], afb[cur][a], b0, b1);
          }
        }
        continue;
      }
      float tmp[MT][NT][4];
#pragma unroll
      for (int a = 0; a < MT; ++a)
#pragma unroll
        for (int b = 0; b < NT; ++b)
#pragma unroll
          for (int e = 0; e < 4; ++e) tmp[a][b][e] = 0.f;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t af[MT][4];
#pragma unroll
        for (int a = 0; a < MT; ++a)
          ldmatrix_x4(af[a], As + (arow + a * 16 + (lane & 15)) * APAD + gi * 32 + kk * 16 + (lane >> 4) * 8);
#pragma unroll
        for (int b = 0; b < NT; ++b) {
          const uint32_t b0 = dequant(w[b], 2 * kk), b1 = dequant(w[b], 2 * kk + 1);
#pragma unroll
          for (int a = 0; a < MT; ++a) mma_bf16(tmp[a][b], af[a], b0, b1);
        }
      }
#pragma unroll
      for (int b = 0; b < NT; ++b) {
        const uint2 sv = Ss[gi * (BN / 2) + slice_local * 16 + (word_off + b) * 4 + t];
        const float2 s = __half22float2(*reinterpret_cast<const __half2*>(&sv.x));
        const float2 m = __half22float2(*reinterpret_cast<const __half2*>(&sv.y));
#pragma unroll
        for (int a = 0; a < MT; ++a) {
          const float x0 = Xs[(arow + a * 16 + g) * GPC + gi], x1 = Xs[(arow + a * 16 + g + 8) * GPC + gi];
          acc[a][b][0] += s.x * tmp[a][b][0] + m.x * x0;
          acc[a][b][1] += s.y * tmp[a][b][1] + m.y * x0;
          acc[a][b][2] += s.x * tmp[a][b][2] + m.x * x1;
          acc[a][b][3] += s.y * tmp[a][b][3] + m.y * x1;
        }
      }
    }
  }
  cp_async_wait<0>();
  if (!live) return;

#pragma unroll
  for (int a = 0; a < MT; ++a) {
    const int r0 = m0 + arow + a * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int b = 0; b < NT; ++b) {
      const int col = slice * 32 + (word_off + b) * 8 + 2 * t;
      if constexpr (SPLIT) {
        // this split's own slice: the caller adds the slices in a fixed order (atomics would make every run
        // round differently, Step 82b)
        float* y = reinterpret_cast<float*>(out) + (size_t)blockIdx.y * M * N;
        if (r0 < M) *reinterpret_cast<float2*>(y + (size_t)r0 * N + col) = make_float2(acc[a][b][0], acc[a][b][1]);
        if (r1 < M) *reinterpret_cast<float2*>(y + (size_t)r1 * N + col) = make_float2(acc[a][b][2], acc[a][b][3]);
      } else {
        __nv_bfloat16* y = reinterpret_cast<__nv_bfloat16*>(out);
        float b0 = 0.f, b1 = 0.f;
        if (bias != nullptr) { b0 = __bfloat162float(bias[col]); b1 = __bfloat162float(bias[col + 1]); }
        if (r0 < M)
          *reinterpret_cast<__nv_bfloat162*>(y + (size_t)r0 * N + col) =
              __floats2bfloat162_rn(acc[a][b][0] + b0, acc[a][b][1] + b1);
        if (r1 < M)
          *reinterpret_cast<__nv_bfloat162*>(y + (size_t)r1 * N + col) =
              __floats2bfloat162_rn(acc[a][b][2] + b0, acc[a][b][3] + b1);
      }
    }
  }
}

template <int MT, int NT, int STAGES, int GPC, int WM = 1, int WN = 4, bool FOLD = false>
void launch(const torch::Tensor& x, const torch::Tensor& xsum, const torch::Tensor& wp, const torch::Tensor& sp,
            const c10::optional<torch::Tensor>& bias, torch::Tensor& out, int split) {
  const int M = x.size(0), K = x.size(1), N = out.size(-1);
  using L = Layout<MT, NT, STAGES, GPC, WM, WN, FOLD>;
  constexpr int BM = L::BM, BN = L::BN, KC = L::KC, smem = L::SMEM, THREADS = WM * WN * 32;
  TORCH_CHECK(K % KC == 0, "K must be a multiple of the chunk (", KC, ") for this configuration");
  const int NCH = K / KC;
  const int per = (NCH + split - 1) / split;
  dim3 grid((N + BN - 1) / BN, (NCH + per - 1) / per, (M + BM - 1) / BM);
  auto stream = c10::cuda::getCurrentCUDAStream();
  const __nv_bfloat16* b = bias.has_value() ? reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr()) : nullptr;
  if (out.scalar_type() == torch::kFloat32) {
    auto k = q4m_kernel<MT, NT, STAGES, GPC, WM, WN, FOLD, true>;
    static bool set = false;
    if (!set) { cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); set = true; }
    k<<<grid, THREADS, smem, stream>>>(reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), xsum.data_ptr<float>(),
                                       reinterpret_cast<const uint4*>(wp.data_ptr()),
                                       reinterpret_cast<const uint2*>(sp.data_ptr()), nullptr, out.data_ptr(), M, N, K,
                                       per);
  } else {
    auto k = q4m_kernel<MT, NT, STAGES, GPC, WM, WN, FOLD, false>;
    static bool set = false;
    if (!set) { cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); set = true; }
    k<<<grid, THREADS, smem, stream>>>(reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), xsum.data_ptr<float>(),
                                       reinterpret_cast<const uint4*>(wp.data_ptr()),
                                       reinterpret_cast<const uint2*>(sp.data_ptr()), b, out.data_ptr(), M, N, K, per);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

// The configurations (engine/q4_marlin.py CONFIGS lists the same ones, in this order).
void mm(torch::Tensor x, torch::Tensor xsum, torch::Tensor wp, torch::Tensor sp, c10::optional<torch::Tensor> bias,
        torch::Tensor out, int64_t cfg, int64_t split) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.is_contiguous() && x.dim() == 2, "x: bf16 [M, K]");
  TORCH_CHECK(xsum.scalar_type() == torch::kFloat32 && xsum.is_contiguous(), "xsum: float32 [M, K/32]");
  TORCH_CHECK(out.is_contiguous() && out.size(-2) == x.size(0), "out: [M, N] (bf16) or [splits, M, N] (float32)");
  TORCH_CHECK(out.size(-1) % 32 == 0 && x.size(1) % 64 == 0, "N % 32 and K % 64 must be 0");
  const c10::cuda::CUDAGuard guard(x.device());
  switch (cfg) {
    case 0: launch<1, 4, 4, 4>(x, xsum, wp, sp, bias, out, split); break;
    case 1: launch<2, 4, 4, 4>(x, xsum, wp, sp, bias, out, split); break;
    case 2: launch<4, 4, 3, 4>(x, xsum, wp, sp, bias, out, split); break;
    case 3: launch<4, 2, 4, 4>(x, xsum, wp, sp, bias, out, split); break;
    case 4: launch<8, 2, 3, 2>(x, xsum, wp, sp, bias, out, split); break;
    // Step 82b: 2 stages, small chunks: 2-3 blocks fit on one SM (L4: 100 KB of shared memory per SM)
    case 5: launch<4, 4, 2, 2>(x, xsum, wp, sp, bias, out, split); break;
    case 6: launch<8, 2, 2, 2>(x, xsum, wp, sp, bias, out, split); break;
    case 7: launch<2, 4, 2, 4>(x, xsum, wp, sp, bias, out, split); break;
    // Step 89: folded scales; 8 warps as 2 x 4 (rows x columns) or 4 x 2
    case 8: launch<4, 4, 3, 2, 2, 4, true>(x, xsum, wp, sp, bias, out, split); break;    // 128 x 128
    case 9: launch<4, 4, 2, 2, 2, 4, true>(x, xsum, wp, sp, bias, out, split); break;    // 128 x 128, 2 stages
    case 10: launch<2, 4, 3, 4, 2, 4, true>(x, xsum, wp, sp, bias, out, split); break;   // 64 x 128
    case 11: launch<4, 4, 3, 4, 1, 4, true>(x, xsum, wp, sp, bias, out, split); break;   // 64 x 128, 4 warps
    case 12: launch<2, 4, 4, 4, 1, 4, true>(x, xsum, wp, sp, bias, out, split); break;   // 32 x 128
    case 13: launch<4, 2, 4, 4, 1, 4, true>(x, xsum, wp, sp, bias, out, split); break;   // 64 x 64
    case 14: launch<8, 2, 3, 2, 1, 4, true>(x, xsum, wp, sp, bias, out, split); break;   // 128 x 64
    case 15: launch<4, 4, 2, 2, 4, 2, true>(x, xsum, wp, sp, bias, out, split); break;   // 256 x 64
    case 16: launch<4, 4, 2, 4, 2, 4, true>(x, xsum, wp, sp, bias, out, split); break;   // 128 x 128, k 128
    case 17: launch<2, 4, 3, 2, 2, 4, true>(x, xsum, wp, sp, bias, out, split); break;   // 64 x 128, k 64
    default: TORCH_CHECK(false, "unknown configuration ", cfg);
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("mm", &mm, "Ember's Marlin-style 4-bit matmul (Step 82)"); }
