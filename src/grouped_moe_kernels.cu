#include "grouped_moe.hpp"

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <rocwmma/rocwmma.hpp>
#define RT(x) hip##x
namespace rw = rocwmma;
#else
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>
#define RT(x) cuda##x
#endif

#include <cmath>
#include <cstdint>

using nemochonk::gpu::ComputeGroupedMoeLayout;
using nemochonk::gpu::ExpertPtrs;
using nemochonk::gpu::GroupedMoeCall;

namespace {
constexpr int kThreads = 256;
constexpr int kGemmThreads = 256;
constexpr int kTileM = nemochonk::gpu::kGroupedMoeTileM;
constexpr int kTileN = nemochonk::gpu::kGroupedMoeTileN;
constexpr int kKBlock = 64;
constexpr int kKStride = kKBlock + 8;

__device__ __constant__ float kE2m1[16] = {
    0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
    -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

__device__ __constant__ std::uint16_t kBaseBf16[16] = {
    0x0000u, 0x3f00u, 0x3f80u, 0x3fc0u, 0x4000u, 0x4040u, 0x4080u, 0x40c0u,
    0x0000u, 0xbf00u, 0xbf80u, 0xbfc0u, 0xc000u, 0xc040u, 0xc080u, 0xc0c0u};

__device__ __forceinline__ std::uint16_t f32_to_bf16_bits(float x) {
  std::uint32_t u = __float_as_uint(x);
  u += 0x7fffu + ((u >> 16) & 1u);
  return std::uint16_t(u >> 16);
}

__device__ __forceinline__ std::uint32_t shfl_lookup(std::uint32_t value, int lane) {
#if defined(__HIPCC__)
  return __shfl_sync(~0ull, value, lane, 32);
#else
  return __shfl_sync(0xffffffffu, value, lane, 32);
#endif
}

__device__ __forceinline__ void decode_group32_bf16(uint4 raw, std::uint8_t e,
                                                    std::uint32_t lane_base,
                                                    std::uint16_t* dst) {
  const std::uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
  const bool normal = e >= 2 && e <= 252;
  const int shift = normal ? (int(e) - 127) * 128 : 0;
  uint4* store = reinterpret_cast<uint4*>(dst);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const std::uint32_t w = words[i];
    std::uint32_t out_words[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const std::uint32_t byte = (w >> (8 * j)) & 255u;
      const std::uint32_t b0 = shfl_lookup(lane_base, int(byte & 15u));
      const std::uint32_t b1 = shfl_lookup(lane_base, int(byte >> 4));
      const std::uint32_t v0 = b0 ? std::uint32_t(int(b0) + shift) : 0u;
      const std::uint32_t v1 = b1 ? std::uint32_t(int(b1) + shift) : 0u;
      out_words[j] = v0 | (v1 << 16);
    }
    uint4 o;
    o.x = out_words[0];
    o.y = out_words[1];
    o.z = out_words[2];
    o.w = out_words[3];
    store[i] = o;
  }
  if (!normal) {
    const float scale = e == 0 ? 5.8774717541114375e-39f
                               : (e == 255 ? nanf("")
                                           : __uint_as_float(std::uint32_t(e) << 23));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const std::uint32_t w = words[i];
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int nib = int((w >> (4 * j)) & 15u);
        dst[i * 8 + j] = f32_to_bf16_bits(kE2m1[nib] * scale);
      }
    }
  }
}

__device__ float e8m0(std::uint8_t e) {
  if (e == 255) return nanf("");
  if (e == 0) return 5.8774717541114375e-39f;
  return __uint_as_float(std::uint32_t(e) << 23);
}

__device__ float relu2(float x, float clamp) {
  const auto v = fmaxf(0.f, clamp * tanhf(x / clamp));
  return v * v;
}

__device__ float e4m3(std::uint8_t x) {
  const int e = (x >> 3) & 15, m = x & 7;
  if (e == 15 && m == 7) return nanf("");
  const float v = e == 0 ? ldexpf(float(m), -9) : ldexpf(1.f + float(m) / 8.f, e - 7);
  return (x & 128) ? -v : v;
}

__device__ std::uint8_t pack_e4m3(float v) {
  const unsigned sign = signbit(v) ? 128 : 0;
  const float x = fabsf(v);
  if (isnan(x)) return std::uint8_t(sign | 127);
  if (x >= 448.f) return std::uint8_t(sign | 126);
  if (x < 0.015625f) return std::uint8_t(sign | int(rintf(ldexpf(x, 9))));
  int e;
  frexpf(x, &e);
  --e;
  int s = int(rintf(ldexpf(x, 3 - e)));
  if (s == 16) { ++e; s = 8; }
  return std::uint8_t(sign | ((e + 7) * 8 + s - 8));
}

__device__ float block_scale(float amax) {
  const float x = amax / 448.f;
  if (x == 0.f) return 0.f;
  return __uint_as_float((__float_as_uint(x) + 0x7fffffu) & 0x7f800000u);
}

__device__ __forceinline__ float warp_max_pos(float v) {
#if defined(__HIPCC__)
  constexpr unsigned long long shfl_mask = ~0ull;
#else
  constexpr unsigned shfl_mask = 0xffffffffu;
#endif
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    v = fmaxf(v, __shfl_down_sync(shfl_mask, v, off, 32));
  return __shfl_sync(shfl_mask, v, 0, 32);
}

__global__ void reset_kernel(int* counts, int* cursor, int experts) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < experts) {
    counts[i] = 0;
    cursor[i] = 0;
  }
}

__global__ void histogram_kernel(const int* ids, int* counts, int assignments,
                                 int experts) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= assignments) return;
  const int e = ids[i];
  if (e >= 0 && e < experts) atomicAdd(&counts[e], 1);
}

__device__ int scan256(int value, int* sh) {
  const int t = threadIdx.x;
  __syncthreads();
  sh[t] = value;
  __syncthreads();
  for (int s = 1; s < kThreads; s <<= 1) {
    const int add = t >= s ? sh[t - s] : 0;
    __syncthreads();
    sh[t] += add;
    __syncthreads();
  }
  const int inclusive = sh[t];
  __syncthreads();
  return inclusive;
}

__global__ void plan_kernel(const int* counts, int* offsets, int* cursor,
                            int* tile_expert, int* tile_start, int* tile_count,
                            int* total_tiles, int experts) {
  __shared__ int sh[kThreads];
  const int tid = threadIdx.x;
  int running_items = 0;
  int running_tiles = 0;
  for (int base = 0; base < experts; base += kThreads) {
    const int i = base + tid;
    const int count = i < experts ? counts[i] : 0;
    scan256(count, sh);
    const int item_prev = tid > 0 ? sh[tid - 1] : 0;
    const int item_total = sh[kThreads - 1];
    const int item_exclusive = running_items + item_prev;
    if (i < experts) {
      offsets[i] = item_exclusive;
      cursor[i] = item_exclusive;
    }
    const int expert_tiles = i < experts && count > 0 ? (count + kTileM - 1) / kTileM : 0;
    scan256(expert_tiles, sh);
    const int tile_prev = tid > 0 ? sh[tid - 1] : 0;
    const int tile_total = sh[kThreads - 1];
    if (i < experts && expert_tiles > 0) {
      const int tile_base = running_tiles + tile_prev;
      for (int j = 0; j < expert_tiles; ++j) {
        const int remaining = count - j * kTileM;
        tile_expert[tile_base + j] = i;
        tile_start[tile_base + j] = item_exclusive + j * kTileM;
        tile_count[tile_base + j] = remaining < kTileM ? remaining : kTileM;
      }
    }
    running_items += item_total;
    running_tiles += tile_total;
  }
  if (tid == 0) {
    offsets[experts] = running_items;
    *total_tiles = running_tiles;
  }
}

__global__ void scatter_kernel(const int* ids, int* cursor, int* sorted_slot,
                               int* slot_to_pos, int assignments, int experts) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= assignments) return;
  const int e = ids[i];
  if (e < 0 || e >= experts) {
    slot_to_pos[i] = 0;
    return;
  }
  const int pos = atomicAdd(&cursor[e], 1);
  sorted_slot[pos] = i;
  slot_to_pos[i] = pos;
}

__global__ void gather_kernel(const float* latent_in, const int* sorted_slot,
                              float* gathered, int assignments, int latent,
                              int topk) {
  const int row = blockIdx.x;
  if (row >= assignments) return;
  const int token = sorted_slot[row] / topk;
  const float4* src = reinterpret_cast<const float4*>(latent_in + std::size_t(token) * latent);
  float4* dst = reinterpret_cast<float4*>(gathered + std::size_t(row) * latent);
  const int vectors = latent / 4;
  for (int v = threadIdx.x; v < vectors; v += blockDim.x) dst[v] = src[v];
}

#if defined(__HIPCC__)
template <bool IsUp>
__global__ void grouped_gemm_rocwmma(const int* tile_expert, const int* tile_start,
                                     const int* tile_count, const int* total_tiles,
                                     const ExpertPtrs* experts, const float* input,
                                     float* output, int out_cols, int k_dim,
                                     float relu_clamp, int quantize) {
  const int tile = blockIdx.y;
  if (tile >= *total_tiles) return;
  const int n0 = blockIdx.x * kTileN;
  const int expert = tile_expert[tile];
  const int start = tile_start[tile];
  const int count = tile_count[tile];
  const ExpertPtrs ep = experts[expert];
  const std::uint8_t* w = (IsUp ? ep.up : ep.down) + std::size_t(n0) * (k_dim / 2);
  const std::uint8_t* sc = (IsUp ? ep.up_scale : ep.down_scale) + std::size_t(n0) * (k_dim / 32);
  using Bf16 = rw::bfloat16_t;
  __shared__ alignas(16) std::uint16_t sA_bits[kTileM][kKStride];
  __shared__ alignas(16) std::uint16_t sB_bits[kTileN][kKStride];
  __shared__ float sC[16][32];
  const int tid = threadIdx.x;
  const std::uint32_t lane_base = kBaseBf16[tid & 15];
  const int wave = tid / 32;
  const int n_base = wave * 16;
  const int active = (count + 15) >> 4;
  rw::fragment<rw::accumulator, 16, 16, 16, float> acc[4];
  for (int msub = 0; msub < active; ++msub) rw::fill_fragment(acc[msub], 0.f);
  __syncthreads();
  for (int k0 = 0; k0 < k_dim; k0 += kKBlock) {
    {
      constexpr int kVec = kKBlock / 4;
      const int total = active * 16 * kVec;
      for (int idx = tid; idx < total; idx += kGemmThreads) {
        const int m = idx / kVec;
        const int kk = (idx % kVec) * 4;
        uint2 packed = {0u, 0u};
        if (m < count) {
          const float4 v = *reinterpret_cast<const float4*>(
              input + std::size_t(start + m) * k_dim + k0 + kk);
          packed.x = std::uint32_t(f32_to_bf16_bits(v.x)) |
                     (std::uint32_t(f32_to_bf16_bits(v.y)) << 16);
          packed.y = std::uint32_t(f32_to_bf16_bits(v.z)) |
                     (std::uint32_t(f32_to_bf16_bits(v.w)) << 16);
        }
        *reinterpret_cast<uint2*>(&sA_bits[m][kk]) = packed;
      }
    }
    {
      const int nn = tid >> 1, g = tid & 1;
      std::uint16_t* dst = &sB_bits[nn][g * 32];
      const int gk = k0 + g * 32;
      const bool valid = n0 + nn < out_cols && gk < k_dim;
      uint4 raw = {0u, 0u, 0u, 0u};
      std::uint8_t e = 127;
      if (valid) {
        const std::uint8_t* packed = w + std::size_t(nn) * (k_dim / 2) + (gk >> 1);
        raw = *reinterpret_cast<const uint4*>(packed);
        e = sc[std::size_t(nn) * (k_dim / 32) + (gk >> 5)];
      }
      decode_group32_bf16(raw, e, lane_base, dst);
    }
    __syncthreads();
    for (int kk = 0; kk < kKBlock; kk += 16) {
      rw::fragment<rw::matrix_b, 16, 16, 16, Bf16, rw::col_major> fb;
      rw::load_matrix_sync(fb, reinterpret_cast<Bf16*>(&sB_bits[n_base][kk]), kKStride);
      for (int msub = 0; msub < active; ++msub) {
        rw::fragment<rw::matrix_a, 16, 16, 16, Bf16, rw::row_major> fa;
        rw::load_matrix_sync(fa, reinterpret_cast<Bf16*>(&sA_bits[msub * 16][kk]), kKStride);
        rw::mma_sync(acc[msub], fa, fb, acc[msub]);
      }
    }
    __syncthreads();
  }
  const int max_pairs = (out_cols - n0 + 31) / 32 < 4 ? (out_cols - n0 + 31) / 32 : 4;
  for (int p = 0; p < max_pairs; ++p) {
    const int n_global = n0 + p * 32;
    for (int msub = 0; msub < active; ++msub) {
      if ((wave >> 1) == p)
        rw::store_matrix_sync(&sC[0][(wave & 1) * 16], acc[msub], 32, rw::mem_row_major);
      __syncthreads();
      const int rows = count - msub * 16 < 16 ? count - msub * 16 : 16;
      if (IsUp && quantize) {
        const int warp_id = tid / 32, lane = tid & 31;
        const int col = n_global + lane;
        for (int row = warp_id; row < rows; row += 8) {
          const float v = col < out_cols ? relu2(sC[row][lane], relu_clamp) : 0.f;
          const float amax = warp_max_pos(v);
          const float scale = block_scale(amax);
          if (col < out_cols)
            output[std::size_t(start + msub * 16 + row) * out_cols + col] =
                scale == 0.f ? 0.f : e4m3(pack_e4m3(v / scale)) * scale;
        }
      } else {
        for (int idx = tid; idx < rows * 32; idx += kGemmThreads) {
          const int row = idx >> 5, col = n_global + (idx & 31);
          if (col >= out_cols) continue;
          const float v = IsUp ? relu2(sC[row][idx & 31], relu_clamp) : sC[row][idx & 31];
          output[std::size_t(start + msub * 16 + row) * out_cols + col] = v;
        }
      }
      __syncthreads();
    }
  }
}
#else
template <bool IsUp>
__global__ void grouped_gemm_kernel(const int* tile_expert, const int* tile_start,
                                    const int* tile_count, const int* total_tiles,
                                    const ExpertPtrs* experts, const float* input,
                                    float* output, int out_cols, int k_dim,
                                    float relu_clamp, int quantize) {
  const int tile = blockIdx.y;
  if (tile >= *total_tiles) return;
  const int n0 = blockIdx.x * kTileN;
  const int expert = tile_expert[tile];
  const int start = tile_start[tile];
  const int count = tile_count[tile];
  const ExpertPtrs ep = experts[expert];
  const std::uint8_t* w = (IsUp ? ep.up : ep.down) + std::size_t(n0) * (k_dim / 2);
  const std::uint8_t* sc = (IsUp ? ep.up_scale : ep.down_scale) + std::size_t(n0) * (k_dim / 32);
  __shared__ alignas(16) std::uint16_t sA_bits[kTileM][kKStride];
  __shared__ alignas(16) std::uint16_t sB_bits[kTileN][kKStride];
  __shared__ float sC[16][32];
  const int tid = threadIdx.x;
  const std::uint32_t lane_base = kBaseBf16[tid & 15];
  const int warp = tid / 32;
  const int n_base = warp * 16;
  const int active = (count + 15) >> 4;
  namespace wmma = nvcuda::wmma;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
  for (int msub = 0; msub < active; ++msub) wmma::fill_fragment(acc[msub], 0.f);
  __syncthreads();
  for (int k0 = 0; k0 < k_dim; k0 += kKBlock) {
    {
      constexpr int kVec = kKBlock / 4;
      const int total = active * 16 * kVec;
      for (int idx = tid; idx < total; idx += kGemmThreads) {
        const int m = idx / kVec;
        const int kk = (idx % kVec) * 4;
        uint2 packed = {0u, 0u};
        if (m < count) {
          const float4 v = *reinterpret_cast<const float4*>(
              input + std::size_t(start + m) * k_dim + k0 + kk);
          packed.x = std::uint32_t(f32_to_bf16_bits(v.x)) |
                     (std::uint32_t(f32_to_bf16_bits(v.y)) << 16);
          packed.y = std::uint32_t(f32_to_bf16_bits(v.z)) |
                     (std::uint32_t(f32_to_bf16_bits(v.w)) << 16);
        }
        *reinterpret_cast<uint2*>(&sA_bits[m][kk]) = packed;
      }
    }
    {
      const int nn = tid >> 1, g = tid & 1;
      std::uint16_t* dst = &sB_bits[nn][g * 32];
      const int gk = k0 + g * 32;
      const bool valid = n0 + nn < out_cols && gk < k_dim;
      uint4 raw = {0u, 0u, 0u, 0u};
      std::uint8_t e = 127;
      if (valid) {
        const std::uint8_t* packed = w + std::size_t(nn) * (k_dim / 2) + (gk >> 1);
        raw = *reinterpret_cast<const uint4*>(packed);
        e = sc[std::size_t(nn) * (k_dim / 32) + (gk >> 5)];
      }
      decode_group32_bf16(raw, e, lane_base, dst);
    }
    __syncthreads();
    for (int kk = 0; kk < kKBlock; kk += 16) {
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb;
      wmma::load_matrix_sync(fb, reinterpret_cast<__nv_bfloat16*>(&sB_bits[n_base][kk]), kKStride);
      for (int msub = 0; msub < active; ++msub) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
        wmma::load_matrix_sync(fa, reinterpret_cast<__nv_bfloat16*>(&sA_bits[msub * 16][kk]), kKStride);
        wmma::mma_sync(acc[msub], fa, fb, acc[msub]);
      }
    }
    __syncthreads();
  }
  const int max_pairs = (out_cols - n0 + 31) / 32 < 4 ? (out_cols - n0 + 31) / 32 : 4;
  for (int p = 0; p < max_pairs; ++p) {
    const int n_global = n0 + p * 32;
    for (int msub = 0; msub < active; ++msub) {
      if ((warp >> 1) == p)
        wmma::store_matrix_sync(&sC[0][(warp & 1) * 16], acc[msub], 32, wmma::mem_row_major);
      __syncthreads();
      const int rows = count - msub * 16 < 16 ? count - msub * 16 : 16;
      if (IsUp && quantize) {
        const int warp_id = tid / 32, lane = tid & 31;
        const int col = n_global + lane;
        for (int row = warp_id; row < rows; row += 8) {
          const float v = col < out_cols ? relu2(sC[row][lane], relu_clamp) : 0.f;
          const float amax = warp_max_pos(v);
          const float scale = block_scale(amax);
          if (col < out_cols)
            output[std::size_t(start + msub * 16 + row) * out_cols + col] =
                scale == 0.f ? 0.f : e4m3(pack_e4m3(v / scale)) * scale;
        }
      } else {
        for (int idx = tid; idx < rows * 32; idx += kGemmThreads) {
          const int row = idx >> 5, col = n_global + (idx & 31);
          if (col >= out_cols) continue;
          const float v = IsUp ? relu2(sC[row][idx & 31], relu_clamp) : sC[row][idx & 31];
          output[std::size_t(start + msub * 16 + row) * out_cols + col] = v;
        }
      }
      __syncthreads();
    }
  }
}
#endif

__global__ void reduce_kernel(const float* expert_out, const int* slot_to_pos,
                              const float* route_weights, float* latent_out,
                              int batch, int topk, int latent) {
  const int token = blockIdx.x;
  if (token >= batch) return;
  const int vectors = latent / 4;
  for (int v = threadIdx.x; v < vectors; v += blockDim.x) {
    float4 sum = {0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < topk; ++k) {
      const int slot = token * topk + k;
      const int pos = slot_to_pos[slot];
      const float w = route_weights[slot];
      const float4 x = reinterpret_cast<const float4*>(expert_out + std::size_t(pos) * latent)[v];
      sum.x = fmaf(w, x.x, sum.x);
      sum.y = fmaf(w, x.y, sum.y);
      sum.z = fmaf(w, x.z, sum.z);
      sum.w = fmaf(w, x.w, sum.w);
    }
    reinterpret_cast<float4*>(latent_out + std::size_t(token) * latent)[v] = sum;
  }
}
}  // namespace

extern "C" std::size_t nc_grouped_moe_workspace_bytes(int B, int topk,
                                                       int expert_count,
                                                       int latent,
                                                       int expert_dim) {
  if (B <= 0 || topk <= 0 || expert_count <= 0 || latent <= 0 || expert_dim <= 0) return 0;
  return ComputeGroupedMoeLayout(B, topk, expert_count, latent, expert_dim).total_bytes;
}

extern "C" int nc_grouped_moe(int ordinal, const GroupedMoeCall* call) {
  const auto rc = RT(SetDevice)(ordinal);
  if (rc != RT(Success)) return int(rc);
  if (!call) return -1;
  const GroupedMoeCall a = *call;
  if (a.B <= 0 || a.topk <= 0 || a.expert_count <= 0 || a.latent <= 0 || a.expert_dim <= 0)
    return -2;
  if (a.latent % 32 != 0 || a.expert_dim % 32 != 0) return -3;
  if (!a.experts || !a.route_ids || !a.route_weights || !a.latent_in ||
      !a.latent_out || !a.workspace)
    return -4;
  const int B = int(a.B), topk = int(a.topk), experts = int(a.expert_count);
  const int latent = int(a.latent), expert_dim = int(a.expert_dim);
  const auto layout = ComputeGroupedMoeLayout(B, topk, experts, latent, expert_dim);
  const int assignments = layout.assignments;
  char* ws = static_cast<char*>(a.workspace);
  auto* counts = reinterpret_cast<int*>(ws + layout.counts);
  auto* cursor = reinterpret_cast<int*>(ws + layout.cursor);
  auto* offsets = reinterpret_cast<int*>(ws + layout.offsets);
  auto* sorted_slot = reinterpret_cast<int*>(ws + layout.sorted_slot);
  auto* slot_to_pos = reinterpret_cast<int*>(ws + layout.slot_to_pos);
  auto* tile_expert = reinterpret_cast<int*>(ws + layout.tile_expert);
  auto* tile_start = reinterpret_cast<int*>(ws + layout.tile_start);
  auto* tile_count = reinterpret_cast<int*>(ws + layout.tile_count);
  auto* total_tiles = reinterpret_cast<int*>(ws + layout.total_tiles);
  auto* gathered = reinterpret_cast<float*>(ws + layout.gathered_in);
  auto* hidden = reinterpret_cast<float*>(ws + layout.hidden);
  auto* expert_out = reinterpret_cast<float*>(ws + layout.expert_out);
  const auto grid_threads = [](int n, int t) { return (n + t - 1) / t; };
  reset_kernel<<<grid_threads(experts, kThreads), kThreads>>>(counts, cursor, experts);
  histogram_kernel<<<grid_threads(assignments, kThreads), kThreads>>>(
      a.route_ids, counts, assignments, experts);
  plan_kernel<<<1, kThreads>>>(counts, offsets, cursor, tile_expert, tile_start,
                               tile_count, total_tiles, experts);
  scatter_kernel<<<grid_threads(assignments, kThreads), kThreads>>>(
      a.route_ids, cursor, sorted_slot, slot_to_pos, assignments, experts);
  gather_kernel<<<assignments, kThreads>>>(a.latent_in, sorted_slot, gathered,
                                           assignments, latent, topk);
  const int up_tiles = grid_threads(expert_dim, kTileN);
  const int down_tiles = grid_threads(latent, kTileN);
#if defined(__HIPCC__)
  grouped_gemm_rocwmma<true><<<dim3(up_tiles, layout.max_tiles), kGemmThreads>>>(
      tile_expert, tile_start, tile_count, total_tiles, a.experts, gathered, hidden,
      expert_dim, latent, a.relu_clamp, a.mxfp8_rounding);
  grouped_gemm_rocwmma<false><<<dim3(down_tiles, layout.max_tiles), kGemmThreads>>>(
      tile_expert, tile_start, tile_count, total_tiles, a.experts, hidden, expert_out,
      latent, expert_dim, a.relu_clamp, 0);
#else
  grouped_gemm_kernel<true><<<dim3(up_tiles, layout.max_tiles), kGemmThreads>>>(
      tile_expert, tile_start, tile_count, total_tiles, a.experts, gathered, hidden,
      expert_dim, latent, a.relu_clamp, a.mxfp8_rounding);
  grouped_gemm_kernel<false><<<dim3(down_tiles, layout.max_tiles), kGemmThreads>>>(
      tile_expert, tile_start, tile_count, total_tiles, a.experts, hidden, expert_out,
      latent, expert_dim, a.relu_clamp, 0);
#endif
  reduce_kernel<<<B, kThreads>>>(expert_out, slot_to_pos, a.route_weights,
                                 a.latent_out, B, topk, latent);
  return int(RT(GetLastError)());
}

extern "C" const char* nc_grouped_moe_error(int status) {
  if (status == -1) return "null grouped MoE call";
  if (status == -2) return "invalid grouped MoE dimensions";
  if (status == -3) return "grouped MoE dimensions must be multiples of 32";
  if (status == -4) return "null grouped MoE pointer";
  return RT(GetErrorString)(static_cast<RT(Error_t)>(status));
}
