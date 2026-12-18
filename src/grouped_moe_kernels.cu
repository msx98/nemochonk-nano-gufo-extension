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
constexpr int kGemmThreads = 128;
constexpr int kTileM = nemochonk::gpu::kGroupedMoeTileM;
constexpr int kTileN = nemochonk::gpu::kGroupedMoeTileN;
constexpr int kKBlock = 64;

__device__ __constant__ float kE2m1[16] = {
    0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
    -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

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

__device__ float decode_weight(std::uint8_t packed, std::uint8_t scale,
                               int high_nibble) {
  const int nib = high_nibble ? (packed >> 4) : (packed & 15);
  return kE2m1[nib] * e8m0(scale);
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
  __shared__ float sA[kTileM][32];
  __shared__ float sB[kTileN][32];
  __shared__ float sC[kTileM][kTileN];
  const int tid = threadIdx.x;
  const int row_base = (tid / 32) * 4;
  const int col_base = (tid % 32) * 2;
  float acc[4][2] = {};
  for (int k0 = 0; k0 < k_dim; k0 += 32) {
    for (int idx = tid; idx < kTileM * 32; idx += kGemmThreads) {
      const int m = idx / 32, kk = idx % 32;
      const int pos = start + m;
      const int gk = k0 + kk;
      float v = 0.f;
      if (m < count && gk < k_dim) v = input[std::size_t(pos) * k_dim + gk];
      sA[m][kk] = v;
    }
    for (int idx = tid; idx < kTileN * 32; idx += kGemmThreads) {
      const int nn = idx / 32, kk = idx % 32;
      const int gk = k0 + kk;
      float v = 0.f;
      if (n0 + nn < out_cols && gk < k_dim) {
        const std::uint8_t packed = w[std::size_t(nn) * (k_dim / 2) + (gk >> 1)];
        const std::uint8_t scale = sc[std::size_t(nn) * (k_dim / 32) + (gk >> 5)];
        v = decode_weight(packed, scale, gk & 1);
      }
      sB[nn][kk] = v;
    }
    __syncthreads();
    for (int kk = 0; kk < 32; ++kk) {
      const float a0 = sA[row_base][kk];
      const float a1 = sA[row_base + 1][kk];
      const float a2 = sA[row_base + 2][kk];
      const float a3 = sA[row_base + 3][kk];
      const float b0 = sB[col_base][kk];
      const float b1 = sB[col_base + 1][kk];
      acc[0][0] = fmaf(a0, b0, acc[0][0]);
      acc[1][0] = fmaf(a1, b0, acc[1][0]);
      acc[2][0] = fmaf(a2, b0, acc[2][0]);
      acc[3][0] = fmaf(a3, b0, acc[3][0]);
      acc[0][1] = fmaf(a0, b1, acc[0][1]);
      acc[1][1] = fmaf(a1, b1, acc[1][1]);
      acc[2][1] = fmaf(a2, b1, acc[2][1]);
      acc[3][1] = fmaf(a3, b1, acc[3][1]);
    }
    __syncthreads();
  }
  if (IsUp && quantize) {
    for (int r = 0; r < 4; ++r) {
      const int col = col_base;
      if (col < out_cols) sC[row_base + r][col] = acc[r][0];
      if (col + 1 < out_cols) sC[row_base + r][col + 1] = acc[r][1];
    }
    __syncthreads();
    if (tid < count * (kTileN / 32)) {
      const int row = tid / (kTileN / 32), grp = tid % (kTileN / 32);
      const int c0 = n0 + grp * 32;
      if (c0 < out_cols) {
        float vals[32];
        const int width = out_cols - c0 < 32 ? out_cols - c0 : 32;
        float amax = 0.f;
        for (int j = 0; j < width; ++j) {
          vals[j] = relu2(sC[row][grp * 32 + j], relu_clamp);
          amax = fmaxf(amax, fabsf(vals[j]));
        }
        const float scale = block_scale(amax);
        float* dst = output + std::size_t(start + row) * out_cols + c0;
        for (int j = 0; j < width; ++j)
          dst[j] = scale == 0.f ? 0.f : e4m3(pack_e4m3(vals[j] / scale)) * scale;
      }
    }
  } else {
    for (int r = 0; r < 4; ++r) {
      if (row_base + r >= count) continue;
      for (int c = 0; c < 2; ++c) {
        const int col = col_base + c;
        if (n0 + col >= out_cols) continue;
        const float v = IsUp ? relu2(acc[r][c], relu_clamp) : acc[r][c];
        output[std::size_t(start + row_base + r) * out_cols + n0 + col] = v;
      }
    }
  }
}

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
  __shared__ Bf16 sA[kTileM][kKBlock];
  __shared__ Bf16 sB[kTileN][kKBlock];
  __shared__ float sC[kTileM][kTileN];
  const int tid = threadIdx.x;
  const int wave = tid / 32;
  const int n_base = wave * 16;
  rw::fragment<rw::accumulator, 16, 16, 16, float> acc;
  rw::fill_fragment(acc, 0.f);
  for (int k0 = 0; k0 < k_dim; k0 += kKBlock) {
    for (int idx = tid; idx < kTileM * kKBlock; idx += kGemmThreads) {
      const int m = idx / kKBlock, kk = idx % kKBlock;
      const int pos = start + m;
      const int gk = k0 + kk;
      float v = 0.f;
      if (m < count && gk < k_dim) v = input[std::size_t(pos) * k_dim + gk];
      sA[m][kk] = Bf16(v);
    }
    for (int idx = tid; idx < kTileN * kKBlock; idx += kGemmThreads) {
      const int nn = idx / kKBlock, kk = idx % kKBlock;
      const int gk = k0 + kk;
      float v = 0.f;
      if (n0 + nn < out_cols && gk < k_dim) {
        const std::uint8_t packed = w[std::size_t(nn) * (k_dim / 2) + (gk >> 1)];
        const std::uint8_t scale = sc[std::size_t(nn) * (k_dim / 32) + (gk >> 5)];
        v = decode_weight(packed, scale, gk & 1);
      }
      sB[nn][kk] = Bf16(v);
    }
    __syncthreads();
    for (int kk = 0; kk < kKBlock; kk += 16) {
      rw::fragment<rw::matrix_a, 16, 16, 16, Bf16, rw::row_major> fa;
      rw::fragment<rw::matrix_b, 16, 16, 16, Bf16, rw::col_major> fb;
      rw::load_matrix_sync(fa, &sA[0][kk], kKBlock);
      rw::load_matrix_sync(fb, &sB[n_base][kk], kKBlock);
      rw::mma_sync(acc, fa, fb, acc);
    }
    __syncthreads();
  }
  rw::store_matrix_sync(&sC[0][n_base], acc, kTileN, rw::mem_row_major);
  __syncthreads();
  if (IsUp && quantize) {
    if (tid < count * (kTileN / 32)) {
      const int row = tid / (kTileN / 32), grp = tid % (kTileN / 32);
      const int c0 = n0 + grp * 32;
      if (c0 < out_cols) {
        float vals[32];
        const int width = out_cols - c0 < 32 ? out_cols - c0 : 32;
        float amax = 0.f;
        for (int j = 0; j < width; ++j) {
          vals[j] = relu2(sC[row][grp * 32 + j], relu_clamp);
          amax = fmaxf(amax, fabsf(vals[j]));
        }
        const float scale = block_scale(amax);
        float* dst = output + std::size_t(start + row) * out_cols + c0;
        for (int j = 0; j < width; ++j)
          dst[j] = scale == 0.f ? 0.f : e4m3(pack_e4m3(vals[j] / scale)) * scale;
      }
    }
  } else {
    for (int idx = tid; idx < kTileM * kTileN; idx += kGemmThreads) {
      const int row = idx / kTileN, col = idx % kTileN;
      if (row >= count || n0 + col >= out_cols) continue;
      const float v = IsUp ? relu2(sC[row][col], relu_clamp) : sC[row][col];
      output[std::size_t(start + row) * out_cols + n0 + col] = v;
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
  __shared__ __nv_bfloat16 sA[kTileM][kKBlock];
  __shared__ __nv_bfloat16 sB[kTileN][kKBlock];
  __shared__ float sC[kTileM][kTileN];
  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int n_base = warp * 16;
  namespace wmma = nvcuda::wmma;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
  wmma::fill_fragment(acc, 0.f);
  for (int k0 = 0; k0 < k_dim; k0 += kKBlock) {
    for (int idx = tid; idx < kTileM * kKBlock; idx += kGemmThreads) {
      const int m = idx / kKBlock, kk = idx % kKBlock;
      const int pos = start + m;
      const int gk = k0 + kk;
      float v = 0.f;
      if (m < count && gk < k_dim) v = input[std::size_t(pos) * k_dim + gk];
      sA[m][kk] = __float2bfloat16_rn(v);
    }
    for (int idx = tid; idx < kTileN * kKBlock; idx += kGemmThreads) {
      const int nn = idx / kKBlock, kk = idx % kKBlock;
      const int gk = k0 + kk;
      float v = 0.f;
      if (n0 + nn < out_cols && gk < k_dim) {
        const std::uint8_t packed = w[std::size_t(nn) * (k_dim / 2) + (gk >> 1)];
        const std::uint8_t scale = sc[std::size_t(nn) * (k_dim / 32) + (gk >> 5)];
        v = decode_weight(packed, scale, gk & 1);
      }
      sB[nn][kk] = __float2bfloat16_rn(v);
    }
    __syncthreads();
    for (int kk = 0; kk < kKBlock; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb;
      wmma::load_matrix_sync(fa, &sA[0][kk], kKBlock);
      wmma::load_matrix_sync(fb, &sB[n_base][kk], kKBlock);
      wmma::mma_sync(acc, fa, fb, acc);
    }
    __syncthreads();
  }
  wmma::store_matrix_sync(&sC[0][n_base], acc, kTileN, wmma::mem_row_major);
  __syncthreads();
  if (IsUp && quantize) {
    if (tid < count * (kTileN / 32)) {
      const int row = tid / (kTileN / 32), grp = tid % (kTileN / 32);
      const int c0 = n0 + grp * 32;
      if (c0 < out_cols) {
        float vals[32];
        const int width = out_cols - c0 < 32 ? out_cols - c0 : 32;
        float amax = 0.f;
        for (int j = 0; j < width; ++j) {
          vals[j] = relu2(sC[row][grp * 32 + j], relu_clamp);
          amax = fmaxf(amax, fabsf(vals[j]));
        }
        const float scale = block_scale(amax);
        float* dst = output + std::size_t(start + row) * out_cols + c0;
        for (int j = 0; j < width; ++j)
          dst[j] = scale == 0.f ? 0.f : e4m3(pack_e4m3(vals[j] / scale)) * scale;
      }
    }
  } else {
    for (int idx = tid; idx < kTileM * kTileN; idx += kGemmThreads) {
      const int row = idx / kTileN, col = idx % kTileN;
      if (row >= count || n0 + col >= out_cols) continue;
      const float v = IsUp ? relu2(sC[row][col], relu_clamp) : sC[row][col];
      output[std::size_t(start + row) * out_cols + n0 + col] = v;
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
