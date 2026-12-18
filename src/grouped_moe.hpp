#pragma once
#include "device_kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace nemochonk::gpu {

constexpr int kGroupedMoeTileM = 64;
constexpr int kGroupedMoeTileN = 128;
constexpr std::size_t kGroupedMoeAlign = 256;

struct GroupedMoeCall {
  const ExpertPtrs* experts;
  const int* route_ids;
  const float* route_weights;
  const float* latent_in;
  float* latent_out;
  void* workspace;
  std::int64_t B;
  std::int64_t topk;
  std::int64_t expert_count;
  std::int64_t latent;
  std::int64_t expert_dim;
  float relu_clamp;
  std::int32_t mxfp8_rounding;
};

struct GroupedMoeLayout {
  std::size_t counts{}, cursor{}, offsets{}, sorted_slot{}, slot_to_pos{};
  std::size_t tile_expert{}, tile_start{}, tile_count{}, total_tiles{};
  std::size_t gathered_in{}, hidden{}, expert_out{};
  int max_tiles{}, assignments{};
  std::size_t total_bytes{};
};

inline std::size_t GroupedMoeAlignUp(std::size_t n) {
  return (n + kGroupedMoeAlign - 1) / kGroupedMoeAlign * kGroupedMoeAlign;
}

inline GroupedMoeLayout ComputeGroupedMoeLayout(int B, int topk, int expert_count,
                                                int latent, int expert_dim) {
  GroupedMoeLayout l;
  const std::size_t experts = std::size_t(expert_count);
  const std::size_t n = std::size_t(B) * std::size_t(topk);
  l.assignments = int(n);
  l.max_tiles = expert_count + int((n + kGroupedMoeTileM - 1) / kGroupedMoeTileM);
  const std::size_t tiles = std::size_t(l.max_tiles);
  std::size_t off = 0;
  auto take = [&](std::size_t bytes) {
    const std::size_t at = off;
    off = GroupedMoeAlignUp(off + bytes);
    return at;
  };
  l.counts = take(experts * sizeof(int));
  l.cursor = take(experts * sizeof(int));
  l.offsets = take((experts + 1) * sizeof(int));
  l.sorted_slot = take(n * sizeof(int));
  l.slot_to_pos = take(n * sizeof(int));
  l.tile_expert = take(tiles * sizeof(int));
  l.tile_start = take(tiles * sizeof(int));
  l.tile_count = take(tiles * sizeof(int));
  l.total_tiles = take(sizeof(int));
  l.gathered_in = take(n * std::size_t(latent) * sizeof(float));
  l.hidden = take(n * std::size_t(expert_dim) * sizeof(float));
  l.expert_out = take(n * std::size_t(latent) * sizeof(float));
  l.total_bytes = off;
  return l;
}

}  // namespace nemochonk::gpu

extern "C" {
std::size_t nc_grouped_moe_workspace_bytes(int B, int topk, int expert_count,
                                           int latent, int expert_dim);
int nc_grouped_moe(int ordinal, const nemochonk::gpu::GroupedMoeCall* call);
const char* nc_grouped_moe_error(int status);
}
