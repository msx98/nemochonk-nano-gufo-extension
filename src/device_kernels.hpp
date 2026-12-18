#pragma once
#include <cstddef>
#include <cstdint>

// ABI shared by the independently compiled HIP and CUDA kernel libraries.
// Only resident device addresses cross this interface.
namespace nemochonk::gpu {
enum class Op : int {
  kEmbed, kWideRead, kWideWrite, kNorm, kGemv, kRelu2, kAdd, kConv,
  kGdp, kGatedRms, kRoute, kExpertUp, kExpertDown, kExpertReduce,
  kQuantRound, kCacheWrite, kIndexScore, kAttentionScore, kSoftmax,
  kAttentionValue, kScale, kGemm, kPrepackMxfp8, kCastBf16,
  kGemmScalar, kGemvScalar, kConvBatch, kGdpChunk, kGatedRmsBatch,
  kIndexScoreBatch, kTopKBatch, kAttentionBatch, kReadNorm, kArgmax, kRouteScalar
};
// Upper bound on the number of per-block partials (value and ID each).
inline constexpr int kArgmaxMaxBlocks = 512;
struct Call {
  void* p[12]{};
  std::int64_t n[8]{};
  float f[4]{};
};
// Each expert has independent packed weights/scales.
struct ExpertPtrs {
  const std::uint8_t* up;
  const std::uint8_t* up_scale;
  const std::uint8_t* down;
  const std::uint8_t* down_scale;
};
using Launch = int (*)(int, int, const Call*);
using Sync = int (*)(int);
using Transfer = int (*)(int, void*, const void*, std::size_t);
using Zero = int (*)(int, void*, std::size_t);
using SortBytes = int (*)(int, int, std::size_t*);
using Sort = int (*)(int, int, void*, std::size_t, const float*, float*,
                    const int*, int*);
using Error = const char* (*)(int);
using BackendName = const char* (*)();
using ProfileBegin = int (*)(int);
using ProfileMark = int (*)(int, int);
using ProfileReport = int (*)(int, double*);
}  // namespace nemochonk::gpu
