#pragma once
#include "checkpoint.hpp"

#include <functional>
#include <memory>
#include <string_view>
#include <unordered_map>

namespace nemochonk {
enum class Device { kRocm, kCuda };

struct PlacementOptions {
  // Weight-only budgets: the caller reserves KV, GDP state, workspace,
  // driver overhead and the host's operating margin before passing these.
  std::uint64_t rocm_bytes{};
  std::uint64_t cuda_bytes{};
  bool vision = true;
  bool mtp = true;
  // Select only mtp_* tensors for a standalone MTP plan. Shared target tensors
  // (embedding, lm_head) are supplied by the caller separately.
  bool mtp_only = false;
};
struct TensorPlacement {
  std::string name;
  std::uint64_t offset{};
};
struct ArenaPlacement {
  std::string name;
  Device device{};
  std::uint64_t bytes{};
  std::vector<TensorPlacement> tensors;
};
struct PlacementPlan {
  std::vector<ArenaPlacement> arenas;
  std::uint64_t rocm_bytes{}, cuda_bytes{};
  std::size_t cuda_suffix_blocks{};
  std::size_t tensor_count{};
  bool vision = true;
  bool mtp = true;
  bool mtp_only = false;
};
// Whole-block CUDA suffix, ROCm prefix. Every enabled tensor has precisely
// one owner. Errors if no complete placement fits; no SSD/CPU fallback.
PlacementPlan PlanResident(const Checkpoint& checkpoint, PlacementOptions options);

struct DeviceAllocator {
  // Allocations must be device-resident (not pageable/managed fallback),
  // suitably aligned, and the shared_ptr deleter owns the device context.
  std::function<std::shared_ptr<void>(std::uint64_t bytes)> allocate;
  // Synchronous upload; must not retain a pointer into the staging buffer.
  std::function<void(void* allocation, std::uint64_t offset,
                     std::span<const std::uint8_t> bytes)> upload;
};
struct DeviceTensor {
  Device device{};
  void* ptr{};
  std::uint64_t bytes{};
  gufo::safetensors::Dtype type{};
  std::vector<std::uint64_t> shape;
};
void ReportLoadFailure(std::string_view reason);
bool DenseGemmWeightName(std::string_view name);
class ResidentWeights {
 public:
  // Transactional: all device arenas are allocated before any upload and
  // nothing becomes available to inference until every upload succeeds.
  ResidentWeights(const Checkpoint& checkpoint, const PlacementPlan& plan,
                  const DeviceAllocator& rocm, const DeviceAllocator& cuda,
                  std::size_t staging_bytes = 32u << 20,
                  bool transpose_rocm_dense = false);
  ResidentWeights(const ResidentWeights&) = delete;
  ResidentWeights& operator=(const ResidentWeights&) = delete;
  const DeviceTensor& At(std::string_view name) const;
  const DeviceTensor* Find(std::string_view name) const;
  std::size_t size() const { return tensors_.size(); }
 private:
  std::vector<std::shared_ptr<void>> allocations_;
  std::unordered_map<std::string, DeviceTensor> tensors_;
};
}  // namespace nemochonk
