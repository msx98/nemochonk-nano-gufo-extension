#pragma once
#include "checkpoint.hpp"
#include "residency.hpp"
#include "gpu_allocators.hpp"

#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace nemochonk {
struct ForwardOptions {
  std::filesystem::path checkpoint;
  std::filesystem::path kernel_directory;
  PlacementOptions weights;
  std::size_t context = 131072;
  int rocm_device = 0;
  int cuda_device = 0;
  RocmPlacement rocm_placement = RocmPlacement::kPinnedUma;
  bool mxfp8_rounding = true;
};
struct StateFootprint {
  std::uint64_t rocm{}, cuda{};
};
class ForwardModel;
class ForwardSession {
 public:
  ~ForwardSession();
  ForwardSession(const ForwardSession&) = delete;
  ForwardSession& operator=(const ForwardSession&) = delete;
  // Consecutive, causal token execution. For intermediate prefill tokens,
  // logits=false avoids the expensive vocabulary projection.
  std::vector<float> Advance(std::uint32_t token, bool logits = true);
  std::vector<float> Prefill(std::span<const std::uint32_t> tokens);
  std::size_t position() const noexcept;
  std::size_t SnapshotBytes() const;
  void CaptureSnapshot(std::span<std::uint8_t> output);
  void RestoreSnapshot(std::span<const std::uint8_t> input);
  void Reset();
 private:
  friend class ForwardModel;
  struct Impl;
  explicit ForwardSession(std::unique_ptr<Impl>);
  std::unique_ptr<Impl> impl_;
};
class ForwardModel : public std::enable_shared_from_this<ForwardModel> {
 public:
  static std::shared_ptr<ForwardModel> Open(const ForwardOptions& options);
  ~ForwardModel();
  const Config& config() const;
  const PlacementPlan& placement() const;
  std::size_t context() const;
  StateFootprint StateBytes() const;
  std::size_t SnapshotBytes() const;
  std::unique_ptr<ForwardSession> NewSession();
 private:
  friend class ForwardSession;
  struct Impl;
  explicit ForwardModel(std::unique_ptr<Impl>);
  std::unique_ptr<Impl> impl_;
};
}  // namespace nemochonk
