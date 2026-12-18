#pragma once
#include "checkpoint.hpp"
#include "residency.hpp"
#include "gpu_allocators.hpp"

#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace nemochonk {
// Batch width used by ForwardSession::Prefill and the Gufo scheduling profile.
inline constexpr std::size_t kPrefillChunkTokens = 64;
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
struct ForwardEmbeddingOverride {
  std::size_t position{};
  std::span<const float> values;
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
  // Chunked causal prefill; set want_logits=false for intermediate chunks.
  std::vector<float> Prefill(std::span<const std::uint32_t> tokens, bool want_logits);
  // Chunked prefill replacing selected token embeddings by absolute position.
  std::vector<float> PrefillWithEmbeddings(
      std::span<const std::uint32_t> tokens, bool want_logits,
      std::span<const ForwardEmbeddingOverride> overrides);
  // Target final hidden state for the most recently executed token:
  // wide_residual_readout + norm, before the output projection. Zero-filled
  // after Reset/RestoreSnapshot or before the first execution.
  std::vector<float> FinalHidden() const;
  // Native MTP draft hooks backed by the checkpoint's mtp_* tensors.
  bool MtpEnabled() const noexcept;
  bool MtpReady() const noexcept;
  std::size_t MtpDepth() const noexcept;
  // Drafts tokens following next_token using the pending target hidden state.
  // Returns empty when MTP is disabled or not ready (for example after a
  // snapshot restore outside position zero).
  std::vector<std::uint32_t> Draft(std::uint32_t next_token,
                                   std::size_t depth = 0,
                                   std::vector<float>* last_logits = nullptr);
  // Invalidates MTP cache/pending state without touching target state.
  void ResetMtp();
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
  bool MtpEnabled() const noexcept;
  std::size_t MtpDepth() const noexcept;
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
