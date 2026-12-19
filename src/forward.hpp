#pragma once
#include "checkpoint.hpp"
#include "residency.hpp"
#include "gpu_allocators.hpp"

#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace nemochonk {
// Batch width used by ForwardSession::Prefill and the Gufo scheduling profile.
inline constexpr std::size_t kPrefillChunkTokens = 1024;
inline constexpr std::size_t kMaxPrefillChunkTokens = 1024;
// Maximum token count accepted by one transactional verification batch.
inline constexpr std::size_t kMaxBatchTokens = 8;
struct ForwardBatchResult {
  std::vector<std::uint32_t> tokens;
  // Row-major [tokens.size(), vocab] when logits were requested.
  std::vector<float> logits;
  // Row-major [tokens.size(), dim] final hidden states for every candidate.
  std::vector<float> hidden;
};
// Result of greedy verification of candidates [first, draft...]. `keep` is
// the accepted prefix length including `first`; when `stopped` is set the
// matching stop-token draft at candidate index `stop_index` is not committed.
struct ForwardVerifyPlan {
  std::size_t keep{};
  std::size_t accepted_drafts{};
  std::size_t stop_index{};
  bool stopped{false};
};
// Pure greedy verification planner. `predict(row)` returns the target token
// selected from logits row `row`, which is compared with candidates[row + 1].
template <class Predictor, class StopPredicate>
ForwardVerifyPlan PlanForwardVerify(std::span<const std::uint32_t> candidates,
                                   std::size_t max_tokens, Predictor predict,
                                   StopPredicate is_stop) {
  ForwardVerifyPlan plan;
  if (candidates.empty() || max_tokens == 0) return plan;
  plan.keep = 1;
  for (std::size_t i = 0; i + 1 < candidates.size(); ++i) {
    if (1 + plan.accepted_drafts >= max_tokens) break;
    if (predict(i) != candidates[i + 1]) break;
    if (is_stop(candidates[i + 1])) {
      plan.stopped = true;
      plan.stop_index = i + 1;
      break;
    }
    ++plan.accepted_drafts;
    plan.keep = i + 2;
  }
  return plan;
}
struct ForwardOptions {
  std::filesystem::path checkpoint;
  std::filesystem::path kernel_directory;
  PlacementOptions weights;
  std::size_t context = 131072;
  std::size_t prefill_chunk_tokens = kPrefillChunkTokens;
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
  using PrefillProgress = std::function<void(std::size_t)>;
  std::vector<float> Prefill(std::span<const std::uint32_t> tokens, bool want_logits,
                             const PrefillProgress& progress = {});
  // Chunked prefill replacing selected token embeddings by absolute position.
  std::vector<float> PrefillWithEmbeddings(
      std::span<const std::uint32_t> tokens, bool want_logits,
      std::span<const ForwardEmbeddingOverride> overrides,
      const PrefillProgress& progress = {});
  // Transactional batched target verification. Runs one batched layer traversal
  // over candidate tokens [first, drafts...] and returns per-row logits and
  // final hidden states. The target state is tentatively advanced through all
  // candidates until CommitPrefix(keep) commits the accepted prefix (fast path
  // when keep == tokens.size(), otherwise bounded GDP/row-slice checkpoints are
  // restored and only the accepted prefix is replayed) or RollbackBatch aborts.
  // position() remains at the pre-batch value while the transaction is open.
  ForwardBatchResult ForwardBatchAllLogits(
      std::span<const std::uint32_t> tokens, bool want_logits = true);
  void CommitPrefix(std::size_t keep);
  void RollbackBatch();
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
  void CaptureSnapshotPiece(std::size_t offset, std::span<std::uint8_t> output);
  void RestoreSnapshot(std::span<const std::uint8_t> input);
  // Continuation cache: immutable attention rows and a private recurrent frontier.
  std::size_t PrivateStateBytes() const;
  void CapturePrivateStatePiece(std::size_t offset, std::span<std::uint8_t> output);
  void RestorePrivateState(std::span<const std::uint8_t> input);
  std::size_t CacheRows(std::size_t component) const;
  void CaptureCacheRows(std::size_t component, std::size_t first,
                        std::span<std::uint8_t> output);
  void RestoreCacheRows(std::size_t component, std::size_t first,
                        std::span<const std::uint8_t> input);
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
  std::size_t PrefillChunkTokens() const noexcept;
  StateFootprint ScratchBytes() const;
  bool MtpEnabled() const noexcept;
  std::size_t MtpDepth() const noexcept;
  StateFootprint StateBytes() const;
  std::size_t SnapshotBytes() const;
  std::size_t PrivateStateBytes() const;
  std::vector<std::size_t> CacheRowSizes() const;
  std::unique_ptr<ForwardSession> NewSession();
 private:
  friend class ForwardSession;
  struct Impl;
  explicit ForwardModel(std::unique_ptr<Impl>);
  std::unique_ptr<Impl> impl_;
};
}  // namespace nemochonk
