#pragma once
#include "checkpoint.hpp"
#include "residency.hpp"
#include "gpu_allocators.hpp"

#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace nemochonk {
inline constexpr std::size_t kMaxMtpPrefillBatch = 64;
// Validates PrefillBatch arguments without touching device state.
inline const char* CheckMtpPrefillBatchArgs(
    std::span<const float> target_hidden_batch,
    std::span<const std::uint32_t> shifted_tokens,
    std::size_t first_position, std::size_t batch_rows, std::size_t dim,
    std::size_t context, std::uint64_t embed_rows,
    std::size_t max_batch = kMaxMtpPrefillBatch) {
  if (batch_rows == 0) return "MTP prefill batch size must be positive";
  if (batch_rows > max_batch)
    return "MTP prefill batch size exceeds kMaxPrefillBatch";
  if (dim == 0 || batch_rows > target_hidden_batch.size() / dim)
    return "MTP prefill hidden batch is too small";
  if (shifted_tokens.size() < batch_rows)
    return "MTP prefill token batch is too small";
  if (context == 0 || first_position >= context ||
      batch_rows > context - first_position)
    return "MTP prefill batch position outside context";
  for (std::size_t t = 0; t < batch_rows; ++t)
    if (std::uint64_t(shifted_tokens[t]) >= embed_rows)
      return "MTP prefill token outside embedding table";
  return nullptr;
}
// Shared target tensors used by the MTP head. In production these point at
// tok_embeddings.weight and output.weight from the same ResidentWeights. Tests
// may supply small synthetic BF16 tables with dim columns.
struct MtpSharedWeights {
  const DeviceTensor* embedding{};
  const DeviceTensor* lm_head{};
};
struct MtpOptions {
  std::filesystem::path kernel_directory;
  std::size_t context = 131072;
  int rocm_device = 0;
  int cuda_device = 0;
  RocmPlacement rocm_placement = RocmPlacement::kPinnedUma;
  bool mxfp8_rounding = true;
  // ForwardModel pre-rounds resident dense BF16 matrices in place; standalone
  // callers with raw checkpoint matrices must leave this false.
  bool dense_weights_prepacked = false;
};
struct MtpStepResult {
  std::uint32_t token{};
  std::vector<float> logits;
  std::vector<float> hidden;
};
class MtpModel;
class MtpSession {
 public:
  ~MtpSession();
  MtpSession(const MtpSession&) = delete;
  MtpSession& operator=(const MtpSession&) = delete;
  // One sequential MTP step. `hidden` is the target final hidden state h_P
  // (3072 floats), `next_token` is token t_{P+1}, and `position` is P, the
  // MTP KV/index cache row written before causal attention over rows 0..P.
  // The result token is the draft token predicted for target position P+2.
  MtpStepResult Step(std::span<const float> target_hidden, std::uint32_t next_token,
                     std::size_t position, bool return_logits = true,
                     bool return_hidden = false, bool compute_token = true);
  // Cache-only batched prompt prefill. Row t consumes trunk hidden h_P
  // and token t_{P+1}, writing MTP KV/index row P = first_position+t.
  // The single MTP layer has no recurrent state besides these cache rows;
  // attention output, FFN and final hidden/logits are unused in prompt prefill.
  // Caller retains the final trunk hidden as the pending row for the next token.
  // Batch size must be between 1 and kMaxPrefillBatch.
  static constexpr std::size_t kMaxPrefillBatch = kMaxMtpPrefillBatch;
  void PrefillBatch(std::span<const float> target_hidden_batch,
                    std::span<const std::uint32_t> shifted_tokens,
                    std::size_t first_position, std::size_t batch_rows);
  // Runs depth sequential draft steps starting at first_position. Step 0 uses
  // target_hidden and next_token. Each later step consumes the previous MTP
  // final hidden state and previous draft token at first_position + i.
  // Returns the draft tokens; if last_logits is non-null the last step's logits
  // are copied there. depth == 0 selects config().mtp_depth.
  std::vector<std::uint32_t> Draft(std::span<const float> target_hidden,
                                   std::uint32_t next_token,
                                   std::size_t first_position, std::size_t depth = 0,
                                   std::vector<float>* last_logits = nullptr);
  void Reset();
  // KV and indexer cache bytes owned by this session.
  static constexpr std::size_t kRowBytes = 528 + 132;
  std::size_t StateBytes() const;
  // Raw KV+index row backup/restore used by speculative transaction rollback.
  void CaptureRow(std::size_t position, std::span<std::uint8_t> output) const;
  void RestoreRow(std::size_t position, std::span<const std::uint8_t> input);
  void CaptureSnapshot(std::span<std::uint8_t> output) const;
  void CaptureSnapshotPiece(std::size_t offset, std::span<std::uint8_t> output) const;
  void RestoreSnapshot(std::span<const std::uint8_t> input);
  void RestoreSnapshotPiece(std::size_t offset, std::span<const std::uint8_t> input);
  // The caller overwrites stale rows by issuing the next Step at the correct
  // position; attention at position P reads only rows 0..P.
 private:
  friend class MtpModel;
  struct Impl;
  explicit MtpSession(std::unique_ptr<Impl>);
  std::unique_ptr<Impl> impl_;
};
class MtpModel : public std::enable_shared_from_this<MtpModel> {
 public:
  // `weights` must outlive the returned model and its sessions and must contain
  // every mtp_* tensor (enable PlacementOptions::mtp). open validates shapes,
  // dtypes, devices and builds the routed-expert pointer table once.
  static std::shared_ptr<MtpModel> Open(const Config& config,
                                        const ResidentWeights& weights,
                                        MtpSharedWeights shared,
                                        const MtpOptions& options);
  ~MtpModel();
  MtpModel(const MtpModel&) = delete;
  MtpModel& operator=(const MtpModel&) = delete;
  std::unique_ptr<MtpSession> NewSession();
  const Config& config() const;
  Device device() const;
  std::size_t context() const;
  std::size_t depth() const;
 private:
  friend class MtpSession;
  struct Impl;
  explicit MtpModel(std::unique_ptr<Impl>);
  std::unique_ptr<Impl> impl_;
};
}  // namespace nemochonk
