#pragma once
#include "checkpoint.hpp"
#include "residency.hpp"
#include "gpu_allocators.hpp"

#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace nemochonk {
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
  std::size_t StateBytes() const;
  void CaptureSnapshot(std::span<std::uint8_t> output) const;
  void RestoreSnapshot(std::span<const std::uint8_t> input);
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
