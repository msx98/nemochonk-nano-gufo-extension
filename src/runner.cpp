#include "runner.hpp"
#include "chat_template.hpp"
#include "forward.hpp"
#include "tokenizer.hpp"
#include "vision.hpp"

#include <gufo/ext/cache.hpp>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/host.hpp>
#include <gufo/ext/host_budget.hpp>
#include <gufo/ext/image.hpp>
#include <gufo/ext/sampling.hpp>
#include <gufo/ext/sha256.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nemochonk {
namespace {
using gufo::ext::TextDecodeSelection;
using gufo::ext::TextDecodeStep;
using gufo::ext::TextExecutionPlan;
using gufo::ext::TextModelRunner;
using gufo::ext::TextPrefillStep;
using gufo::ext::TextRunnerDescriptor;
using gufo::ext::TextRunnerResourceClaim;
using gufo::ext::TextRunnerState;
using gufo::ext::TextRunnerToken;

constexpr std::size_t kVocab = 262144;

struct NemoPromptImage {
  ImageGrid grid;
  PreparedImage prepared;
  std::array<std::uint8_t, 32> digest{};
  std::size_t first{0};
  std::size_t tokens{0};
  std::size_t image_tokens{0};
  mutable std::mutex mutex;
  mutable bool encoded{false};
  mutable std::vector<float> embeddings;
};

struct NemoPromptContext final : gufo::ext::TextPromptContext {
  std::vector<std::shared_ptr<NemoPromptImage>> images;

  [[nodiscard]] std::size_t PrefillStop(std::size_t position,
                                        bool up) const override {
    for (const auto& image : images) {
      const auto begin = image->first;
      const auto end = begin + image->tokens;
      if (position > begin && position < end) return up ? end : begin;
    }
    return position;
  }
};

class NemoState;
class NemoCacheSlot final : public gufo::cache::Slot {
 public:
  bool IsValid() const noexcept override { return !restoring && !restore_failed; }
  bool restoring{false}, restore_failed{false};
  std::vector<gufo::cache::Rows> restore_positions;
  std::vector<std::vector<std::pair<gufo::cache::Rows,gufo::cache::Rows>>> restored_rows;
  ForwardSession& EnsureSession() {
    if (!session) {
      if (!model) throw std::logic_error("nemochonk slot has no model");
      session = model->NewSession();
    }
    return *session;
  }
  [[nodiscard]] std::size_t position() const noexcept {
    return session ? session->position() : 0;
  }
  NemoState* state{nullptr};
  std::shared_ptr<ForwardModel> model;
  std::unique_ptr<ForwardSession> session;
  std::vector<float> logits;
  bool has_logits{false};
};

class OkSignal final : public gufo::cache::CompletionSignal {
 public:
  bool Ready() const noexcept override { return true; }
  gufo::cache::TransferResult Wait() noexcept override {
    return gufo::cache::TransferResult::kSucceeded;
  }
};

gufo::cache::Completion Immediate() {
  return gufo::cache::Completion(std::make_unique<OkSignal>());
}

class NemoCacheAdapter final : public gufo::cache::Adapter {
 public:
  NemoCacheAdapter(std::shared_ptr<ForwardModel> model, std::size_t snapshot_bytes,
               std::uint32_t max_context, std::size_t prefill_chunk_tokens)
      : model_(std::move(model)), snapshot_bytes_(snapshot_bytes),
        max_context_(max_context),
        prefill_chunk_tokens_(prefill_chunk_tokens) {
    descriptors_.push_back({.id={1}, .layout_version=1,
        .kind=gufo::cache::ComponentKind::kPrivateState,
        .state_bytes=snapshot_bytes});
    for(const auto row_bytes:model_->CacheRowSizes()) {
      descriptors_.push_back({
          .id={static_cast<std::uint32_t>(descriptors_.size()+1)},
          .layout_version=1, .kind=gufo::cache::ComponentKind::kAppendRows,
          .row_bytes=row_bytes, .rows_per_chunk=1024});
    }
  }
  gufo::cache::Capabilities GetCapabilities() const override {
    return {.continuation = true,
            .persistent_encoding = true,
            .inline_disk_capture = true};
  }
  std::vector<gufo::cache::BackingClass> BackingPlan(
      std::size_t ram) const override {
    // Shared pages serve both append chunks and private frontiers.
    constexpr std::size_t page=65536, per_block=1024, header=4096;
    const auto budget=ram>(4ULL<<20)?(ram-(4ULL<<20))/10*9:0;
    if(budget<=header) return {};
    const auto blocks=(budget-header)/(page+per_block);
    if(!blocks) return {};
    return {{page,blocks,header+blocks*per_block}};
  }
  std::span<const gufo::cache::ComponentDescriptor> Components() const override {
    return descriptors_;
  }
  gufo::cache::Identity CompatibilityIdentity() const override {
    gufo::cache::Identity identity{'n', 'e', 'm', 'o', 'c', 'h', 'o', 'n',
                                   'k', 'v', '5'};
    for (unsigned i = 0; i < 8; ++i)
      identity.push_back(static_cast<std::uint8_t>(snapshot_bytes_ >> (8 * i)));
    for (unsigned i = 0; i < 4; ++i)
      identity.push_back(static_cast<std::uint8_t>(max_context_ >> (8 * i)));
    for (unsigned i=0;i<4;++i)
      identity.push_back(static_cast<std::uint8_t>(prefill_chunk_tokens_ >> (8*i)));
    return identity;
  }
  std::unique_ptr<gufo::cache::Slot> CreateSlot(
      gufo::cache::MutationGuard&) override {
    auto slot = std::make_unique<NemoCacheSlot>();
    slot->model = model_;
    return slot;
  }
  std::vector<gufo::cache::ComponentPosition> Positions(
      const gufo::cache::Slot&) const override;
  std::vector<gufo::cache::Rows> PlanPrefill(const gufo::cache::Slot&,
                                             gufo::cache::Rows first,
                                             gufo::cache::Rows end) const override {
    std::vector<gufo::cache::Rows> plan;
    if (end <= first) return plan;
    for (auto at = first; at < end;) {
      at = std::min(end, at + prefill_chunk_tokens_);
      plan.push_back(at);
    }
    return plan;
  }
  void BeginRestore(gufo::cache::Slot&,
                    std::span<const gufo::cache::ComponentPosition>) override;
  gufo::cache::Completion CapturePrivate(const gufo::cache::Slot&,
                                         gufo::cache::ComponentId,
                                         std::span<std::byte>,
                                         gufo::cache::Stream&) override;
  gufo::cache::Completion CopyRowsOut(const gufo::cache::Slot&,
                                      gufo::cache::ComponentId,
                                      gufo::cache::Rows, gufo::cache::Rows,
                                      std::span<std::byte>,
                                      gufo::cache::Stream&) override;
  gufo::cache::Completion CopyRowsIn(gufo::cache::Slot&,
                                     gufo::cache::ComponentId,
                                     gufo::cache::Rows, gufo::cache::Rows,
                                     std::span<const std::byte>,
                                     gufo::cache::Stream&) override;
  gufo::cache::Completion CapturePrivatePiece(
      const gufo::cache::Slot&, gufo::cache::ComponentId, std::size_t,
      std::span<std::byte>, gufo::cache::Stream&) override;
  gufo::cache::Completion LoadPrivate(gufo::cache::Slot&,
                                      gufo::cache::ComponentId,
                                      std::span<const std::byte>,
                                      gufo::cache::Stream&) override;
  gufo::cache::Completion LoadPrivatePiece(
      gufo::cache::Slot&, gufo::cache::ComponentId, std::size_t,
      std::span<const std::byte>, gufo::cache::Stream&) override;
  bool Validate(gufo::cache::Slot&,
                std::span<const gufo::cache::ComponentPosition>) override;
  bool Invalidate(gufo::cache::Slot&) noexcept override;
 private:
  std::shared_ptr<ForwardModel> model_;
  std::size_t snapshot_bytes_;
  std::uint32_t max_context_;
  std::size_t prefill_chunk_tokens_;
  std::vector<gufo::cache::ComponentDescriptor> descriptors_;
};

class NemoState final : public TextRunnerState {
 public:
  NemoState(std::shared_ptr<ForwardModel> model, NemoCacheSlot& slot)
      : parent_(std::move(model)), slot_(&slot),
        session_(&slot.EnsureSession()) {
    slot_->state = this;
  }
  ~NemoState() override {
    if (slot_ != nullptr && slot_->state == this) slot_->state = nullptr;
  }
  void Invalidate() noexcept override {
    try {
      session_->Reset();
    } catch (...) {
    }
    slot_->logits.clear();
    slot_->has_logits = false;
    slot_->restoring = false;
    slot_->restore_failed = false;
    slot_->restore_positions.clear();
    slot_->restored_rows.clear();
    restoring_ = false;
    restore_ready_ = false;
    restore_buffer_.clear();
    restore_ranges_.clear();
    restore_received_ = 0;
  }
  void SetCancellationCheck(const CancellationCheck& check) override {
    cancelled_ = check;
  }
  [[nodiscard]] std::size_t position() const { return session_->position(); }
  [[nodiscard]] ForwardSession& session() { return *session_; }
  [[nodiscard]] const ForwardSession& session() const { return *session_; }
  std::vector<float>& logits() { return slot_->logits; }
  [[nodiscard]] const std::vector<float>& logits() const {
    return slot_->logits;
  }
  void SetLogits(std::vector<float> values) {
    slot_->logits = std::move(values);
    slot_->has_logits = !slot_->logits.empty();
  }
  [[nodiscard]] bool has_logits() const { return slot_->has_logits; }
  void ClearLogits() {
    slot_->logits.clear();
    slot_->has_logits = false;
  }
  [[nodiscard]] bool cancelled() const {
    return cancelled_ && cancelled_();
  }
  void SetPrompt(std::shared_ptr<const NemoPromptContext> prompt) {
    prompt_ = std::move(prompt);
  }
  [[nodiscard]] const std::shared_ptr<const NemoPromptContext>& prompt()
      const {
    return prompt_;
  }
  void CaptureSnapshot(std::span<std::byte> bytes) {
    const auto session_bytes = session_->PrivateStateBytes();
    const auto expected = session_bytes + 8 + kVocab * sizeof(float);
    if (bytes.size() != expected)
      throw std::logic_error("nemochonk snapshot size mismatch");
    auto raw = std::span<std::uint8_t>(
        reinterpret_cast<std::uint8_t*>(bytes.data()), bytes.size());
    session_->CapturePrivateStatePiece(0,raw.first(session_bytes));
    const auto has_logits = slot_->has_logits &&
                            slot_->logits.size() == kVocab;
    const std::uint64_t has = has_logits ? 1 : 0;
    std::memcpy(raw.data() + session_bytes, &has, 8);
    auto* out = raw.data() + session_bytes + 8;
    if (has != 0)
      std::memcpy(out, slot_->logits.data(), kVocab * sizeof(float));
    else
      std::memset(out, 0, kVocab * sizeof(float));
  }
  [[nodiscard]] std::size_t snapshot_bytes() const {
    return session_->PrivateStateBytes() + 8 + kVocab * sizeof(float);
  }
  void RestoreSnapshot(std::span<const std::byte> bytes) {
    const auto session_bytes = session_->PrivateStateBytes();
    const auto expected = session_bytes + 8 + kVocab * sizeof(float);
    if (bytes.size() != expected)
      throw std::logic_error("nemochonk snapshot size mismatch");
    auto raw = std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size());
    session_->RestorePrivateState(raw.first(session_bytes));
    std::uint64_t has{};
    std::memcpy(&has, raw.data() + session_bytes, 8);
    if (has != 0) {
      slot_->logits.resize(kVocab);
      std::memcpy(slot_->logits.data(), raw.data() + session_bytes + 8,
                  kVocab * sizeof(float));
      slot_->has_logits = true;
    } else {
      slot_->logits.clear();
      slot_->has_logits = false;
    }
  }
  void CaptureSnapshotPiece(std::size_t offset, std::span<std::byte> bytes) {
    const auto total = snapshot_bytes();
    if (offset > total || bytes.size() > total - offset)
      throw std::invalid_argument("nemochonk snapshot piece outside state");
    const auto session_bytes = session_->PrivateStateBytes();
    auto raw = std::span<std::uint8_t>(
        reinterpret_cast<std::uint8_t*>(bytes.data()), bytes.size());
    if (offset < session_bytes) {
      const auto n = std::min(raw.size(), session_bytes - offset);
      session_->CapturePrivateStatePiece(offset, raw.first(n));
      raw = raw.subspan(n);
      offset += n;
    }
    if (raw.empty()) return;
    const std::uint64_t has = slot_->has_logits && slot_->logits.size() == kVocab;
    auto at = offset - session_bytes;
    if (at < sizeof has) {
      const auto n = std::min(raw.size(), sizeof has - at);
      std::memcpy(raw.data(), reinterpret_cast<const std::uint8_t*>(&has) + at, n);
      raw = raw.subspan(n);
      at += n;
    }
    if (raw.empty()) return;
    if (has)
      std::memcpy(raw.data(), reinterpret_cast<const std::uint8_t*>(slot_->logits.data()) + at - sizeof has, raw.size());
    else
      std::memset(raw.data(), 0, raw.size());
  }
  void BeginRestore() {
    restoring_ = true;
    restore_ready_ = false;
    restore_buffer_.clear();
    restore_ranges_.clear();
    restore_received_ = 0;
  }
  void LoadSnapshotWhole(std::span<const std::byte> bytes) {
    RestoreSnapshot(bytes);
    restoring_ = false;
    restore_ready_ = true;
    restore_buffer_.clear();
    restore_ranges_.clear();
    restore_received_ = 0;
  }
  void LoadSnapshotPiece(std::size_t offset, std::span<const std::byte> bytes) {
    if (!restoring_)
      throw std::logic_error("nemochonk restore has not begun");
    const auto total = snapshot_bytes();
    if (offset > total || bytes.size() > total - offset)
      throw std::invalid_argument("nemochonk restore piece outside state");
    if (bytes.empty()) return;
    const auto end = offset + bytes.size();
    auto next = std::lower_bound(
        restore_ranges_.begin(), restore_ranges_.end(), offset,
        [](const auto& range, std::size_t value) { return range.first < value; });
    if ((next != restore_ranges_.end() && next->first < end) ||
        (next != restore_ranges_.begin() && std::prev(next)->second > offset))
      throw std::invalid_argument("nemochonk restore pieces overlap");
    if (restore_buffer_.empty()) restore_buffer_.resize(total);
    std::memcpy(restore_buffer_.data() + offset, bytes.data(), bytes.size());
    restore_ranges_.insert(next, {offset, end});
    restore_received_ += bytes.size();
    if (restore_received_ == total) {
      auto finished = std::move(restore_buffer_);
      restore_buffer_.clear();
      restore_ranges_.clear();
      restore_received_ = 0;
      RestoreSnapshot(finished);
      restoring_ = false;
      restore_ready_ = true;
    }
  }
  [[nodiscard]] bool ValidateRestore() const noexcept {
    return !restoring_ && restore_ready_;
  }
 private:
  std::shared_ptr<ForwardModel> parent_;
  NemoCacheSlot* slot_{nullptr};
  ForwardSession* session_{nullptr};
  std::shared_ptr<const NemoPromptContext> prompt_;
  CancellationCheck cancelled_;
  bool restoring_{false};
  bool restore_ready_{false};
  std::vector<std::byte> restore_buffer_;
  std::vector<std::pair<std::size_t, std::size_t>> restore_ranges_;
  std::size_t restore_received_{0};
};

std::vector<gufo::cache::ComponentPosition> NemoCacheAdapter::Positions(
    const gufo::cache::Slot& slot) const {
  const auto* value=dynamic_cast<const NemoCacheSlot*>(&slot);
  if(!value) throw std::invalid_argument("unknown nemochonk slot");
  std::vector<gufo::cache::ComponentPosition> positions;
  for(std::size_t i=0;i<descriptors_.size();++i) {
    const auto rows=i==0?value->position():
        (value->session?value->session->CacheRows(i-1):0);
    positions.push_back({.id=descriptors_[i].id,.valid_rows=rows});
  }
  return positions;
}

void NemoCacheAdapter::BeginRestore(
    gufo::cache::Slot& slot,
    std::span<const gufo::cache::ComponentPosition> positions) {
  auto* value=dynamic_cast<NemoCacheSlot*>(&slot);
  if(!value||!value->state||!value->IsValid())
    throw std::logic_error("nemochonk slot cannot restore");
  if(positions.size()!=descriptors_.size())
    throw std::invalid_argument("incorrect nemochonk restore components");
  std::vector<gufo::cache::Rows> rows(descriptors_.size());
  std::vector<bool> seen(descriptors_.size());
  for(const auto& p:positions) {
    if(!p.id.value||p.id.value>rows.size()||seen[p.id.value-1]||
       p.valid_rows>max_context_)
      throw std::invalid_argument("invalid nemochonk restore position");
    seen[p.id.value-1]=true;
    rows[p.id.value-1]=p.valid_rows;
  }
  // The target rows and the recurrent state advance together; MTP is shifted.
  for(std::size_t i=1;i<rows.size();++i) {
    const bool mtp=model_->MtpEnabled()&&i>=rows.size()-2;
    if(mtp?(rows[i]!=0&&rows[i]!=(rows[0]?rows[0]-1:0)):rows[i]!=rows[0])
      throw std::invalid_argument("incoherent nemochonk restore positions");
  }
  value->restore_positions=std::move(rows);
  value->restored_rows.assign(descriptors_.size(),{});
  value->state->BeginRestore();
  value->restoring=true;
}

gufo::cache::Completion NemoCacheAdapter::CopyRowsOut(
    const gufo::cache::Slot& slot, gufo::cache::ComponentId id,
    gufo::cache::Rows first, gufo::cache::Rows end,
    std::span<std::byte> bytes, gufo::cache::Stream&) {
  const auto* value=dynamic_cast<const NemoCacheSlot*>(&slot);
  if(!value||!value->state||!value->IsValid()||id.value<2||
      id.value>descriptors_.size()||first>end||
      end>value->session->CacheRows(id.value-2)||
      bytes.size()!=(end-first)*descriptors_[id.value-1].row_bytes)
    throw std::invalid_argument("invalid nemochonk cache capture");
  value->session->CaptureCacheRows(id.value-2,first,
      {reinterpret_cast<std::uint8_t*>(bytes.data()),bytes.size()});
  return Immediate();
}

gufo::cache::Completion NemoCacheAdapter::CopyRowsIn(
    gufo::cache::Slot& slot, gufo::cache::ComponentId id,
    gufo::cache::Rows first, gufo::cache::Rows end,
    std::span<const std::byte> bytes, gufo::cache::Stream&) {
  auto* value=dynamic_cast<NemoCacheSlot*>(&slot);
  if(!value||!value->restoring||value->restore_failed)
    throw std::logic_error("nemochonk restore has not begun");
  try {
    if(id.value<2||id.value>descriptors_.size()||first>=end||
       end>value->restore_positions[id.value-1]||
       bytes.size()!=(end-first)*descriptors_[id.value-1].row_bytes)
      throw std::invalid_argument("invalid nemochonk cache restore");
    auto& ranges=value->restored_rows[id.value-1];
    auto next=std::lower_bound(ranges.begin(),ranges.end(),first,
        [](const auto& r,auto at){return r.first<at;});
    if((next!=ranges.end()&&next->first<end)||
       (next!=ranges.begin()&&std::prev(next)->second>first))
      throw std::invalid_argument("nemochonk restore rows overlap");
    value->session->RestoreCacheRows(id.value-2,first,
        {reinterpret_cast<const std::uint8_t*>(bytes.data()),bytes.size()});
    ranges.insert(next,{first,end});
    return Immediate();
  } catch(...) {
    value->restore_failed=true;
    throw;
  }
}

gufo::cache::Completion NemoCacheAdapter::CapturePrivate(
    const gufo::cache::Slot& slot, gufo::cache::ComponentId id,
    std::span<std::byte> bytes, gufo::cache::Stream&) {
  if (id.value != 1) throw std::invalid_argument("unknown nemochonk component");
  const auto* value = dynamic_cast<const NemoCacheSlot*>(&slot);
  if (value == nullptr || value->state == nullptr)
    throw std::logic_error("nemochonk slot has no bound state");
  value->state->CaptureSnapshot(bytes);
  return Immediate();
}

gufo::cache::Completion NemoCacheAdapter::CapturePrivatePiece(
    const gufo::cache::Slot& slot, gufo::cache::ComponentId id,
    std::size_t offset, std::span<std::byte> bytes, gufo::cache::Stream&) {
  if (id.value != 1) throw std::invalid_argument("unknown nemochonk component");
  const auto* value = dynamic_cast<const NemoCacheSlot*>(&slot);
  if (value == nullptr || value->state == nullptr)
    throw std::logic_error("nemochonk slot has no bound state");
  value->state->CaptureSnapshotPiece(offset, bytes);
  return Immediate();
}

gufo::cache::Completion NemoCacheAdapter::LoadPrivate(
    gufo::cache::Slot& slot, gufo::cache::ComponentId id,
    std::span<const std::byte> bytes, gufo::cache::Stream&) {
  auto* value=dynamic_cast<NemoCacheSlot*>(&slot);
  if(!value||!value->state||!value->restoring||value->restore_failed)
    throw std::logic_error("nemochonk restore has not begun");
  try {
    if(id.value!=1||value->state->ValidateRestore())
      throw std::invalid_argument("invalid nemochonk private restore");
    value->state->LoadSnapshotWhole(bytes);
    return Immediate();
  } catch(...) {
    value->restore_failed=true;
    throw;
  }
}

gufo::cache::Completion NemoCacheAdapter::LoadPrivatePiece(
    gufo::cache::Slot& slot, gufo::cache::ComponentId id, std::size_t offset,
    std::span<const std::byte> bytes, gufo::cache::Stream&) {
  auto* value=dynamic_cast<NemoCacheSlot*>(&slot);
  if(!value||!value->state||!value->restoring||value->restore_failed)
    throw std::logic_error("nemochonk restore has not begun");
  try {
    if(id.value!=1||value->state->ValidateRestore())
      throw std::invalid_argument("invalid nemochonk private restore");
    value->state->LoadSnapshotPiece(offset, bytes);
    return Immediate();
  } catch(...) {
    value->restore_failed=true;
    throw;
  }
}

bool NemoCacheAdapter::Validate(
    gufo::cache::Slot& slot,
    std::span<const gufo::cache::ComponentPosition> positions) {
  auto* value=dynamic_cast<NemoCacheSlot*>(&slot);
  if(!value||!value->restoring)
    throw std::logic_error("nemochonk restore has not begun");
  const auto fail=[&]{value->restore_failed=true;return false;};
  if(value->restore_failed||!value->state||!value->state->ValidateRestore()||
     positions.size()!=descriptors_.size()) return fail();
  const auto actual=Positions(slot);
  std::vector<bool> seen(descriptors_.size());
  for(const auto& p:positions) {
    if(!p.id.value||p.id.value>actual.size()||seen[p.id.value-1]||
       p!=actual[p.id.value-1]||p.valid_rows!=value->restore_positions[p.id.value-1])
      return fail();
    seen[p.id.value-1]=true;
  }
  for(std::size_t i=1;i<actual.size();++i) {
    gufo::cache::Rows at=0;
    for(const auto& [first,end]:value->restored_rows[i]) {
      if(first!=at) return fail();
      at=end;
    }
    if(at!=actual[i].valid_rows) return fail();
  }
  value->restoring=false;
  value->restore_positions.clear();
  value->restored_rows.clear();
  return true;
}

bool NemoCacheAdapter::Invalidate(gufo::cache::Slot& slot) noexcept {
  auto* value = dynamic_cast<NemoCacheSlot*>(&slot);
  if (value == nullptr) return true;
  if (value->state != nullptr) {
    value->state->Invalidate();
    return true;
  }
  if (value->session != nullptr) {
    try {
      value->session->Reset();
    } catch (...) {
    }
  }
  value->logits.clear();
  value->has_logits = false;
  value->restoring=false;
  value->restore_failed=false;
  value->restore_positions.clear();
  value->restored_rows.clear();
  return true;
}

NemoState& RequireState(TextRunnerState& state) {
  auto* value = dynamic_cast<NemoState*>(&state);
  if (value == nullptr)
    throw std::invalid_argument("state does not belong to nemochonk runner");
  return *value;
}

class NemoRunner final : public gufo::ext::HipTextModelRunner {
 public:
  NemoRunner(std::shared_ptr<ForwardModel> model,
             std::unique_ptr<TekkenTokenizer> tokenizer,
             std::uint32_t max_context, std::filesystem::path checkpoint,
             std::filesystem::path kernel_directory,
             std::size_t draft_depth)
      : model_(std::move(model)),
        tokenizer_(std::move(tokenizer)),
        max_context_(std::max<std::uint32_t>(
            1, std::min<std::uint32_t>(max_context, model_->context()))),
        snapshot_bytes_(model_->PrivateStateBytes() + 8 + kVocab * sizeof(float)),
        checkpoint_(std::move(checkpoint)),
        kernel_directory_(std::move(kernel_directory)),
        draft_depth_(draft_depth) {}

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = "nemochonk-nano",
        .state_abi = "nemochonk-nano-v1",
        .max_context = max_context_,
        .capabilities =
            {
                .supports_vision = true,
                .incremental_prefill = true,
                .final_token_advance_required = true,
                .incremental_text_is_exact = false,
                .multi_token_decode = draft_depth_ > 0,
                .batched_multi_token_decode = false,
                .prefix_reuse = true,
            },
        .scheduling =
            {
                .pass_tokens = model_->PrefillChunkTokens(),
                .max_layer_groups = 1,
                .max_yield_decode_width = 1,
            },
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    const auto state = model_->StateBytes();
    const auto scratch = model_->ScratchBytes();
    return {
        .resident_weights_bytes =
            model_->placement().rocm_bytes + model_->placement().cuda_bytes,
        .per_request_state_bytes =
            state.rocm + state.cuda + scratch.rocm + scratch.cuda + (std::size_t{64} << 20),
        .temporary_scratch_bytes = 0,
        .retained_snapshot_capacity_bytes = std::size_t{1024} << 20,
        .retained_snapshot_ceiling_bytes = std::size_t{1024} << 20,
        .requires_device_runtime_lock = true,
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans()
      const override {
    return {{.kind = gufo::ext::TextExecutionPlanKind::kSerial,
             .physical_width = 1}};
  }

  [[nodiscard]] std::shared_ptr<const gufo::sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const gufo::sampling::ConstraintVocabulary>(
        262144, [this](std::uint32_t id) {
          return gufo::sampling::ConstraintVocabulary::Piece{
              std::string(tokenizer_->TokenBytes(id)),
              tokenizer_->IsStop(id)};
        });
  }

  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return 262144;
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    return tokenizer_->Encode(text, false);
  }

  [[nodiscard]] gufo::ext::ReasoningTags ReasoningBudgetTags() const override {
    return chat_template::ReasoningBudgetTags();
  }

  [[nodiscard]] gufo::ext::ReasoningMarkup ReasoningDelimiters()
      const override {
    return chat_template::ReasoningDelimiters();
  }

  [[nodiscard]] std::string ToolDialectId() const override {
    return "mistral";
  }

  [[nodiscard]] gufo::ext::InitialOutputState InitialOutputState(
      const gufo::ext::ChatRequest& request) const override {
    return chat_template::InitialOutputState(request);
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const gufo::ext::ChatRequest& request) const override {
    const auto rendered =
        chat_template::RenderAndTokenize(*tokenizer_, request);
    if (!rendered) return std::nullopt;
    return std::vector<TextRunnerToken>(rendered->begin(), rendered->end());
  }

  [[nodiscard]] std::optional<gufo::ext::TextPreparedPrompt> PreparePrompt(
      const gufo::ext::ChatRequest& request) const override {
    bool has_images = false;
    for (const auto& message : request.messages)
      if (!message.images.empty()) has_images = true;
    if (!has_images) {
      auto tokens = RenderAndTokenize(request);
      if (!tokens) return std::nullopt;
      return gufo::ext::TextPreparedPrompt{std::move(*tokens), {}, 0};
    }
    if (request.messages.empty()) return std::nullopt;
    auto make_image =
        [&](const gufo::ext::ChatMessage::ImagePart& part) {
          if (!part.bytes || part.bytes->empty())
            throw std::invalid_argument("empty image");
          gufo::core::Image decoded;
          try {
            decoded = gufo::core::DecodeImage(*part.bytes);
          } catch (const std::exception& error) {
            throw std::invalid_argument(std::string("image decode failed: ") +
                                        error.what());
          }
          if (decoded.width == 0 || decoded.height == 0 ||
              decoded.width > std::numeric_limits<int>::max() ||
              decoded.height > std::numeric_limits<int>::max())
            throw std::invalid_argument("invalid image dimensions");
          const auto width = static_cast<int>(decoded.width);
          const auto height = static_cast<int>(decoded.height);
          if (decoded.pixels.size() !=
              static_cast<std::size_t>(width) * height * 3)
            throw std::invalid_argument("invalid decoded image pixels");
          auto image = std::make_shared<NemoPromptImage>();
          image->grid = PlanImage(width, height);
          image->prepared =
              PreprocessRgb8(decoded.pixels.data(), width, height);
          image->image_tokens = static_cast<std::size_t>(image->grid.token_rows) *
                                image->grid.token_cols;
          image->tokens = static_cast<std::size_t>(image->grid.token_rows) *
                          (image->grid.token_cols + 1);
          gufo::crypto::Sha256Hasher hash;
          const std::uint64_t dims[2] = {decoded.width, decoded.height};
          hash.Update({reinterpret_cast<const std::uint8_t*>(dims),
                       sizeof dims});
          hash.Update(decoded.pixels);
          image->digest = hash.Finish();
          return image;
        };
    std::vector<chat_template::Piece> pieces;
    if (!chat_template::Render(request, &pieces, nullptr))
      return std::nullopt;
    std::vector<std::shared_ptr<NemoPromptImage>> images;
    std::vector<TextRunnerToken> tokens;
    auto append_text = [&](std::string_view text) {
      const auto body = tokenizer_->Encode(text, false);
      tokens.insert(tokens.end(), body.begin(), body.end());
    };
    auto append_content = [&](const gufo::ext::ChatMessage& message,
                              std::size_t begin, std::size_t end) {
      std::size_t cursor = std::min(begin, message.content.size());
      const std::size_t limit = std::min(end, message.content.size());
      for (const auto& part : message.images) {
        const auto at = std::min(part.offset, message.content.size());
        if (at < cursor)
          throw std::invalid_argument("image offsets must be ascending");
        if (at > limit) break;
        if (at > cursor)
          append_text(std::string_view(message.content)
                          .substr(cursor, at - cursor));
        auto image = make_image(part);
        image->first = tokens.size();
        const auto placeholders = PlaceholderTokens(image->grid);
        if (placeholders.size() != image->tokens)
          throw std::logic_error("image placeholder count mismatch");
        tokens.insert(tokens.end(), placeholders.begin(), placeholders.end());
        images.push_back(std::move(image));
        cursor = at;
      }
      if (cursor < limit)
        append_text(std::string_view(message.content)
                        .substr(cursor, limit - cursor));
    };
    for (const auto& piece : pieces) {
      if (piece.kind == chat_template::PieceKind::kSpecial) {
        tokens.push_back(chat_template::RequireSpecial(*tokenizer_, piece.text));
      } else if (piece.kind == chat_template::PieceKind::kText) {
        append_text(piece.text);
      } else {
        append_content(request.messages[piece.message_index], piece.begin,
                       piece.end);
      }
    }
    auto context = std::make_shared<NemoPromptContext>();
    gufo::crypto::Sha256Hasher running;
    constexpr std::string_view kIdentity = "nemochonk-vision-v1";
    running.Update({reinterpret_cast<const std::uint8_t*>(kIdentity.data()),
                    kIdentity.size()});
    for (const auto& image : images) {
      const auto before = running.Digest();
      context->cache_prefixes.push_back(
          {image->first,
           image == images.front()
               ? std::vector<std::uint8_t>{}
               : std::vector<std::uint8_t>(before.begin(), before.end())});
      const std::uint64_t position[2] = {
          static_cast<std::uint64_t>(image->first),
          static_cast<std::uint64_t>(image->tokens)};
      running.Update({reinterpret_cast<const std::uint8_t*>(position),
                      sizeof position});
      running.Update(image->digest);
    }
    const auto full = running.Finish();
    context->cache_identity.assign(full.begin(), full.end());
    // Preserve the last complete image even when later text or assistant
    // framing changes. CacheIdentity() includes all images through this edge.
    const auto image_boundary = images.empty() ? 0 : images.back()->first + images.back()->tokens;
    context->images = std::move(images);
    return gufo::ext::TextPreparedPrompt{std::move(tokens),
                                         std::move(context), image_boundary};
  }

  [[nodiscard]] std::optional<std::size_t> CountPromptTokens(
      const gufo::ext::ChatRequest& request) const override {
    const auto prompt = PreparePrompt(request);
    if (!prompt) return std::nullopt;
    return prompt->tokens.size();
  }

  void SetPromptContext(
      TextRunnerState& state,
      std::shared_ptr<const gufo::ext::TextPromptContext> context) const override {
    auto& value = RequireState(state);
    if (!context) {
      value.SetPrompt({});
      return;
    }
    auto* prompt = dynamic_cast<const NemoPromptContext*>(context.get());
    if (prompt == nullptr)
      throw std::invalid_argument("invalid nemochonk prompt context");
    value.SetPrompt(
        std::static_pointer_cast<const NemoPromptContext>(std::move(context)));
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    std::vector<TokenId> ids(tokens.begin(), tokens.end());
    return tokenizer_->Decode(ids);
  }

  [[nodiscard]] std::unique_ptr<gufo::cache::ComponentCacheResources>
  CreateComponentCacheResources(gufo::cache::ResourceLedger& ledger,
                                std::size_t) const override {
    gufo::hip::ComponentCacheHooks hooks;
    hooks.host_ceiling = [] { return std::size_t{6} << 30; };
    return gufo::hip::CreateHipComponentCacheResources(
        std::make_unique<NemoCacheAdapter>(model_, snapshot_bytes_, max_context_,
                                       model_->PrefillChunkTokens()),
        ledger, std::move(hooks));
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      gufo::cache::Adapter& adapter, gufo::cache::Slot& slot) const override {
    auto* empty_adapter = dynamic_cast<NemoCacheAdapter*>(&adapter);
    auto* empty_slot = dynamic_cast<NemoCacheSlot*>(&slot);
    if (empty_adapter == nullptr || empty_slot == nullptr)
      throw std::logic_error("nemochonk adapter slot mismatch");
    if (!empty_slot->model) empty_slot->model = model_;
    return std::make_unique<NemoState>(model_, *empty_slot);
  }

  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t position) const override {
    auto& value = RequireState(state);
    if (position == 0) {
      value.Invalidate();
      return;
    }
    if (position != value.position())
      throw std::logic_error("nemochonk cannot restore component state");
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& value = RequireState(state);
    if (offset != value.position())
      throw std::logic_error("prefill offset does not match state position");
    if (offset >= prompt.size())
      throw std::logic_error("prefill has no remaining tokens");
    if (max_input_tokens == 0)
      throw std::invalid_argument("prefill budget is zero");
    const std::size_t consumed =
        std::min<std::size_t>({max_input_tokens, prompt.size() - offset,
                               max_context_ - offset});
    if (consumed == 0) return {.consumed_tokens = 0, .decode_ready = true};
    const std::size_t end = offset + consumed;
    std::vector<std::uint32_t> ids;
    ids.reserve(consumed);
    for (std::size_t i = offset; i < end; ++i)
      ids.push_back(static_cast<std::uint32_t>(prompt[i]));
    std::vector<ForwardEmbeddingOverride> overrides;
    if (value.prompt()) {
      const std::size_t dim = model_->config().dim;
      for (const auto& image : value.prompt()->images) {
        const std::size_t image_end = image->first + image->tokens;
        if (image_end <= offset || image->first >= end) continue;
        const auto& embeddings = EncodedImage(*image, value.auxiliary_progress());
        const auto cols = static_cast<std::size_t>(image->grid.token_cols);
        const std::size_t row_width = cols + 1;
        const std::size_t lo = std::max(offset, image->first);
        const std::size_t hi = std::min(end, image_end);
        for (std::size_t position = lo; position < hi; ++position) {
          const std::size_t local = position - image->first;
          const std::size_t col = local % row_width;
          if (col >= cols) continue;
          if (static_cast<std::uint32_t>(prompt[position]) !=
              VisionSpec::kImageToken)
            throw std::logic_error(
                "image embedding span does not contain image tokens");
          const std::size_t row = local / row_width;
          const std::size_t embedding_row = row * cols + col;
          ForwardEmbeddingOverride item;
          item.position = position;
          item.values =
              std::span<const float>(embeddings.data() + embedding_row * dim,
                                     dim);
          overrides.push_back(item);
        }
      }
    }
    const bool want = end == prompt.size() || end == max_context_;
    ForwardSession::PrefillProgress progress;
    if (value.auxiliary_progress())
      progress = [&](std::size_t done) {
        value.auxiliary_progress()({}, done, consumed);
      };
    auto logits = overrides.empty()
                      ? value.session().Prefill(ids, want, progress)
                      : value.session().PrefillWithEmbeddings(ids, want,
                                                              overrides, progress);
    if (want)
      value.SetLogits(std::move(logits));
    else
      value.ClearLogits();
    return {.consumed_tokens = consumed,
            .decode_ready = end == prompt.size() || end == max_context_};
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state,
      gufo::sampling::SamplerState& sampler) const override {
    auto& value = RequireState(state);
    if (!value.has_logits())
      throw std::runtime_error("nemochonk token selection has no logits");
    const auto& logits = value.logits();
    if (logits.empty() || logits.size() != 262144)
      throw std::runtime_error("nemochonk invalid logits");
    const auto token = static_cast<TextRunnerToken>(sampler.Sample(logits));
    const bool stop = tokenizer_->IsStop(token);
    return {
        .stop = stop,
        .token = token,
        .piece = stop ? std::string{} : tokenizer_->Decode({token}),
        .logprobs = gufo::sampling::CollectRequestedLogprobs(
            logits, token, sampler.config())};
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& value = RequireState(state);
    if (token >= 262144) throw std::invalid_argument("invalid token id");
    auto logits = value.session().Advance(token, true);
    value.SetLogits(std::move(logits));
  }

  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      gufo::sampling::SamplerState& sampler) const override {
    auto& value = RequireState(state);
    if (max_tokens == 0) return {};
    const bool greedy = sampler.config().can_use_unmodified_argmax() &&
                        !sampler.SaveDrawState().pending.has_value() &&
                        !sampler.ForcedToken().has_value();
    if (draft_depth_ == 0 || !model_->MtpEnabled() || max_tokens == 1 ||
        !greedy || !value.has_logits() || !value.session().MtpReady()) {
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
    }
    const auto& first_logits = value.logits();
    if (first_logits.empty() || first_logits.size() != kVocab)
      throw std::runtime_error("nemochonk invalid logits");
    const auto first =
        static_cast<TextRunnerToken>(sampler.Sample(first_logits));
    const bool first_stop = tokenizer_->IsStop(first);
    if (first_stop) {
      TextDecodeStep stopped;
      stopped.stop = true;
      stopped.terminal_logprobs = gufo::sampling::CollectRequestedLogprobs(
          first_logits, first, sampler.config());
      return stopped;
    }
    TextDecodeSelection first_selection{
        .stop = false,
        .token = first,
        .piece = tokenizer_->Decode({first}),
        .logprobs = gufo::sampling::CollectRequestedLogprobs(
            first_logits, first, sampler.config())};
    const std::size_t wanted =
        std::min<std::size_t>(draft_depth_, max_tokens - 1);
    const bool profile = std::getenv("NEMOCHONK_PROFILE") != nullptr;
    using ProfileClock = std::chrono::steady_clock;
    const auto profile_start = ProfileClock::now();
    const auto ms_since = [](ProfileClock::time_point start) {
      return std::chrono::duration<double, std::milli>(
          ProfileClock::now() - start).count();
    };
    std::vector<std::uint32_t> drafts;
    if (wanted > 0)
      drafts = value.session().Draft(static_cast<std::uint32_t>(first), wanted);
    const auto after_draft = ProfileClock::now();
    std::vector<std::uint32_t> candidates;
    candidates.reserve(1 + drafts.size());
    candidates.push_back(static_cast<std::uint32_t>(first));
    for (const auto draft : drafts) {
      if (draft >= kVocab) break;
      candidates.push_back(draft);
    }
    const auto batch = value.session().ForwardBatchAllLogits(candidates, true);
    const auto after_verify = ProfileClock::now();
    const auto expected_logits = candidates.size() * kVocab;
    if (batch.logits.size() != expected_logits)
      throw std::runtime_error("nemochonk invalid draft logits");
    const auto plan = PlanForwardVerify(
        std::span<const std::uint32_t>(candidates), max_tokens,
        [&](std::size_t row) -> std::uint32_t {
          const float* ptr = batch.logits.data() + row * kVocab;
          return static_cast<std::uint32_t>(
              sampler.Sample(std::span<const float>(ptr, kVocab)));
        },
        [&](std::uint32_t token) { return tokenizer_->IsStop(token); });
    TextDecodeStep step;
    step.selections.push_back(std::move(first_selection));
    for (std::size_t i = 0; i < plan.accepted_drafts; ++i) {
      const auto draft = candidates[i + 1];
      const float* row = batch.logits.data() + i * kVocab;
      const auto logprobs = gufo::sampling::CollectRequestedLogprobs(
          std::span<const float>(row, kVocab), draft, sampler.config());
      step.selections.push_back({
          .stop = false,
          .token = draft,
          .piece = tokenizer_->Decode({draft}),
          .logprobs = logprobs});
    }
    if (plan.stopped) {
      const auto draft = candidates[plan.stop_index];
      const float* row = batch.logits.data() + (plan.stop_index - 1) * kVocab;
      step.stop = true;
      step.terminal_logprobs = gufo::sampling::CollectRequestedLogprobs(
          std::span<const float>(row, kVocab), draft, sampler.config());
    }
    const auto after_select = ProfileClock::now();
    const auto keep = plan.keep;
    std::vector<float> final_logits(
        batch.logits.begin() + (keep - 1) * kVocab,
        batch.logits.begin() + keep * kVocab);
    value.session().CommitPrefix(keep);
    value.SetLogits(std::move(final_logits));
    step.draft_rounds = drafts.empty() ? 0 : 1;
    step.draft_tokens = drafts.size();
    step.draft_accepted_tokens = plan.accepted_drafts;
    if (profile) {
      std::fprintf(stderr,
                   "NemoChonk decode profile mtp_round drafts=%zu candidates=%zu "
                   "accepted=%zu keep=%zu draft_ms=%.3f verify_ms=%.3f "
                   "select_ms=%.3f commit_ms=%.3f total_ms=%.3f\n",
                   drafts.size(), candidates.size(), plan.accepted_drafts, keep,
                   ms_since(profile_start),
                   std::chrono::duration<double, std::milli>(after_verify - after_draft).count(),
                   std::chrono::duration<double, std::milli>(after_select - after_verify).count(),
                   ms_since(after_select), ms_since(profile_start));
      std::fflush(stderr);
    }
    return step;
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return dynamic_cast<const NemoState&>(state).position();
  }

 private:
  VisionResult EncodeVision(const PreparedImage& image, const VisionProgress& progress) const {
    // Hold the lock through the entire encode and optional unload: multiple
    // sessions may share the tower. Image embeddings live independently.
    std::lock_guard lock(vision_mutex_);
    if (!vision_) {
      VisionOptions options;
      options.checkpoint = checkpoint_;
      options.kernel_directory = kernel_directory_;
      options.device = Device::kRocm;
      options.ordinal = 0;
      options.rocm_placement = RocmPlacement::kPinnedUma;
      // Lazy vision uses a bounded, double-buffered arena on either backend.
      options.stream_weights = true;
      gufo::server::Logger::Info("vision", "event=weight_policy mode=layer_streamed slots=2");
      vision_ = std::make_unique<VisionTower>(std::move(options));
      gufo::server::Logger::Info(
          "vision", "event=lazy_create checkpoint=" + checkpoint_.string() +
                        " kernel_directory=" + kernel_directory_.string());
    }
    auto result = vision_->Encode(image, progress);
    // The scheduler's cache/session admission needs room for the next request.
    // Even the bounded two-layer arena and max-image workspace can leave
    // UMA below the host reserve after encoding.
    constexpr auto kVisionRetainHeadroom =
        gufo::ext::kHostSnapshotHeadroomBytes + (std::uint64_t{1} << 30);
    const auto before = gufo::ext::HostAvailableBytes();
    if (before < kVisionRetainHeadroom) {
      if (progress) progress("vision_unload", 0, 1);
      vision_->Unload();
      if (progress) progress("vision_unload", 1, 1);
      gufo::server::Logger::Info(
          "vision", "event=release_under_pressure host_available_before=" +
                        std::to_string(before) + " host_available_after=" +
                        std::to_string(gufo::ext::HostAvailableBytes()));
    }
    return result;
  }
  const std::vector<float>& EncodedImage(const NemoPromptImage& image, const VisionProgress& progress) const {
    std::lock_guard lock(image.mutex);
    if (!image.encoded) {
      auto result = EncodeVision(image.prepared, progress);
      const auto expected = image.image_tokens * model_->config().dim;
      if (result.embeddings.size() != expected ||
          result.grid.token_rows != image.grid.token_rows ||
          result.grid.token_cols != image.grid.token_cols)
        throw std::logic_error("vision embedding size or grid mismatch");
      image.embeddings = std::move(result.embeddings);
      image.encoded = true;
      gufo::server::Logger::Info(
          "vision", "event=lazy_encode grid=" +
                        std::to_string(image.grid.token_rows) + "x" +
                        std::to_string(image.grid.token_cols) +
                        " image_tokens=" + std::to_string(image.image_tokens) +
                        " embedding_values=" +
                        std::to_string(image.embeddings.size()));
    }
    return image.embeddings;
  }

  std::shared_ptr<ForwardModel> model_;
  std::unique_ptr<TekkenTokenizer> tokenizer_;
  std::uint32_t max_context_;
  std::size_t snapshot_bytes_;
  std::filesystem::path checkpoint_;
  std::filesystem::path kernel_directory_;
  std::size_t draft_depth_{0};
  mutable std::mutex vision_mutex_;
  mutable std::unique_ptr<VisionTower> vision_;
};
}  // namespace

std::shared_ptr<gufo::ext::TextModelRunner> CreateRunner(
    const gufo::ext::TextRunnerOptions& options, std::string* error) {
  try {
    if (error != nullptr) error->clear();
    const std::filesystem::path root(options.model_path);
    std::string tokenizer_error;
    auto tokenizer = TekkenTokenizer::Load(root / "tekken.json", &tokenizer_error);
    if (!tokenizer) {
      if (error != nullptr) *error = tokenizer_error;
      ReportLoadFailure(tokenizer_error);
      return nullptr;
    }
    ForwardOptions model_options;
    model_options.checkpoint = root;
    const char* kernel_env = std::getenv("NEMOCHONK_KERNEL_DIR");
    model_options.kernel_directory =
        kernel_env != nullptr && *kernel_env != '\0'
            ? std::filesystem::path(kernel_env)
            : std::filesystem::path(__FILE__).parent_path().parent_path() / "build";
    const auto speculative = options.speculative.backend;
    model_options.weights.rocm_bytes =
        (speculative == gufo::ext::TextSpeculativeBackend::kMtp
             ? std::uint64_t{45000}
             : std::uint64_t{43000}) << 20;
    model_options.weights.cuda_bytes = std::uint64_t{14848} << 20;
    model_options.weights.vision = false;
    if (speculative != gufo::ext::TextSpeculativeBackend::kDisabled &&
        speculative != gufo::ext::TextSpeculativeBackend::kMtp) {
      if (error != nullptr)
        *error = "nemochonk supports only MTP speculative decoding";
      ReportLoadFailure("nemochonk supports only MTP speculative decoding");
      return nullptr;
    }
    model_options.weights.mtp =
        speculative == gufo::ext::TextSpeculativeBackend::kMtp;
    const std::uint32_t requested =
        options.max_context != 0 ? options.max_context : 65536;
    model_options.context = requested;
    if (const char* batch=std::getenv("NEMOCHONK_PREFILL_BATCH"); batch&&*batch) {
      const char* end=batch+std::strlen(batch);
      std::size_t value=0;
      const auto parsed=std::from_chars(batch,end,value);
      if(parsed.ec!=std::errc{}||parsed.ptr!=end||value==0||value>kMaxPrefillChunkTokens)
        throw std::invalid_argument("NEMOCHONK_PREFILL_BATCH must be an integer in 1..1024");
      model_options.prefill_chunk_tokens=value;
    }
    if (model_options.weights.mtp &&
        options.speculative.max_draft_tokens == 0) {
      if (error != nullptr)
        *error = "nemochonk MTP draft token limit must be positive";
      ReportLoadFailure("nemochonk MTP draft token limit must be positive");
      return nullptr;
    }
    auto model = ForwardModel::Open(model_options);
    const std::size_t draft_depth =
        model_options.weights.mtp
            ? std::min<std::size_t>(model->MtpDepth(),
                                    options.speculative.max_draft_tokens)
            : 0;
    if (model_options.weights.mtp && draft_depth == 0) {
      if (error != nullptr)
        *error = "nemochonk checkpoint has no MTP draft depth";
      ReportLoadFailure("nemochonk checkpoint has no MTP draft depth");
      return nullptr;
    }
    return std::make_shared<NemoRunner>(
        std::move(model), std::move(tokenizer), requested, root,
        model_options.kernel_directory, draft_depth);
  } catch (const std::exception& e) {
    if (error != nullptr) *error = e.what();
    const std::string message = e.what();
    if (message.rfind("NemoChonk residency", 0) != 0) ReportLoadFailure(message);
    return nullptr;
  }
}
}  // namespace nemochonk
