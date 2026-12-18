#include "runner.hpp"
#include "forward.hpp"
#include "tokenizer.hpp"

#include <gufo/ext/cache.hpp>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/sampling.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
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
class NemoState;
class EmptySlot final : public gufo::cache::Slot {
 public:
  bool IsValid() const noexcept override { return true; }
  NemoState* state{nullptr};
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

class EmptyAdapter final : public gufo::cache::Adapter {
 public:
  EmptyAdapter(std::size_t snapshot_bytes, std::uint32_t max_context)
      : snapshot_bytes_(snapshot_bytes), max_context_(max_context) {
    descriptor_.id = {1};
    descriptor_.layout_version = 1;
    descriptor_.kind = gufo::cache::ComponentKind::kPrivateState;
    descriptor_.state_bytes = snapshot_bytes;
  }
  gufo::cache::Capabilities GetCapabilities() const override {
    return {.continuation = true, .persistent_encoding = true};
  }
  std::vector<gufo::cache::BackingClass> BackingPlan(
      std::size_t ram) const override {
    constexpr std::size_t kAlignment = 65536;
    const auto block = (snapshot_bytes_ + kAlignment - 1) / kAlignment * kAlignment;
    const auto overhead = std::size_t{8} << 20;
    if (ram <= overhead + block) return {};
    const auto blocks = (ram - overhead) / (block + 4096);
    if (blocks == 0) return {};
    return {{block, blocks, 4096 + blocks * 4096}};
  }
  std::span<const gufo::cache::ComponentDescriptor> Components() const override {
    return std::span<const gufo::cache::ComponentDescriptor>(&descriptor_, 1);
  }
  gufo::cache::Identity CompatibilityIdentity() const override {
    gufo::cache::Identity identity{'n', 'e', 'm', 'o', 'c', 'h', 'o', 'n',
                                   'k', 'v', '3'};
    for (unsigned i = 0; i < 8; ++i)
      identity.push_back(static_cast<std::uint8_t>(snapshot_bytes_ >> (8 * i)));
    for (unsigned i = 0; i < 4; ++i)
      identity.push_back(static_cast<std::uint8_t>(max_context_ >> (8 * i)));
    return identity;
  }
  std::unique_ptr<gufo::cache::Slot> CreateSlot(
      gufo::cache::MutationGuard&) override {
    return std::make_unique<EmptySlot>();
  }
  std::vector<gufo::cache::ComponentPosition> Positions(
      const gufo::cache::Slot&) const override;
  std::vector<gufo::cache::Rows> PlanPrefill(const gufo::cache::Slot&,
                                             gufo::cache::Rows first,
                                             gufo::cache::Rows end) const override {
    return end >= first ? std::vector<gufo::cache::Rows>{end}
                        : std::vector<gufo::cache::Rows>{};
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
                                      gufo::cache::Stream&) override {
    throw std::logic_error("nemochonk has no row cache");
  }
  gufo::cache::Completion CopyRowsIn(gufo::cache::Slot&,
                                     gufo::cache::ComponentId,
                                     gufo::cache::Rows, gufo::cache::Rows,
                                     std::span<const std::byte>,
                                     gufo::cache::Stream&) override {
    throw std::logic_error("nemochonk has no row cache");
  }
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
  std::size_t snapshot_bytes_;
  std::uint32_t max_context_;
  gufo::cache::ComponentDescriptor descriptor_;
};

class NemoState final : public TextRunnerState {
 public:
  explicit NemoState(std::shared_ptr<ForwardModel> model)
      : parent_(std::move(model)), session_(parent_->NewSession()) {}
  ~NemoState() override {
    if (slot_ != nullptr && slot_->state == this) slot_->state = nullptr;
  }
  void Bind(EmptySlot* slot) {
    slot_ = slot;
    if (slot_ != nullptr) slot_->state = this;
  }
  void Invalidate() noexcept override {
    try {
      session_->Reset();
    } catch (...) {
    }
    logits_.clear();
    has_logits_ = false;
    capture_cache_.clear();
    capture_cache_valid_ = false;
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
  std::vector<float>& logits() { return logits_; }
  [[nodiscard]] const std::vector<float>& logits() const { return logits_; }
  void SetLogits(std::vector<float> values) {
    logits_ = std::move(values);
    has_logits_ = !logits_.empty();
    InvalidateCaptureCache();
  }
  [[nodiscard]] bool has_logits() const { return has_logits_; }
  void ClearLogits() {
    logits_.clear();
    has_logits_ = false;
    InvalidateCaptureCache();
  }
  void InvalidateCaptureCache() noexcept {
    capture_cache_.clear();
    capture_cache_valid_ = false;
  }
  [[nodiscard]] bool cancelled() const {
    return cancelled_ && cancelled_();
  }
  void CaptureSnapshot(std::span<std::byte> bytes) {
    const auto session_bytes = session_->SnapshotBytes();
    const auto expected = session_bytes + 8 + kVocab * sizeof(float);
    if (bytes.size() != expected)
      throw std::logic_error("nemochonk snapshot size mismatch");
    auto raw = std::span<std::uint8_t>(
        reinterpret_cast<std::uint8_t*>(bytes.data()), bytes.size());
    session_->CaptureSnapshot(raw.first(session_bytes));
    const std::uint64_t has = has_logits_ && logits_.size() == kVocab ? 1 : 0;
    std::memcpy(raw.data() + session_bytes, &has, 8);
    auto* out = raw.data() + session_bytes + 8;
    if (has != 0)
      std::memcpy(out, logits_.data(), kVocab * sizeof(float));
    else
      std::memset(out, 0, kVocab * sizeof(float));
  }
  [[nodiscard]] std::size_t snapshot_bytes() const {
    return session_->SnapshotBytes() + 8 + kVocab * sizeof(float);
  }
  void RestoreSnapshot(std::span<const std::byte> bytes) {
    const auto session_bytes = session_->SnapshotBytes();
    const auto expected = session_bytes + 8 + kVocab * sizeof(float);
    if (bytes.size() != expected)
      throw std::logic_error("nemochonk snapshot size mismatch");
    auto raw = std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size());
    session_->RestoreSnapshot(raw.first(session_bytes));
    std::uint64_t has{};
    std::memcpy(&has, raw.data() + session_bytes, 8);
    if (has != 0) {
      logits_.resize(kVocab);
      std::memcpy(logits_.data(), raw.data() + session_bytes + 8,
                  kVocab * sizeof(float));
      has_logits_ = true;
    } else {
      logits_.clear();
      has_logits_ = false;
    }
    InvalidateCaptureCache();
  }
  void CaptureSnapshotPiece(std::size_t offset, std::span<std::byte> bytes) {
    const auto total = snapshot_bytes();
    if (offset > total || bytes.size() > total - offset)
      throw std::invalid_argument("nemochonk snapshot piece outside state");
    if (!capture_cache_valid_) {
      capture_cache_.assign(total, std::byte{});
      CaptureSnapshot(capture_cache_);
      capture_cache_valid_ = true;
    }
    if (!bytes.empty())
      std::memcpy(bytes.data(), capture_cache_.data() + offset, bytes.size());
    if (offset + bytes.size() == total) InvalidateCaptureCache();
  }
  void BeginRestore() {
    restoring_ = true;
    restore_ready_ = false;
    restore_buffer_.clear();
    restore_ranges_.clear();
    restore_received_ = 0;
    InvalidateCaptureCache();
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
  std::unique_ptr<ForwardSession> session_;
  std::vector<float> logits_;
  bool has_logits_{};
  CancellationCheck cancelled_;
  EmptySlot* slot_{nullptr};
  std::vector<std::byte> capture_cache_;
  bool capture_cache_valid_{false};
  bool restoring_{false};
  bool restore_ready_{false};
  std::vector<std::byte> restore_buffer_;
  std::vector<std::pair<std::size_t, std::size_t>> restore_ranges_;
  std::size_t restore_received_{0};
};

std::vector<gufo::cache::ComponentPosition> EmptyAdapter::Positions(
    const gufo::cache::Slot& slot) const {
  const auto* value = dynamic_cast<const EmptySlot*>(&slot);
  const auto rows = value != nullptr && value->state != nullptr
                        ? static_cast<gufo::cache::Rows>(value->state->position())
                        : 0;
  return {{.id = {1}, .valid_rows = rows}};
}

void EmptyAdapter::BeginRestore(
    gufo::cache::Slot& slot,
    std::span<const gufo::cache::ComponentPosition> positions) {
  auto* value = dynamic_cast<EmptySlot*>(&slot);
  if (value == nullptr || value->state == nullptr)
    throw std::logic_error("nemochonk slot has no bound state");
  if (positions.size() != 1 || positions[0].id.value != 1)
    throw std::invalid_argument("nemochonk restore requires one snapshot");
  value->state->BeginRestore();
}

gufo::cache::Completion EmptyAdapter::CapturePrivate(
    const gufo::cache::Slot& slot, gufo::cache::ComponentId id,
    std::span<std::byte> bytes, gufo::cache::Stream&) {
  if (id.value != 1) throw std::invalid_argument("unknown nemochonk component");
  const auto* value = dynamic_cast<const EmptySlot*>(&slot);
  if (value == nullptr || value->state == nullptr)
    throw std::logic_error("nemochonk slot has no bound state");
  value->state->CaptureSnapshot(bytes);
  return Immediate();
}

gufo::cache::Completion EmptyAdapter::CapturePrivatePiece(
    const gufo::cache::Slot& slot, gufo::cache::ComponentId id,
    std::size_t offset, std::span<std::byte> bytes, gufo::cache::Stream&) {
  if (id.value != 1) throw std::invalid_argument("unknown nemochonk component");
  const auto* value = dynamic_cast<const EmptySlot*>(&slot);
  if (value == nullptr || value->state == nullptr)
    throw std::logic_error("nemochonk slot has no bound state");
  value->state->CaptureSnapshotPiece(offset, bytes);
  return Immediate();
}

gufo::cache::Completion EmptyAdapter::LoadPrivate(
    gufo::cache::Slot& slot, gufo::cache::ComponentId id,
    std::span<const std::byte> bytes, gufo::cache::Stream&) {
  if (id.value != 1) throw std::invalid_argument("unknown nemochonk component");
  auto* value = dynamic_cast<EmptySlot*>(&slot);
  if (value == nullptr || value->state == nullptr)
    throw std::logic_error("nemochonk slot has no bound state");
  value->state->LoadSnapshotWhole(bytes);
  return Immediate();
}

gufo::cache::Completion EmptyAdapter::LoadPrivatePiece(
    gufo::cache::Slot& slot, gufo::cache::ComponentId id, std::size_t offset,
    std::span<const std::byte> bytes, gufo::cache::Stream&) {
  if (id.value != 1) throw std::invalid_argument("unknown nemochonk component");
  auto* value = dynamic_cast<EmptySlot*>(&slot);
  if (value == nullptr || value->state == nullptr)
    throw std::logic_error("nemochonk slot has no bound state");
  value->state->LoadSnapshotPiece(offset, bytes);
  return Immediate();
}

bool EmptyAdapter::Validate(
    gufo::cache::Slot& slot,
    std::span<const gufo::cache::ComponentPosition> positions) {
  auto* value = dynamic_cast<EmptySlot*>(&slot);
  if (value == nullptr || value->state == nullptr || positions.size() != 1 ||
      positions[0].id.value != 1 ||
      positions[0].valid_rows != value->state->position() ||
      !value->state->ValidateRestore())
    return false;
  return true;
}

bool EmptyAdapter::Invalidate(gufo::cache::Slot& slot) noexcept {
  auto* value = dynamic_cast<EmptySlot*>(&slot);
  if (value != nullptr && value->state != nullptr) value->state->Invalidate();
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
             std::uint32_t max_context)
      : model_(std::move(model)),
        tokenizer_(std::move(tokenizer)),
        max_context_(std::max<std::uint32_t>(
            1, std::min<std::uint32_t>(max_context, model_->context()))),
        snapshot_bytes_(model_->SnapshotBytes() + 8 + kVocab * sizeof(float)) {}

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = "nemochonk-nano",
        .state_abi = "nemochonk-nano-v1",
        .max_context = max_context_,
        .capabilities =
            {
                .supports_vision = false,
                .incremental_prefill = true,
                .final_token_advance_required = true,
                .incremental_text_is_exact = false,
                .multi_token_decode = false,
                .batched_multi_token_decode = false,
                .prefix_reuse = true,
            },
        .scheduling =
            {
                .pass_tokens = 64,
                .max_layer_groups = 1,
                .max_yield_decode_width = 1,
            },
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    const auto state = model_->StateBytes();
    return {
        .resident_weights_bytes =
            model_->placement().rocm_bytes + model_->placement().cuda_bytes,
        .per_request_state_bytes =
            state.rocm + state.cuda + (std::size_t{64} << 20),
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

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const gufo::ext::ChatRequest& request) const override {
    if (request.messages.empty()) return std::nullopt;
    if (request.messages.size() == 1 &&
        request.messages.front().role == gufo::ext::ChatRole::kUser) {
      std::vector<TextRunnerToken> tokens;
      tokens.push_back(1);
      tokens.push_back(3);
      const auto body =
          tokenizer_->Encode(request.messages.front().content, false);
      tokens.insert(tokens.end(), body.begin(), body.end());
      tokens.push_back(4);
      return tokens;
    }
    std::string prompt;
    bool first = true;
    for (const auto& message : request.messages) {
      if (message.role == gufo::ext::ChatRole::kAssistant) {
        prompt += message.content;
        prompt += "</s>";
        continue;
      }
      if (message.role == gufo::ext::ChatRole::kSystem) {
        prompt += "[SYSTEM_PROMPT]";
        prompt += message.content;
        prompt += "[/SYSTEM_PROMPT]";
        continue;
      }
      prompt += "[INST]";
      prompt += message.content;
      prompt += "[/INST]";
      first = false;
    }
    std::vector<TextRunnerToken> tokens;
    tokens.push_back(1);
    const auto body = tokenizer_->Encode(prompt, true);
    tokens.insert(tokens.end(), body.begin(), body.end());
    (void)first;
    return tokens;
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
        std::make_unique<EmptyAdapter>(snapshot_bytes_, max_context_), ledger,
        std::move(hooks));
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      gufo::cache::Adapter& adapter, gufo::cache::Slot& slot) const override {
    auto* empty_adapter = dynamic_cast<EmptyAdapter*>(&adapter);
    auto* empty_slot = dynamic_cast<EmptySlot*>(&slot);
    if (empty_adapter == nullptr || empty_slot == nullptr)
      throw std::logic_error("nemochonk adapter slot mismatch");
    auto state = std::make_unique<NemoState>(model_);
    state->Bind(empty_slot);
    return state;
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
    const bool want = end == prompt.size() || end == max_context_;
    auto logits = value.session().Prefill(ids, want);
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

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return dynamic_cast<const NemoState&>(state).position();
  }

 private:
  std::shared_ptr<ForwardModel> model_;
  std::unique_ptr<TekkenTokenizer> tokenizer_;
  std::uint32_t max_context_;
  std::size_t snapshot_bytes_;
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
      return nullptr;
    }
    ForwardOptions model_options;
    model_options.checkpoint = root;
    const char* kernel_env = std::getenv("NEMOCHONK_KERNEL_DIR");
    model_options.kernel_directory =
        kernel_env != nullptr && *kernel_env != '\0'
            ? std::filesystem::path(kernel_env)
            : std::filesystem::path(__FILE__).parent_path().parent_path() / "build";
    model_options.weights.rocm_bytes = std::uint64_t{43000} << 20;
    model_options.weights.cuda_bytes = std::uint64_t{14848} << 20;
    model_options.weights.vision = false;
    model_options.weights.mtp = false;
    const std::uint32_t requested =
        options.max_context != 0 ? options.max_context : 65536;
    model_options.context = requested;
    auto model = ForwardModel::Open(model_options);
    return std::make_shared<NemoRunner>(std::move(model), std::move(tokenizer),
                                        requested);
  } catch (const std::exception& e) {
    if (error != nullptr) *error = e.what();
    return nullptr;
  }
}
}  // namespace nemochonk
