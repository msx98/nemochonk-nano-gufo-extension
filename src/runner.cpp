#include "runner.hpp"
#include "forward.hpp"
#include "tokenizer.hpp"

#include <gufo/ext/cache.hpp>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/sampling.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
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

class EmptySlot final : public gufo::cache::Slot {
 public:
  bool IsValid() const noexcept override { return true; }
};

class EmptyAdapter final : public gufo::cache::Adapter {
 public:
  gufo::cache::Capabilities GetCapabilities() const override { return {}; }
  std::span<const gufo::cache::ComponentDescriptor> Components() const override {
    return {};
  }
  gufo::cache::Identity CompatibilityIdentity() const override {
    return {'n', 'e', 'm', 'o', 'c', 'h', 'o', 'n', 'k'};
  }
  std::unique_ptr<gufo::cache::Slot> CreateSlot(
      gufo::cache::MutationGuard&) override {
    return std::make_unique<EmptySlot>();
  }
  std::vector<gufo::cache::ComponentPosition> Positions(
      const gufo::cache::Slot&) const override {
    return {};
  }
  std::vector<gufo::cache::Rows> PlanPrefill(const gufo::cache::Slot&,
                                             gufo::cache::Rows,
                                             gufo::cache::Rows) const override {
    return {};
  }
  void BeginRestore(gufo::cache::Slot&,
                    std::span<const gufo::cache::ComponentPosition>) override {}
  gufo::cache::Completion CapturePrivate(const gufo::cache::Slot&,
                                         gufo::cache::ComponentId,
                                         std::span<std::byte>,
                                         gufo::cache::Stream&) override {
    throw std::logic_error("nemochonk has no private cache state");
  }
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
  gufo::cache::Completion LoadPrivate(gufo::cache::Slot&,
                                      gufo::cache::ComponentId,
                                      std::span<const std::byte>,
                                      gufo::cache::Stream&) override {
    throw std::logic_error("nemochonk has no private cache state");
  }
  bool Validate(gufo::cache::Slot&,
                std::span<const gufo::cache::ComponentPosition>) override {
    return true;
  }
  bool Invalidate(gufo::cache::Slot&) noexcept override { return true; }
};

class NemoState final : public TextRunnerState {
 public:
  explicit NemoState(std::shared_ptr<ForwardModel> model)
      : parent_(std::move(model)), session_(parent_->NewSession()) {}
  void Invalidate() noexcept override {
    try {
      session_->Reset();
      logits_.clear();
      has_logits_ = false;
    } catch (...) {
    }
  }
  void SetCancellationCheck(const CancellationCheck& check) override {
    cancelled_ = check;
  }
  [[nodiscard]] std::size_t position() const { return session_->position(); }
  [[nodiscard]] std::shared_ptr<ForwardModel> parent() const { return parent_; }
  [[nodiscard]] ForwardSession& session() { return *session_; }
  std::vector<float>& logits() { return logits_; }
  [[nodiscard]] const std::vector<float>& logits() const { return logits_; }
  void SetLogits(std::vector<float> values) {
    logits_ = std::move(values);
    has_logits_ = !logits_.empty();
  }
  [[nodiscard]] bool has_logits() const { return has_logits_; }
  void ClearLogits() {
    logits_.clear();
    has_logits_ = false;
  }
  [[nodiscard]] bool cancelled() const {
    return cancelled_ && cancelled_();
  }
 private:
  std::shared_ptr<ForwardModel> parent_;
  std::unique_ptr<ForwardSession> session_;
  std::vector<float> logits_;
  bool has_logits_{};
  CancellationCheck cancelled_;
};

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
            1, std::min<std::uint32_t>(max_context, model_->context()))) {}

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
                .prefix_reuse = false,
            },
        .scheduling =
            {
                .pass_tokens = 16,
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
    return gufo::hip::CreateHipComponentCacheResources(
        std::make_unique<EmptyAdapter>(), ledger, {});
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      gufo::cache::Adapter&, gufo::cache::Slot&) const override {
    return std::make_unique<NemoState>(model_);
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
    std::vector<float> logits;
    for (std::size_t i = offset; i < end; ++i) {
      if (value.cancelled()) value.Invalidate();
      const bool want = i + 1 == prompt.size() || i + 1 == max_context_;
      logits = value.session().Advance(prompt[i], want);
    }
    if (end == prompt.size() || end == max_context_)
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
