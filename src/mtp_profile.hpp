#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>

namespace nemochonk::mtp_profile {
enum class Phase {
  kRound, kDraft, kDraftSelection, kVerify, kVerifySelection, kCapture,
  kRestore, kReplay, kMtpCommit, kTransfer, kSync, kUpload, kDownload,
  kDeviceCopy, kVerifyLogits, kDraftLogits, kCount
};

inline constexpr std::array<const char*, static_cast<std::size_t>(Phase::kCount)> kLabels{
    "round", "draft", "draft_selection", "verify", "verify_selection", "capture",
    "restore", "replay", "mtp_commit", "transfer", "sync", "upload", "download",
    "device_copy", "verify_logits", "draft_logits"};

using Clock = std::chrono::steady_clock;

struct Measurement {
  Clock::duration elapsed{};
  std::size_t calls{};
  std::size_t bytes{};
};

struct Round;
inline thread_local Round* active_round = nullptr;

struct Round {
  const void* session;
  std::size_t position;
  Round* previous = active_round;
  const bool enabled = std::getenv("NEMOCHONK_MTP_PROFILE") != nullptr;
  const int exceptions = std::uncaught_exceptions();
  std::size_t candidates{};
  std::size_t accepted{};
  std::size_t kept{};
  std::array<Measurement, kLabels.size()> phases{};

  Round(const void* session_ptr, std::size_t start) : session(session_ptr), position(start) {
    if (!enabled) return;
    std::fprintf(stderr, "nc_mtp_profile event=round_begin session=%p position=%zu\n", session, position);
    active_round = this;
  }
  ~Round() {
    if (!enabled) return;
    active_round = previous;
    std::fprintf(stderr, "nc_mtp_profile event=round_end session=%p position=%zu status=%s candidates=%zu accepted=%zu kept=%zu\n",
                 session, position, std::uncaught_exceptions() > exceptions ? "error" : "ok",
                 candidates, accepted, kept);
    for (std::size_t i = 0; i < phases.size(); ++i) {
      const auto& m = phases[i];
      if (m.calls == 0) continue;
      const auto ms = std::chrono::duration<double, std::milli>(m.elapsed).count();
      std::fprintf(stderr, "nc_mtp_profile event=phase session=%p position=%zu phase=%s ms=%.6f calls=%zu bytes=%zu\n",
                   session, position, kLabels[i], ms, m.calls, m.bytes);
    }
  }
};

class Span {
 public:
  explicit Span(Phase phase, std::size_t bytes = 0) noexcept
      : round_(active_round), phase_(phase), bytes_(bytes),
        start_(round_ == nullptr ? Clock::time_point{} : Clock::now()) {}
  ~Span() {
    if (round_ == nullptr) return;
    auto& m = round_->phases[static_cast<std::size_t>(phase_)];
    m.elapsed += Clock::now() - start_;
    ++m.calls;
    m.bytes += bytes_;
  }
  Span(const Span&) = delete;
  Span& operator=(const Span&) = delete;

 private:
  Round* round_;
  Phase phase_;
  std::size_t bytes_;
  Clock::time_point start_;
};
}  // namespace nemochonk::mtp_profile
