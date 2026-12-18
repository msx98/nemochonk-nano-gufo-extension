#include "../src/forward.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
double NowMs() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
float MaxDiff(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) throw std::runtime_error("logit size mismatch");
  float best = 0.f, rel = 0.f;
  std::size_t bad = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const float d = std::fabs(a[i] - b[i]);
    const float scale = std::max({1.f, std::fabs(a[i]), std::fabs(b[i])});
    if (a[i] != b[i]) ++bad;
    best = std::max(best, d);
    rel = std::max(rel, d / scale);
  }
  std::cout << "exact_equal=" << (bad == 0) << " differing=" << bad
            << " max_abs_diff=" << best << " max_rel_diff=" << rel << "\n";
  return best;
}
std::size_t ArgMax(const std::vector<float>& values);
bool Close(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const float scale = std::max({1.f, std::fabs(a[i]), std::fabs(b[i])});
    if (std::fabs(a[i] - b[i]) > 1e-3f * scale) return false;
  }
  return ArgMax(a) == ArgMax(b);
}
std::size_t ArgMax(const std::vector<float>& values) {
  return std::size_t(std::max_element(values.begin(), values.end()) - values.begin());
}
}  // namespace

int main() {
  try {
    nemochonk::ForwardOptions options;
    options.checkpoint = "/home/slow/files/NemoChonk";
    options.kernel_directory = "/app/gufo/extensions/nemochonk/build";
    options.weights.rocm_bytes = std::uint64_t{43000} << 20;
    options.weights.cuda_bytes = std::uint64_t{14848} << 20;
    options.weights.vision = false;
    options.weights.mtp = false;
    options.context = 16384;
    const auto open_start = NowMs();
    auto model = nemochonk::ForwardModel::Open(options);
    std::cout << "opened_ms=" << NowMs() - open_start
              << " blocks=" << model->config().blocks.size() << "\n";
    std::vector<std::uint32_t> tokens(70);
    tokens[0] = 1;
    tokens[1] = 3;
    std::uint32_t state = 123456789u;
    for (std::size_t i = 2; i < tokens.size(); ++i) {
      state = state * 1664525u + 1013904223u;
      tokens[i] = state % 262144u;
    }
    auto token_session = model->NewSession();
    const auto token_start = NowMs();
    std::vector<float> token_logits;
    for (std::size_t i = 0; i < tokens.size(); ++i)
      token_logits = token_session->Advance(tokens[i], i + 1 == tokens.size());
    const auto token_ms = NowMs() - token_start;
    std::cout << "token_path_ms=" << token_ms << " tok_s="
              << (tokens.size() * 1000.0 / token_ms) << "\n";
    auto chunk_session = model->NewSession();
    const auto chunk_start = NowMs();
    auto chunk_logits = chunk_session->Prefill(tokens, true);
    const auto chunk_ms = NowMs() - chunk_start;
    std::cout << "chunk_path_ms=" << chunk_ms << " tok_s="
              << (tokens.size() * 1000.0 / chunk_ms) << " speedup="
              << (token_ms / chunk_ms) << "\n";
    std::cout << "token_vs_chunk: ";
    MaxDiff(token_logits, chunk_logits);
    std::cout << "argmax token=" << ArgMax(token_logits)
              << " chunk=" << ArgMax(chunk_logits) << "\n";
    auto split_session = model->NewSession();
    const std::span<const std::uint32_t> all(tokens);
    const auto no_logits = split_session->Prefill(all.first(32), false);
    const auto split_logits = split_session->Prefill(all.subspan(32), true);
    std::cout << "split_intermediate_logits=" << no_logits.size()
              << " position=" << split_session->position() << "\n";
    std::cout << "token_vs_split: ";
    MaxDiff(token_logits, split_logits);
    std::cout << "argmax split=" << ArgMax(split_logits) << "\n";
    auto boundary_session = model->NewSession();
    const auto boundary_no = boundary_session->Prefill(all.first(64), false);
    const auto boundary_logits = boundary_session->Prefill(all.subspan(64), true);
    std::cout << "boundary_intermediate_logits=" << boundary_no.size()
              << " position=" << boundary_session->position() << "\n";
    std::cout << "token_vs_boundary: ";
    MaxDiff(token_logits, boundary_logits);
    std::cout << "argmax boundary=" << ArgMax(boundary_logits) << "\n";
    auto single_session = model->NewSession();
    const auto single_prefix = single_session->Prefill(all.first(64), false);
    const auto single_mid = single_session->Prefill(all.subspan(64, 1), false);
    const auto single_logits = single_session->Prefill(all.subspan(65), true);
    std::cout << "single_chunk_logits=" << single_prefix.size() << ","
              << single_mid.size() << " position=" << single_session->position()
              << "\n";
    std::cout << "token_vs_single: ";
    MaxDiff(token_logits, single_logits);
    std::cout << "argmax single=" << ArgMax(single_logits) << "\n";
    token_session->Reset();
    chunk_session->Reset();
    split_session->Reset();
    boundary_session->Reset();
    single_session->Reset();
    std::cout << "reset_positions=" << token_session->position() << ","
              << chunk_session->position() << "," << split_session->position()
              << "," << boundary_session->position() << ","
              << single_session->position() << "\n";
    if (!Close(token_logits, chunk_logits) ||
        !Close(token_logits, split_logits) ||
        !Close(token_logits, boundary_logits) ||
        !Close(token_logits, single_logits)) {
      std::cerr << "LOGIT TOLERANCE OR ARGMAX MISMATCH\n";
      return 1;
    }
    std::cout << "PREFILL FORWARD CHECK PASS\n";
  } catch (const std::exception& error) {
    std::cerr << "ERROR: " << error.what() << "\n";
    return 1;
  }
  return 0;
}
