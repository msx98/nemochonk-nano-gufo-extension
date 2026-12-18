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
  float best = 0.f;
  std::size_t bad = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (a[i] != b[i]) ++bad;
    best = std::max(best, std::fabs(a[i] - b[i]));
  }
  std::cout << "exact_equal=" << (bad == 0) << " differing=" << bad
            << " max_abs_diff=" << best << "\n";
  return best;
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
    std::vector<std::uint32_t> tokens(64);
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
    token_session->Reset();
    chunk_session->Reset();
    split_session->Reset();
    std::cout << "reset_positions=" << token_session->position() << ","
              << chunk_session->position() << "," << split_session->position()
              << "\n";
    if (MaxDiff(token_logits, chunk_logits) != 0.f ||
        MaxDiff(token_logits, split_logits) != 0.f) {
      std::cerr << "NONZERO LOGIT DIFFERENCE\n";
      return 1;
    }
    std::cout << "PREFILL FORWARD CHECK PASS\n";
  } catch (const std::exception& error) {
    std::cerr << "ERROR: " << error.what() << "\n";
    return 1;
  }
  return 0;
}
