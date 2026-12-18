#include "../src/forward.hpp"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "usage: forward-probe CHECKPOINT KERNEL_DIR ROCM_MIB CUDA_MIB [--vision] [--mtp] TOKEN...\n";
    return 2;
  }
  try {
    nemochonk::ForwardOptions options;
    options.checkpoint = argv[1];
    options.kernel_directory = argv[2];
    options.weights.rocm_bytes = std::stoull(argv[3]) << 20;
    options.weights.cuda_bytes = std::stoull(argv[4]) << 20;
    options.weights.vision = false;
    options.weights.mtp = false;
    std::size_t generate = 0;
    int index = 5;
    while (index < argc && std::string(argv[index]).starts_with("--")) {
      const std::string flag = argv[index++];
      if (flag == "--vision") options.weights.vision = true;
      else if (flag == "--mtp") options.weights.mtp = true;
      else if (flag == "--generate" && index < argc) generate = std::stoull(argv[index++]);
      else if (flag == "--context" && index < argc) options.context = std::stoull(argv[index++]);
      else throw std::runtime_error("unknown flag " + flag);
    }
    std::vector<std::uint32_t> tokens;
    for (; index < argc; ++index) tokens.push_back(static_cast<std::uint32_t>(std::stoul(argv[index])));
    if (tokens.empty()) tokens.push_back(1);
    const auto open_start = std::chrono::steady_clock::now();
    auto model = nemochonk::ForwardModel::Open(options);
    const auto open_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - open_start).count();
    const auto& plan = model->placement();
    const auto state = model->StateBytes();
    std::cout << "opened in " << open_ms << " ms; blocks=" << model->config().blocks.size()
              << " rocm_weight_mib=" << plan.rocm_bytes / 1048576.0
              << " cuda_weight_mib=" << plan.cuda_bytes / 1048576.0
              << " cuda_suffix_blocks=" << plan.cuda_suffix_blocks
              << " rocm_state_mib=" << state.rocm / 1048576.0
              << " cuda_state_mib=" << state.cuda / 1048576.0 << std::endl;
    auto session = model->NewSession();
    auto best_logit = [](const std::vector<float>& logits, float* max_out, std::size_t* finite_out) {
      float best = -1e30f;
      std::size_t best_id = 0;
      std::size_t finite = 0;
      for (std::size_t j = 0; j < logits.size(); ++j) {
        const float v = logits[j];
        if (!std::isfinite(v)) continue;
        ++finite;
        if (v > best) { best = v; best_id = j; }
      }
      *max_out = best;
      *finite_out = finite;
      return best_id;
    };
    std::vector<float> logits;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      const bool want = i + 1 == tokens.size();
      const auto start = std::chrono::steady_clock::now();
      logits = session->Advance(tokens[i], want);
      const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
      std::cout << "token " << i << " id=" << tokens[i] << " ms=" << ms
                << " position=" << session->position();
      if (want) {
        float best = 0;
        std::size_t finite = 0;
        const auto best_id = best_logit(logits, &best, &finite);
        double sum = 0.0;
        for (float v : logits) if (std::isfinite(v)) sum += std::abs(v);
        std::cout << " logits=" << logits.size() << " finite=" << finite
                  << " argmax=" << best_id << " max=" << best << " abs_sum=" << sum;
      }
      std::cout << std::endl;
    }
    for (std::size_t i = 0; i < generate; ++i) {
      float best = 0;
      std::size_t finite = 0;
      const auto best_id = best_logit(logits, &best, &finite);
      const auto start = std::chrono::steady_clock::now();
      logits = session->Advance(static_cast<std::uint32_t>(best_id), i + 1 < generate);
      const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
      std::cout << "gen " << i << " id=" << best_id << " max=" << best << " ms=" << ms
                << " position=" << session->position() << std::endl;
    }
  } catch (const std::exception& error) {
    std::cerr << "ERROR: " << error.what() << std::endl;
    return 1;
  }
  return 0;
}
