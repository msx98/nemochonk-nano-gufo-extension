#include "../src/checkpoint.hpp"
#include "../src/residency.hpp"
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <map>

int main(int argc, char** argv) {
  if (argc != 2 && argc != 4) {
    std::cerr << "usage: nemochonk-inspect CHECKPOINT_DIRECTORY [ROCM_WEIGHT_MIB CUDA_WEIGHT_MIB]\n";
    return 2;
  }
  try {
    nemochonk::Checkpoint checkpoint(argv[1]);
    const auto& c = checkpoint.config();
    std::map<std::string, std::uint64_t> bytes;
    for (const auto& [name, t] : checkpoint.tensors()) {
      const std::string kind = name.starts_with("mtp_") ? "mtp"
          : name.starts_with("layers.") ? (name.find(".experts.") != std::string::npos ? "text routed experts" : "text trunk")
          : (name.starts_with("vision_") || name.starts_with("patch_merger.") || name.starts_with("pre_mm_")) ? "vision" : "embedding/output";
      bytes[kind] += t.size_bytes;
    }
    std::cout << checkpoint.shard_paths().size() << " indexed shards, " << checkpoint.tensors().size()
              << " tensors, " << c.blocks.size() << " blocks, " << c.sublayers << " sublayer positions\n";
    std::cout << "GDP=" << std::ranges::count(c.blocks, nemochonk::Mixer::kGdp, &nemochonk::Block::mixer)
              << " sparse MQA=" << std::ranges::count(c.blocks, nemochonk::Mixer::kSparseMqa, &nemochonk::Block::mixer)
              << " MoE=" << std::ranges::count(c.blocks, nemochonk::Ffn::kMoe, &nemochonk::Block::ffn)
              << " dense=" << std::ranges::count(c.blocks, nemochonk::Ffn::kDense, &nemochonk::Block::ffn) << '\n';
    for (const auto& [kind, n] : bytes) std::cout << kind << ": " << std::fixed << std::setprecision(3) << n / 1073741824.0 << " GiB\n";
    std::cout << "Total: " << checkpoint.payload_bytes() / 1073741824.0 << " GiB\n";
    if (argc == 4) {
      const auto plan = nemochonk::PlanResident(checkpoint, {
        std::stoull(argv[2]) << 20, std::stoull(argv[3]) << 20});
      std::cout << "Resident plan: ROCm " << plan.rocm_bytes / 1048576.0
                << " MiB; CUDA " << plan.cuda_bytes / 1048576.0
                << " MiB; " << plan.cuda_suffix_blocks << " contiguous CUDA suffix blocks; "
                << plan.tensor_count << " tensors; no streaming\n";
    }
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
