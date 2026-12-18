#include "../../src/checkpoint.hpp"
#include "../../src/residency.hpp"

#include <iostream>
#include <utility>
#include <vector>

int main() {
  const nemochonk::Checkpoint checkpoint("/home/slow/files/NemoChonk");
  const std::vector<std::pair<std::uint64_t, std::uint64_t>> budgets{
      {43000, 14848}, {45000, 14848}, {46000, 14848},
      {43000, 15000}, {43000, 15360}, {44000, 14848}};
  for (const auto& [rocm, cuda] : budgets) {
    nemochonk::PlacementOptions options;
    options.rocm_bytes = rocm << 20;
    options.cuda_bytes = cuda << 20;
    options.vision = false;
    options.mtp = true;
    try {
      const auto plan = nemochonk::PlanResident(checkpoint, options);
      std::cout << "rocm_budget=" << rocm << " cuda_budget=" << cuda
                << " -> rocm=" << plan.rocm_bytes / 1048576.0
                << " cuda=" << plan.cuda_bytes / 1048576.0
                << " suffix=" << plan.cuda_suffix_blocks << "\n";
    } catch (const std::exception& error) {
      std::cout << "rocm_budget=" << rocm << " cuda_budget=" << cuda
                << " -> ERROR: " << error.what() << "\n";
    }
  }
  return 0;
}
