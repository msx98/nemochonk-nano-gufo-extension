#include "residency.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>
#include <string_view>
#if defined(__has_include)
#if __has_include("src/runtime/logging/model_load_progress.hpp")
#include "src/runtime/logging/model_load_progress.hpp"
#define NEMOCHONK_HAS_LOAD_PROGRESS 1
#elif __has_include("gufo/ext/internal/runtime/logging/model_load_progress.hpp")
#include "gufo/ext/internal/runtime/logging/model_load_progress.hpp"
#define NEMOCHONK_HAS_LOAD_PROGRESS 1
#endif
#endif

namespace nemochonk {
namespace {
constexpr std::uint64_t kAlignment = 256;
void Require(bool condition, std::string message) {
  if (!condition) throw std::runtime_error("NemoChonk residency: " + message);
}
std::uint64_t Align(std::uint64_t bytes) {
  Require(bytes <= std::numeric_limits<std::uint64_t>::max() - kAlignment,
          "arena size overflow");
  return (bytes + kAlignment - 1) & ~(kAlignment - 1);
}
std::string_view DeviceStage(Device device) {
  return device == Device::kRocm ? std::string_view("rocm:0") : std::string_view("cuda:0");
}
void EmitLoadProgress(std::string_view stage, std::uint64_t completed,
                      std::uint64_t total, std::size_t tensors,
                      std::size_t total_tensors, bool final) {
  double value = total == 0 ? (final ? 1.0 : 0.0)
                            : std::min(1.0, double(completed) / double(total));
  if (!final) value = std::min(value, 0.999999);
  std::fprintf(stderr,
      "load_progress stage=%.*s value=%.6f bytes=%llu total_bytes=%llu tensors=%zu total_tensors=%zu\n",
      int(stage.size()), stage.data(), value,
      static_cast<unsigned long long>(completed),
      static_cast<unsigned long long>(total), tensors, total_tensors);
  std::fflush(stderr);
#ifdef NEMOCHONK_HAS_LOAD_PROGRESS
  gufo::runtime::ReportModelLoad(stage, value);
#endif
}
bool Vision(std::string_view name) {
  return name.starts_with("vision_") || name.starts_with("patch_merger.") ||
         name.starts_with("pre_mm_") || name.starts_with("mm_embeddings.") ||
         name.starts_with("vision_language_adapter.");
}
void TransposeUpload(const Checkpoint& checkpoint, const TensorView& tensor,
                     const DeviceAllocator& allocator, void* allocation,
                     std::uint64_t base_offset, std::vector<std::uint8_t>& staging,
                     std::vector<std::uint8_t>& transposed) {
  const auto rows = std::size_t(tensor.shape[0]);
  const auto cols = std::size_t(tensor.shape[1]);
  const std::size_t elem = tensor.type == gufo::safetensors::Dtype::kF32 ? 4 : 2;
  Require(tensor.size_bytes == rows * cols * elem, "invalid transposed tensor size");
  transposed.resize(tensor.size_bytes);
  const std::size_t row_bytes = cols * elem;
  const std::size_t max_rows = staging.size() / row_bytes;
  Require(max_rows > 0, "staging buffer smaller than transposed matrix row");
  const std::size_t block_rows = std::min<std::size_t>(rows, std::min<std::size_t>(256, max_rows));
  for (std::size_t r0 = 0; r0 < rows; r0 += block_rows) {
    const std::size_t rn = std::min(block_rows, rows - r0);
    checkpoint.Read(tensor, r0 * row_bytes, std::span(staging).first(rn * row_bytes));
    if (elem == 2) {
      const auto* src = reinterpret_cast<const std::uint16_t*>(staging.data());
      auto* dst = reinterpret_cast<std::uint16_t*>(transposed.data());
      for (std::size_t c = 0; c < cols; ++c) {
        auto* drow = dst + c * rows + r0;
        for (std::size_t rr = 0; rr < rn; ++rr) drow[rr] = src[rr * cols + c];
      }
    } else {
      const auto* src = reinterpret_cast<const std::uint32_t*>(staging.data());
      auto* dst = reinterpret_cast<std::uint32_t*>(transposed.data());
      for (std::size_t c = 0; c < cols; ++c) {
        auto* drow = dst + c * rows + r0;
        for (std::size_t rr = 0; rr < rn; ++rr) drow[rr] = src[rr * cols + c];
      }
    }
  }
  for (std::uint64_t offset = 0; offset < tensor.size_bytes;) {
    const auto size = std::min<std::uint64_t>(staging.size(), tensor.size_bytes - offset);
    allocator.upload(allocation, base_offset + offset,
                     std::span(transposed).subspan(offset, size));
    offset += size;
  }
}
}  // namespace
void ReportLoadFailure(std::string_view reason) {
  std::fprintf(stderr, "NemoChonk residency failed: stage=load_failed error=%.*s\n",
               int(reason.size()), reason.data());
  std::fflush(stderr);
  EmitLoadProgress("load_failed", 0, 0, 0, 0, false);
}
bool DenseGemmWeightName(std::string_view name) {
  if (!name.ends_with(".weight") || name == "tok_embeddings.weight") return false;
  if (Vision(name) || name.find("conv1d") != std::string_view::npos) return false;
  return true;
}
PlacementPlan PlanResident(const Checkpoint& checkpoint, PlacementOptions options) {
  const auto& c = checkpoint.config();
  const auto n = c.blocks.size();
  // [0,n): decoder blocks, then input, output, vision, and MTP.
  std::vector<ArenaPlacement> group(n + 4);
  std::vector<std::size_t> block_of(c.sublayers, n);
  for (std::size_t b = 0; b < n; ++b) {
    group[b].name = "block-" + std::to_string(b);
    const auto& block = c.blocks[b];
    block_of[block.mixer_index] = b;
    if (block.ffn != Ffn::kNone) block_of[block.ffn_index] = b;
  }
  group[n].name = "input";
  group[n+1].name = "output";
  group[n+2].name = "vision";
  group[n+3].name = "mtp";
  std::vector<std::pair<std::string, const TensorView*>> ordered;
  ordered.reserve(checkpoint.tensors().size());
  for (const auto& [name, t] : checkpoint.tensors()) ordered.emplace_back(name, &t);
  // Disk-order loading keeps reads sequential within each arena.
  std::ranges::sort(ordered, [](const auto& a, const auto& b) {
    return std::pair{a.second->shard, a.second->offset} <
           std::pair{b.second->shard, b.second->offset};
  });
  if (options.mtp_only) {
    Require(options.mtp, "mtp_only requires mtp enabled");
    std::uint64_t bytes = 0;
    std::vector<TensorPlacement> tensors;
    for (const auto& [name, t] : ordered) {
      if (!name.starts_with("mtp_")) continue;
      const auto offset = Align(bytes);
      Require(t->size_bytes <= std::numeric_limits<std::uint64_t>::max() - offset,
              "arena overflow");
      tensors.push_back({name, offset});
      bytes = offset + t->size_bytes;
    }
    Require(!tensors.empty(), "no MTP tensors selected");
    bytes = Align(bytes);
    PlacementPlan result;
    const bool cuda = bytes <= options.cuda_bytes && bytes > options.rocm_bytes;
    Require(cuda || bytes <= options.rocm_bytes,
            "MTP weights do not fit either selected device budget");
    result.mtp_only = true;
    result.mtp = true;
    result.vision = false;
    result.tensor_count = tensors.size();
    result.arenas.push_back({"mtp", cuda ? Device::kCuda : Device::kRocm, bytes,
                             std::move(tensors)});
    (cuda ? result.cuda_bytes : result.rocm_bytes) = bytes;
    return result;
  }
  std::size_t count = 0;
  for (const auto& [name, t] : ordered) {
    std::size_t i;
    if (name.starts_with("layers.")) {
      const auto start = std::string_view(name).substr(7);
      const auto dot = start.find('.');
      std::size_t sublayer{};
      Require(dot != std::string_view::npos, "malformed layer tensor " + name);
      const auto [end, error] = std::from_chars(start.data(), start.data() + dot, sublayer);
      Require(error == std::errc{} && end == start.data() + dot &&
              sublayer < block_of.size() && block_of[sublayer] < n,
              "unexpected layer tensor " + name);
      i = block_of[sublayer];
    } else if (name.starts_with("mtp_")) {
      if (!options.mtp) continue;
      i = n + 3;
    } else if (Vision(name)) {
      if (!options.vision) continue;
      i = n + 2;
    } else if (name == "tok_embeddings.weight") {
      i = n;
    } else if (name == "output.weight" || name == "norm.weight" ||
               name == "wide_residual_readout.read_logit") {
      i = n + 1;
    } else {
      throw std::runtime_error("NemoChonk residency: unclassified tensor " + name);
    }
    auto& g = group[i];
    const auto offset = Align(g.bytes);
    Require(t->size_bytes <= std::numeric_limits<std::uint64_t>::max() - offset,
            "arena overflow");
    g.tensors.push_back({name, offset});
    g.bytes = offset + t->size_bytes;
    ++count;
  }
  std::uint64_t total = 0;
  for (auto& g : group) {
    g.bytes = Align(g.bytes);
    total += g.bytes;
  }
  // Prefer a contiguous suffix to avoid per-layer GPU transfers. Output
  // goes with the last decoder block. MTP follows the output when capacity
  // permits; otherwise it remains resident on ROCm. Try every boundary.
  std::size_t chosen = 0;
  bool chosen_mtp_cuda = false;
  std::uint64_t chosen_cuda = 0;
  bool found = false;
  std::uint64_t suffix = 0;
  for (std::size_t blocks = 0; blocks <= n; ++blocks) {
    if (blocks > 0) suffix += group[n - blocks].bytes;
    const auto trunk = suffix + (blocks ? group[n+1].bytes : 0);
    for (bool mtp_cuda : {false, true}) {
      if (mtp_cuda && (blocks == 0 || group[n+3].bytes == 0)) continue;
      const auto cuda = trunk + (mtp_cuda ? group[n+3].bytes : 0);
      if (cuda <= options.cuda_bytes && total - cuda <= options.rocm_bytes) {
        if (!found || blocks > chosen || (blocks == chosen && mtp_cuda)) {
          chosen = blocks;
          chosen_mtp_cuda = mtp_cuda;
          chosen_cuda = cuda;
          found = true;
        }
      }
    }
  }
  Require(found, "no complete whole-block placement fits the two weight budgets");
  PlacementPlan result;
  result.cuda_suffix_blocks = chosen;
  result.cuda_bytes = chosen_cuda;
  result.rocm_bytes = total - chosen_cuda;
  result.tensor_count = count;
  result.vision = options.vision;
  result.mtp = options.mtp;
  result.mtp_only = false;
  for (std::size_t i = 0; i < group.size(); ++i) {
    if (!group[i].bytes) continue;
    group[i].device = ((i < n && i >= n - chosen) ||
                      (i == n+1 && chosen > 0) ||
                      (i == n+3 && chosen_mtp_cuda))
        ? Device::kCuda : Device::kRocm;
    result.arenas.push_back(std::move(group[i]));
  }
  return result;
}
ResidentWeights::ResidentWeights(const Checkpoint& checkpoint, const PlacementPlan& plan,
                                 const DeviceAllocator& rocm, const DeviceAllocator& cuda,
                                 std::size_t staging_bytes, bool transpose_rocm_dense) {
  std::uint64_t planned_bytes[2] = {0, 0};
  std::uint64_t loaded_bytes[2] = {0, 0};
  std::size_t planned_tensors[2] = {0, 0};
  std::size_t loaded_tensors[2] = {0, 0};
  try {
  Require(staging_bytes > 0, "staging buffer must be nonzero");
  auto ops = [&](Device device) -> const DeviceAllocator& {
    return device == Device::kRocm ? rocm : cuda;
  };
  allocations_.reserve(plan.arenas.size());
  // Validate the manifest before allocating device memory.
  std::unordered_map<std::string, bool> seen;
  std::uint64_t rocm_total = 0, cuda_total = 0;
  for (const auto& arena : plan.arenas) {
    std::uint64_t end = 0;
    for (const auto& entry : arena.tensors) {
      const auto& tensor = checkpoint.At(entry.name);
      Require(entry.offset >= end && entry.offset % kAlignment == 0 &&
              entry.offset <= arena.bytes && tensor.size_bytes <= arena.bytes - entry.offset,
              "overlapping/out-of-range tensor " + entry.name);
      end = entry.offset + tensor.size_bytes;
      Require(seen.emplace(entry.name, true).second, "duplicate tensor " + entry.name);
    }
    (arena.device == Device::kCuda ? cuda_total : rocm_total) += arena.bytes;
  }
  Require(seen.size() == plan.tensor_count && rocm_total == plan.rocm_bytes &&
          cuda_total == plan.cuda_bytes, "invalid placement totals");
  // A malformed caller-supplied plan must never omit an enabled tensor.
  for (const auto& [name, tensor] : checkpoint.tensors()) {
    (void)tensor;
    const bool required = plan.mtp_only ? (name.starts_with("mtp_") && plan.mtp) :
                          name.starts_with("mtp_") ? plan.mtp :
                          Vision(name) ? plan.vision : true;
    Require(seen.contains(name) == required, "incorrect tensor selection: " + name);
  }
  for (const auto& arena : plan.arenas) {
    const int index = arena.device == Device::kRocm ? 0 : 1;
    for (const auto& entry : arena.tensors) {
      planned_bytes[index] += checkpoint.At(entry.name).size_bytes;
      ++planned_tensors[index];
    }
  }
  for (int index = 0; index < 2; ++index) {
    if (planned_bytes[index] == 0 && planned_tensors[index] == 0) continue;
    EmitLoadProgress(DeviceStage(index == 0 ? Device::kRocm : Device::kCuda),
                     loaded_bytes[index], planned_bytes[index], loaded_tensors[index],
                     planned_tensors[index], false);
  }
  for (const auto& arena : plan.arenas) {
    const auto& allocator = ops(arena.device);
    Require(bool(allocator.allocate) && bool(allocator.upload), "device unavailable");
    auto allocation = allocator.allocate(arena.bytes);
    Require(bool(allocation), "device allocation failed: " + arena.name);
    allocations_.push_back(std::move(allocation));
  }
  std::vector<std::uint8_t> buffer(staging_bytes);
  std::vector<std::uint8_t> transposed;
  tensors_.reserve(plan.tensor_count);
  struct LoadItem {
    const TensorView* tensor;
    std::size_t arena;
    std::uint64_t offset;
    const std::string* name;
  };
  std::vector<LoadItem> items;
  items.reserve(plan.tensor_count);
  for (std::size_t i = 0; i < plan.arenas.size(); ++i) {
    const auto& arena = plan.arenas[i];
    auto* allocation = allocations_[i].get();
    for (const auto& entry : arena.tensors) {
      const auto& tensor = checkpoint.At(entry.name);
      items.push_back({&tensor, i, entry.offset, &entry.name});
      auto* ptr = reinterpret_cast<void*>(reinterpret_cast<std::uintptr_t>(allocation) + entry.offset);
      tensors_.emplace(entry.name, DeviceTensor{arena.device, ptr, tensor.size_bytes,
                                                 tensor.type, tensor.shape});
    }
  }
  std::ranges::sort(items, [](const LoadItem& a, const LoadItem& b) {
    return std::pair{a.tensor->shard, a.tensor->offset} <
           std::pair{b.tensor->shard, b.tensor->offset};
  });
  const bool trace = std::getenv("NEMOCHONK_TRACE") != nullptr;
  const auto start = std::chrono::steady_clock::now();
  std::uint64_t loaded = 0;
  std::uint64_t next_report = 2ull << 30;
  const auto total = plan.rocm_bytes + plan.cuda_bytes;
  if (trace) {
    std::fprintf(stderr, "NemoChonk residency: allocated ROCm=%llu MiB CUDA=%llu MiB tensors=%zu\n",
                 static_cast<unsigned long long>(plan.rocm_bytes >> 20),
                 static_cast<unsigned long long>(plan.cuda_bytes >> 20), items.size());
    std::fflush(stderr);
  }
  auto should_transpose = [&](const std::string& name, const TensorView& tensor) {
    if (!transpose_rocm_dense) return false;
    if (name.ends_with(".qscale_weight")) {
      const auto base = name.substr(0, name.size() - 14) + ".weight";
      if (!DenseGemmWeightName(base)) return false;
      const auto& weight = checkpoint.At(base);
      if (weight.type != gufo::safetensors::Dtype::kBF16 || weight.shape.size() != 2 ||
          weight.shape[1] % 32 != 0) return false;
      return tensor.type == gufo::safetensors::Dtype::kF32 && tensor.shape.size() == 2 &&
             tensor.shape[0] == weight.shape[0] &&
             tensor.shape[1] == weight.shape[1] / 32;
    }
    if (!DenseGemmWeightName(name)) return false;
    return tensor.type == gufo::safetensors::Dtype::kBF16 && tensor.shape.size() == 2 &&
           tensor.shape[0] > 0 && tensor.shape[1] > 0;
  };
  for (const auto& item : items) {
    const auto& tensor = *item.tensor;
    const auto& arena = plan.arenas[item.arena];
    auto* allocation = allocations_[item.arena].get();
    const int device_index = arena.device == Device::kRocm ? 0 : 1;
    const bool transpose = arena.device == Device::kRocm &&
        should_transpose(*item.name, tensor);
    if (transpose) {
      TransposeUpload(checkpoint, tensor, ops(arena.device), allocation, item.offset,
                      buffer, transposed);
      loaded += tensor.size_bytes;
      loaded_bytes[device_index] += tensor.size_bytes;
      ++loaded_tensors[device_index];
      EmitLoadProgress(DeviceStage(arena.device), loaded_bytes[device_index],
                       planned_bytes[device_index], loaded_tensors[device_index],
                       planned_tensors[device_index], false);
      if (trace && loaded >= next_report) {
        const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::fprintf(stderr, "NemoChonk residency: %llu/%llu MiB %.1f MiB/s\n",
                     static_cast<unsigned long long>(loaded >> 20),
                     static_cast<unsigned long long>(total >> 20),
                     seconds > 0 ? loaded / 1048576.0 / seconds : 0.0);
        std::fflush(stderr);
        next_report += 2ull << 30;
      }
      continue;
    }
    for (std::uint64_t offset = 0; offset < tensor.size_bytes;) {
      const auto size = std::min<std::uint64_t>(buffer.size(), tensor.size_bytes - offset);
      const auto chunk = std::span(buffer).first(size);
      checkpoint.Read(tensor, offset, chunk);
      ops(arena.device).upload(allocation, item.offset + offset, chunk);
      const bool tensor_complete = offset + size >= tensor.size_bytes;
      offset += size;
      loaded += size;
      loaded_bytes[device_index] += size;
      if (tensor_complete) ++loaded_tensors[device_index];
      EmitLoadProgress(DeviceStage(arena.device), loaded_bytes[device_index],
                       planned_bytes[device_index], loaded_tensors[device_index],
                       planned_tensors[device_index], false);
      if (trace && loaded >= next_report) {
        const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::fprintf(stderr, "NemoChonk residency: %llu/%llu MiB %.1f MiB/s\n",
                     static_cast<unsigned long long>(loaded >> 20),
                     static_cast<unsigned long long>(total >> 20),
                     seconds > 0 ? loaded / 1048576.0 / seconds : 0.0);
        std::fflush(stderr);
        next_report += 2ull << 30;
      }
    }
  }
  Require(tensors_.size() == plan.tensor_count, "incomplete upload");
  for (int index = 0; index < 2; ++index) {
    if (planned_bytes[index] == 0 && planned_tensors[index] == 0) continue;
    EmitLoadProgress(DeviceStage(index == 0 ? Device::kRocm : Device::kCuda),
                     planned_bytes[index], planned_bytes[index], planned_tensors[index],
                     planned_tensors[index], true);
  }
  if (trace) {
    const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::fprintf(stderr, "NemoChonk residency: uploaded %llu bytes in %.2f s\n",
                 static_cast<unsigned long long>(loaded), seconds);
    std::fflush(stderr);
  }  } catch (const std::exception& e) {
    std::fprintf(stderr, "NemoChonk residency failed: stage=load_failed error=%s\n", e.what());
    std::fflush(stderr);
    EmitLoadProgress("load_failed", loaded_bytes[0] + loaded_bytes[1],
                     planned_bytes[0] + planned_bytes[1],
                     loaded_tensors[0] + loaded_tensors[1],
                     planned_tensors[0] + planned_tensors[1], false);
    throw;
  } catch (...) {
    std::fprintf(stderr, "NemoChonk residency failed: stage=load_failed error=unknown\n");
    std::fflush(stderr);
    EmitLoadProgress("load_failed", loaded_bytes[0] + loaded_bytes[1],
                     planned_bytes[0] + planned_bytes[1],
                     loaded_tensors[0] + loaded_tensors[1],
                     planned_tensors[0] + planned_tensors[1], false);
    throw;
  }
}
const DeviceTensor* ResidentWeights::Find(std::string_view name) const {
  const auto it = tensors_.find(std::string(name));
  return it == tensors_.end() ? nullptr : &it->second;
}
const DeviceTensor& ResidentWeights::At(std::string_view name) const {
  const auto* result = Find(name);
  Require(result != nullptr, "requested tensor is not resident: " + std::string(name));
  return *result;
}
}  // namespace nemochonk
