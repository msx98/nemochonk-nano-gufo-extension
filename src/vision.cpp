#include "vision.hpp"
#include "checkpoint.hpp"

#include <gufo/ext/platform/library.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <future>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace nemochonk {
namespace {
[[noreturn]] void Fail(const std::string& message) {
  throw std::runtime_error("NemoChonk vision: " + message);
}
void Require(bool condition, const std::string& message) {
  if (!condition) Fail(message);
}

std::size_t AlignBytes(std::size_t bytes) {
  return (bytes + 255) & ~std::size_t(255);
}

std::vector<float> ResizeRgbAreaOrLinear(const std::uint8_t* rgb, int width, int height,
                                         int out_width, int out_height) {
  std::vector<float> result(static_cast<std::size_t>(out_width) * out_height * 3);
  if (width == out_width && height == out_height) {
    for (std::size_t i = 0; i < result.size(); ++i) result[i] = static_cast<float>(rgb[i]);
    return result;
  }
  if (out_width > width || out_height > height) {
    const double sx_scale = static_cast<double>(width) / out_width;
    const double sy_scale = static_cast<double>(height) / out_height;
    for (int y = 0; y < out_height; ++y) {
      const double sy = (y + 0.5) * sy_scale - 0.5;
      int y0 = static_cast<int>(std::floor(sy));
      const float fy = static_cast<float>(sy - y0);
      int y1 = y0 + 1;
      y0 = std::clamp(y0, 0, height - 1);
      y1 = std::clamp(y1, 0, height - 1);
      for (int x = 0; x < out_width; ++x) {
        const double sx = (x + 0.5) * sx_scale - 0.5;
        int x0 = static_cast<int>(std::floor(sx));
        const float fx = static_cast<float>(sx - x0);
        int x1 = x0 + 1;
        x0 = std::clamp(x0, 0, width - 1);
        x1 = std::clamp(x1, 0, width - 1);
        for (int c = 0; c < 3; ++c) {
          const auto at = [&](int yy, int xx) {
            return static_cast<float>(rgb[(static_cast<std::size_t>(yy) * width + xx) * 3 + c]);
          };
          const float top = at(y0, x0) * (1.f - fx) + at(y0, x1) * fx;
          const float bottom = at(y1, x0) * (1.f - fx) + at(y1, x1) * fx;
          result[(static_cast<std::size_t>(y) * out_width + x) * 3 + c] =
              top * (1.f - fy) + bottom * fy;
        }
      }
    }
    return result;
  }
  const double scale_x = static_cast<double>(width) / out_width;
  const double scale_y = static_cast<double>(height) / out_height;
  std::vector<float> horizontal(static_cast<std::size_t>(height) * out_width * 3);
  for (int x = 0; x < out_width; ++x) {
    const double start = x * scale_x;
    const double end = std::min(static_cast<double>(width), (x + 1) * scale_x);
    const int sx0 = static_cast<int>(std::floor(start));
    const int sx1 = static_cast<int>(std::ceil(end));
    std::vector<std::pair<int, float>> taps;
    for (int sx = sx0; sx < sx1; ++sx) {
      const double overlap = std::min(sx + 1.0, end) - std::max(static_cast<double>(sx), start);
      if (overlap > 0.0) taps.emplace_back(sx, static_cast<float>(overlap / scale_x));
    }
    for (int y = 0; y < height; ++y) {
      for (int c = 0; c < 3; ++c) {
        float sum = 0.f;
        for (const auto& [sx, weight] : taps) {
          sum = std::fma(weight,
                         static_cast<float>(rgb[(static_cast<std::size_t>(y) * width + sx) * 3 + c]),
                         sum);
        }
        horizontal[(static_cast<std::size_t>(y) * out_width + x) * 3 + c] = sum;
      }
    }
  }
  for (int y = 0; y < out_height; ++y) {
    const double start = y * scale_y;
    const double end = std::min(static_cast<double>(height), (y + 1) * scale_y);
    const int sy0 = static_cast<int>(std::floor(start));
    const int sy1 = static_cast<int>(std::ceil(end));
    std::vector<std::pair<int, float>> taps;
    for (int sy = sy0; sy < sy1; ++sy) {
      const double overlap = std::min(sy + 1.0, end) - std::max(static_cast<double>(sy), start);
      if (overlap > 0.0) taps.emplace_back(sy, static_cast<float>(overlap / scale_y));
    }
    for (int x = 0; x < out_width; ++x) {
      for (int c = 0; c < 3; ++c) {
        float sum = 0.f;
        for (const auto& [sy, weight] : taps) {
          sum = std::fma(weight,
                         horizontal[(static_cast<std::size_t>(sy) * out_width + x) * 3 + c],
                         sum);
        }
        result[(static_cast<std::size_t>(y) * out_width + x) * 3 + c] = sum;
      }
    }
  }
  return result;
}

bool ShapeIs(const TensorView& view, std::initializer_list<std::uint64_t> shape) {
  return view.type == gufo::safetensors::Dtype::kBF16 &&
         std::ranges::equal(view.shape, shape);
}

using GemmFn = int (*)(int, const void*, const void*, void*, int, int, int);
using RmsFn = int (*)(int, const void*, void*, const void*, int, int, float);
using AddFn = int (*)(int, void*, const void*, int);
using RopeFn = int (*)(int, void*, void*, int, int, int, int, float);
using AttnFn = int (*)(int, const void*, const void*, const void*, void*, int, int, int);
using ConvertKvFn = int (*)(int, const void*, const void*, void*, void*, int, int);
using AttnBf16Fn = int (*)(int, const void*, const void*, const void*, const void*, const void*,
                           void*, int, int, int);
using SiluFn = int (*)(int, const void*, const void*, void*, int);
using GeluFn = int (*)(int, void*, int);
using PatchifyFn = int (*)(int, const void*, void*, int, int, int, int, int);
using MergeFn = int (*)(int, const void*, void*, int, int, int);
using SyncFn = int (*)(int);
using DownloadFn = int (*)(int, void*, const void*, std::size_t);
using ErrorFn = const char* (*)(int);

struct Kernels {
  gufo::platform::Library library;
  GemmFn gemm{};
  RmsFn rmsnorm{};
  AddFn add{};
  RopeFn rope{};
  AttnFn attention{};
  ConvertKvFn convert_kv_bf16{};
  AttnBf16Fn attention_bf16_kv{};
  SiluFn silu_mul{};
  GeluFn gelu_tanh{};
  PatchifyFn patchify{};
  MergeFn merge_pack{};
  SyncFn sync{};
  DownloadFn download{};
  ErrorFn error{};
  template <class T>
  T Load(const char* name) {
    return reinterpret_cast<T>(library.Symbol(name));
  }
  explicit Kernels(const std::filesystem::path& path) : library(path.string()) {
    gemm = Load<GemmFn>("nv_gemm");
    rmsnorm = Load<RmsFn>("nv_rmsnorm");
    add = Load<AddFn>("nv_add");
    rope = Load<RopeFn>("nv_rope");
    attention = Load<AttnFn>("nv_attention");
    convert_kv_bf16 = Load<ConvertKvFn>("nv_convert_kv_bf16");
    attention_bf16_kv = Load<AttnBf16Fn>("nv_attention_bf16_kv");
    silu_mul = Load<SiluFn>("nv_silu_mul");
    gelu_tanh = Load<GeluFn>("nv_gelu_tanh");
    patchify = Load<PatchifyFn>("nv_patchify");
    merge_pack = Load<MergeFn>("nv_merge_pack");
    sync = Load<SyncFn>("nv_sync");
    download = Load<DownloadFn>("nv_download");
    error = Load<ErrorFn>("nv_error");
  }
};

struct WeightRef {
  void* ptr{};
  std::size_t bytes{};
};

struct WorkspacePlan {
  std::size_t patches{}, x{}, norm{}, q{}, k{}, v{}, tmp{}, gate{}, up{}, image{};
  std::size_t k_bf16{}, v_bf16{};
  std::size_t bytes{};
};

WorkspacePlan PlanWorkspace(int tokens, int image_pixels) {
  const std::size_t n = static_cast<std::size_t>(tokens);
  const std::size_t m = n / 4;
  std::size_t cursor = 0;
  auto take = [&](std::size_t floats) {
    const std::size_t offset = cursor;
    cursor += AlignBytes(floats * sizeof(float));
    return offset;
  };
  WorkspacePlan p;
  p.patches = take(n * 588);
  p.x = take(n * 2048);
  p.norm = take(std::max(n * 2048, m * 3072));
  p.q = take(n * 2048);
  p.k = take(n * 2048);
  p.v = take(n * 2048);
  p.tmp = take(std::max(n * 2048, m * 3072));
  const std::size_t padded_tokens = (n + 63) / 64 * 64;
  const std::size_t kv_bf16_bytes = padded_tokens * 2048 * sizeof(std::uint16_t);
  p.gate = take(std::max(std::max(n * 6144, m * 8192), 2 * kv_bf16_bytes / sizeof(float)));
  p.k_bf16 = p.gate;
  p.v_bf16 = p.gate + AlignBytes(kv_bf16_bytes);
  p.up = take(n * 6144);
  p.image = take(static_cast<std::size_t>(image_pixels));
  p.bytes = cursor;
  return p;
}

}  // namespace

ImageGrid PlanImage(int width, int height) {
  Require(width > 0 && height > 0, "invalid image dimensions");
  ImageGrid grid;
  grid.original_width = width;
  grid.original_height = height;
  int h0 = height;
  int w0 = width;
  const double ratio = std::max(static_cast<double>(height) / VisionSpec::kLongestEdge,
                                static_cast<double>(width) / VisionSpec::kLongestEdge);
  if (ratio > 1.0) {
    h0 = std::max(1, static_cast<int>(std::nearbyint(height / ratio)));
    w0 = std::max(1, static_cast<int>(std::nearbyint(width / ratio)));
  }
  const int align = VisionSpec::kAlignedPatch;
  const int rows = std::max(1, (h0 - 1) / align + 1);
  const int cols = std::max(1, (w0 - 1) / align + 1);
  grid.height = rows * align;
  grid.width = cols * align;
  grid.patch_rows = grid.height / VisionSpec::kPatch;
  grid.patch_cols = grid.width / VisionSpec::kPatch;
  grid.token_rows = grid.height / align;
  grid.token_cols = grid.width / align;
  return grid;
}

PreparedImage PreprocessRgb8(const std::uint8_t* rgb, int width, int height) {
  Require(rgb != nullptr, "missing RGB image data");
  PreparedImage prepared;
  prepared.grid = PlanImage(width, height);
  const auto resized = ResizeRgbAreaOrLinear(rgb, width, height, prepared.grid.width,
                                             prepared.grid.height);
  const int out_h = prepared.grid.height;
  const int out_w = prepared.grid.width;
  const std::size_t plane = static_cast<std::size_t>(out_h) * out_w;
  prepared.pixels.resize(plane * 3);
  for (int c = 0; c < 3; ++c) {
    const float mean = VisionSpec::kImageMean[c];
    const float std = VisionSpec::kImageStd[c];
    float* plane_out = prepared.pixels.data() + static_cast<std::size_t>(c) * plane;
    for (std::size_t i = 0; i < plane; ++i) {
      const float raw = resized[i * 3 + static_cast<std::size_t>(c)] / 255.0f;
      plane_out[i] = (raw - mean) / std;
    }
  }
  return prepared;
}

std::vector<std::uint32_t> PlaceholderTokens(const ImageGrid& grid) {
  Require(grid.token_rows > 0 && grid.token_cols > 0, "invalid image grid");
  std::vector<std::uint32_t> tokens;
  tokens.reserve(static_cast<std::size_t>(grid.token_rows) * (grid.token_cols + 1));
  for (int row = 0; row < grid.token_rows; ++row) {
    for (int col = 0; col < grid.token_cols; ++col) tokens.push_back(VisionSpec::kImageToken);
    tokens.push_back(VisionSpec::kImageBreakToken);
  }
  tokens.back() = VisionSpec::kImageEndToken;
  return tokens;
}

struct VisionTower::Impl {
  VisionOptions options;
  mutable std::mutex mutex;
  bool loaded{};
  std::size_t loaded_bytes{};
  DeviceAllocator allocator;
  std::shared_ptr<void> weights;
  using WeightRefs = std::unordered_map<std::string, WeightRef>;
  WeightRefs refs;
  std::unique_ptr<Kernels> kernels;
  std::shared_ptr<void> workspace;
  std::size_t workspace_bytes{};
  struct Item {
    std::string name;
    const TensorView* view;
    std::size_t offset;
  };
  std::unique_ptr<Checkpoint> stream_checkpoint;
  std::vector<std::vector<Item>> stream_groups;
  std::vector<std::uint8_t> stream_staging;
  std::size_t stream_slot_bytes{};

  explicit Impl(VisionOptions opt) : options(std::move(opt)) {}

  void Check(int status) const {
    if (status != 0) {
      const char* message = kernels && kernels->error ? kernels->error(status) : "kernel failure";
      Fail(std::string("device call failed: ") + (message ? message : "unknown"));
    }
  }
  int Ordinal() const { return options.ordinal; }
  void* W(const std::string& name) const {
    const auto it = refs.find(name);
    Require(it != refs.end(), "missing loaded weight: " + name);
    return it->second.ptr;
  }

  WeightRefs UploadGroup(const Checkpoint& checkpoint, const std::vector<Item>& items,
                         const std::shared_ptr<void>& allocation, std::vector<std::uint8_t>& staging,
                         const VisionProgress& progress = {}, std::size_t total = 0,
                         std::size_t slot_offset = 0) {
    WeightRefs uploaded;
    uploaded.reserve(items.size());
    const auto base = reinterpret_cast<std::uintptr_t>(allocation.get()) + slot_offset;
    std::size_t reported = 0;
    if (progress) progress("vision_load", 0, total);
    for (const auto& item : items) {
      staging.resize(static_cast<std::size_t>(item.view->size_bytes));
      checkpoint.Read(*item.view, 0, staging);
      allocator.upload(allocation.get(), slot_offset + item.offset, staging);
      const auto done = item.offset + AlignBytes(item.view->size_bytes);
      if (progress && done < total && done - reported >= (64u << 20)) {
        progress("vision_load", done, total);
        reported = done;
      }
      uploaded.emplace(item.name, WeightRef{reinterpret_cast<void*>(base + item.offset),
                                           static_cast<std::size_t>(item.view->size_bytes)});
    }
    if (progress) progress("vision_load", total, total);
    return uploaded;
  }

  // Alternate two slots: loading the next group never overwrites weights
  // referenced by the running kernels. The host joins at a layer boundary.
  WeightRefs ReadGroup(std::size_t group, const VisionProgress& progress = {}) {
    const auto& items = stream_groups.at(group);
    const auto& last = items.back();
    const auto total = last.offset + AlignBytes(last.view->size_bytes);
    return UploadGroup(*stream_checkpoint, items, weights, stream_staging, progress, total,
                       (group % 2) * stream_slot_bytes);
  }

  void LoadLocked(const VisionProgress& progress = {}) {
    if (loaded) return;
    const char* leaf = options.device == Device::kRocm ? "libnemochonk_vision_hip.so"
                                                       : "libnemochonk_vision_cuda.so";
    auto checkpoint = std::make_unique<Checkpoint>(options.checkpoint);
    std::vector<std::vector<Item>> groups(1);
    std::size_t total = 0;
    std::size_t max_group_bytes = 0;
    std::size_t cursor = 0;
    auto next_group = [&] {
      max_group_bytes = std::max(max_group_bytes, cursor);
      if (options.stream_weights) cursor = 0;
      groups.emplace_back();
    };
    auto expect = [&](std::string name, std::initializer_list<std::uint64_t> shape) {
      const auto& view = checkpoint->At(name);
      Require(ShapeIs(view, shape), "unexpected dtype/shape for " + name);
      groups.back().push_back({std::move(name), &view, cursor});
      cursor += AlignBytes(view.size_bytes);
      total += AlignBytes(view.size_bytes);
    };
    expect("vision_encoder.patch_conv.weight", {2048, 3, 14, 14});
    expect("vision_encoder.ln_pre.weight", {2048});
    for (int layer = 0; layer < VisionSpec::kLayers; ++layer) {
      next_group();
      const std::string p = "vision_encoder.transformer.layers." + std::to_string(layer) + ".";
      expect(p + "attention.wq.weight", {2048, 2048});
      expect(p + "attention.wk.weight", {2048, 2048});
      expect(p + "attention.wv.weight", {2048, 2048});
      expect(p + "attention.wo.weight", {2048, 2048});
      expect(p + "attention_norm.weight", {2048});
      expect(p + "feed_forward.w1.weight", {6144, 2048});
      expect(p + "feed_forward.w3.weight", {6144, 2048});
      expect(p + "feed_forward.w2.weight", {2048, 6144});
      expect(p + "ffn_norm.weight", {2048});
    }
    next_group();
    expect("pre_mm_projector_norm.weight", {2048});
    expect("patch_merger.merging_layer.weight", {2048, 8192});
    expect("vision_language_adapter.w_in.weight", {3072, 2048});
    expect("vision_language_adapter.w_out.weight", {3072, 3072});

    max_group_bytes = std::max(max_group_bytes, cursor);
    const auto allocation_bytes = options.stream_weights ? 2 * max_group_bytes : total;
    if (options.device == Device::kRocm) {
      allocator = MakeRocmAllocator(options.ordinal, options.rocm_placement);
    } else {
      allocator = MakeCudaAllocator(options.ordinal);
    }
    Require(bool(allocator.allocate) && bool(allocator.upload), "allocator unavailable");
    if (!options.stream_weights && progress) progress("vision_load", 0, total);
    auto allocation = allocator.allocate(allocation_bytes);
    Require(bool(allocation), "vision weight allocation failed");
    auto new_kernels = std::make_unique<Kernels>(options.kernel_directory / leaf);
    refs.clear();
    if (options.stream_weights) {
      stream_checkpoint = std::move(checkpoint);
      stream_groups = std::move(groups);
      stream_slot_bytes = max_group_bytes;
    } else {
      std::vector<Item> items;
      for (const auto& group : groups) items.insert(items.end(), group.begin(), group.end());
      std::vector<std::uint8_t> staging;
      refs = UploadGroup(*checkpoint, items, allocation, staging, progress, total);
    }
    weights = std::move(allocation);
    kernels = std::move(new_kernels);
    loaded_bytes = allocation_bytes;
    loaded = true;
  }

  void UnloadLocked() {
    kernels.reset();
    weights.reset();
    refs.clear();
    stream_groups.clear();
    stream_checkpoint.reset();
    std::vector<std::uint8_t>().swap(stream_staging);
    stream_slot_bytes = 0;
    workspace.reset();
    workspace_bytes = 0;
    loaded_bytes = 0;
    loaded = false;
    allocator = DeviceAllocator{};
  }

  VisionResult EncodeLocked(const PreparedImage& image, const VisionProgress& progress) {
    LoadLocked(progress);

    const auto& grid = image.grid;
    Require(grid.width > 0 && grid.height > 0 && grid.patch_rows > 0 &&
                grid.patch_cols > 0 && grid.patch_rows % 2 == 0 && grid.patch_cols % 2 == 0,
            "invalid prepared image grid");
    const int tokens = grid.patch_rows * grid.patch_cols;
    const int merged = grid.token_rows * grid.token_cols;
    Require(tokens == 4 * merged, "patch grid does not match merged grid");
    const std::size_t pixels = static_cast<std::size_t>(grid.width) * grid.height * 3;
    Require(image.pixels.size() == pixels, "prepared pixel buffer size mismatch");
    const WorkspacePlan plan = PlanWorkspace(tokens, static_cast<int>(pixels));
    if (progress) progress("vision_workspace", 0, plan.bytes);
    if (!workspace || workspace_bytes < plan.bytes) {
      workspace = allocator.allocate(plan.bytes);
      Require(bool(workspace), "vision workspace allocation failed");
      workspace_bytes = plan.bytes;
    }
    const auto base = reinterpret_cast<std::uintptr_t>(workspace.get());
    auto ptr = [&](std::size_t offset) { return reinterpret_cast<void*>(base + offset); };
    allocator.upload(workspace.get(), plan.image,
                     std::span<const std::uint8_t>(
                         reinterpret_cast<const std::uint8_t*>(image.pixels.data()),
                         image.pixels.size() * sizeof(float)));
    if (progress) progress("vision_workspace", plan.bytes, plan.bytes);
    std::future<WeightRefs> next;
    const auto use_group = [&](std::size_t group) {
      if (!options.stream_weights) return;
      refs = group == 0 ? ReadGroup(group, progress) : next.get();
      if (group + 1 < stream_groups.size()) {
        next = std::async(std::launch::async, [this, group] { return ReadGroup(group + 1); });
      }
    };
    use_group(0);
    if (progress) progress("vision_patch", 0, 1);
    Kernels& k = *kernels;
    const int ord = Ordinal();
    Check(k.patchify(ord, ptr(plan.image), ptr(plan.patches), 3, grid.height, grid.width, 14, 14));
    const auto gemm = [&](const void* a, const std::string& weight, void* out, int m, int n,
                          int inner) {
      Check(k.gemm(ord, a, W(weight), out, m, n, inner));
    };
    const auto norm = [&](void* in, void* out, const std::string& weight, int rows, int cols) {
      Check(k.rmsnorm(ord, in, out, W(weight), rows, cols, VisionSpec::kNormEps));
    };
    const std::string layer_prefix = "vision_encoder.transformer.layers.";
    gemm(ptr(plan.patches), "vision_encoder.patch_conv.weight", ptr(plan.x), tokens, 2048, 588);
    norm(ptr(plan.x), ptr(plan.x), "vision_encoder.ln_pre.weight", tokens, 2048);
    // The streaming path must settle patches before reusing the weight buffer.
    if (options.stream_weights) {
      Check(k.sync(ord));
      if (progress) progress("vision_patch", 1, 1);
    }
    if (options.stream_weights && progress) progress("vision_encode", 0, VisionSpec::kLayers);
    for (int layer = 0; layer < VisionSpec::kLayers; ++layer) {
      use_group(layer + 1);
      const std::string p = layer_prefix + std::to_string(layer) + ".";
      norm(ptr(plan.x), ptr(plan.norm), p + "attention_norm.weight", tokens, 2048);
      gemm(ptr(plan.norm), p + "attention.wq.weight", ptr(plan.q), tokens, 2048, 2048);
      gemm(ptr(plan.norm), p + "attention.wk.weight", ptr(plan.k), tokens, 2048, 2048);
      gemm(ptr(plan.norm), p + "attention.wv.weight", ptr(plan.v), tokens, 2048, 2048);
      Check(k.rope(ord, ptr(plan.q), ptr(plan.k), tokens, 16, 128, grid.patch_cols,
                   VisionSpec::kRopeTheta));
      const int padded_tokens = (tokens + 63) / 64 * 64;
      Check(k.convert_kv_bf16(ord, ptr(plan.k), ptr(plan.v), ptr(plan.k_bf16),
                              ptr(plan.v_bf16), tokens * 16 * 128, padded_tokens * 16 * 128));
      Check(k.attention_bf16_kv(ord, ptr(plan.q), ptr(plan.k), ptr(plan.v), ptr(plan.k_bf16),
                                ptr(plan.v_bf16), ptr(plan.tmp), tokens, 16, 128));
      gemm(ptr(plan.tmp), p + "attention.wo.weight", ptr(plan.q), tokens, 2048, 2048);
      Check(k.add(ord, ptr(plan.x), ptr(plan.q), tokens * 2048));
      norm(ptr(plan.x), ptr(plan.norm), p + "ffn_norm.weight", tokens, 2048);
      gemm(ptr(plan.norm), p + "feed_forward.w1.weight", ptr(plan.gate), tokens, 6144, 2048);
      gemm(ptr(plan.norm), p + "feed_forward.w3.weight", ptr(plan.up), tokens, 6144, 2048);
      Check(k.silu_mul(ord, ptr(plan.gate), ptr(plan.up), ptr(plan.gate), tokens * 6144));
      gemm(ptr(plan.gate), p + "feed_forward.w2.weight", ptr(plan.tmp), tokens, 2048, 6144);
      Check(k.add(ord, ptr(plan.x), ptr(plan.tmp), tokens * 2048));
      if (progress || options.stream_weights) Check(k.sync(ord));
      if (progress) progress("vision_encode", layer + 1, VisionSpec::kLayers);
    }
    if (progress) progress("vision_project", 0, 1);
    use_group(VisionSpec::kLayers + 1);
    norm(ptr(plan.x), ptr(plan.x), "pre_mm_projector_norm.weight", tokens, 2048);
    Check(k.merge_pack(ord, ptr(plan.x), ptr(plan.gate), grid.patch_rows, grid.patch_cols, 2048));
    gemm(ptr(plan.gate), "patch_merger.merging_layer.weight", ptr(plan.tmp), merged, 2048, 8192);
    gemm(ptr(plan.tmp), "vision_language_adapter.w_in.weight", ptr(plan.norm), merged, 3072, 2048);
    Check(k.gelu_tanh(ord, ptr(plan.norm), merged * 3072));
    gemm(ptr(plan.norm), "vision_language_adapter.w_out.weight", ptr(plan.tmp), merged, 3072, 3072);
    Check(k.sync(ord));
    VisionResult result;
    result.grid = grid;
    result.embeddings.resize(static_cast<std::size_t>(merged) * 3072);
    Check(k.download(ord, result.embeddings.data(), ptr(plan.tmp),
                     result.embeddings.size() * sizeof(float)));
    if (progress) progress("vision_project", 1, 1);
    return result;
  }
};

VisionTower::VisionTower(VisionOptions options) : impl_(std::make_unique<Impl>(std::move(options))) {}
VisionTower::~VisionTower() = default;

bool VisionTower::loaded() const {
  std::lock_guard lock(impl_->mutex);
  return impl_->loaded;
}

std::size_t VisionTower::loaded_bytes() const {
  std::lock_guard lock(impl_->mutex);
  return impl_->loaded_bytes;
}

void VisionTower::Load() {
  std::lock_guard lock(impl_->mutex);
  impl_->LoadLocked();
}

void VisionTower::Unload() {
  std::lock_guard lock(impl_->mutex);
  impl_->UnloadLocked();
}

VisionResult VisionTower::Encode(const PreparedImage& image, const VisionProgress& progress) {
  std::lock_guard lock(impl_->mutex);
  return impl_->EncodeLocked(image, progress);
}

VisionResult VisionTower::EncodeRgb8(const std::uint8_t* rgb, int width, int height) {
  return Encode(PreprocessRgb8(rgb, width, height));
}

}  // namespace nemochonk
