#pragma once
#include "gpu_allocators.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string_view>
#include <memory>
#include <vector>

namespace nemochonk {

struct VisionOptions {
  std::filesystem::path checkpoint;
  std::filesystem::path kernel_directory;
  Device device = Device::kRocm;
  int ordinal = 0;
  RocmPlacement rocm_placement = RocmPlacement::kPinnedUma;
  // Lazy double-buffering keeps at most two weight groups on either backend.
  bool stream_weights = false;
};

struct VisionSpec {
  static constexpr int kHidden = 2048;
  static constexpr int kLayers = 30;
  static constexpr int kHeads = 16;
  static constexpr int kHeadDim = 128;
  static constexpr int kIntermediate = 6144;
  static constexpr int kTextDim = 3072;
  static constexpr int kPatch = 14;
  static constexpr int kMerge = 2;
  static constexpr int kChannels = 3;
  static constexpr int kLongestEdge = 1540;
  static constexpr int kAlignedPatch = kPatch * kMerge;
  static constexpr float kRopeTheta = 10000.0f;
  static constexpr float kNormEps = 1e-5f;
  static constexpr float kImageMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
  static constexpr float kImageStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};
  static constexpr std::uint32_t kImageToken = 10;
  static constexpr std::uint32_t kImageBreakToken = 12;
  static constexpr std::uint32_t kImageEndToken = 13;
};

struct ImageGrid {
  int original_width{};
  int original_height{};
  int width{};
  int height{};
  int patch_rows{};
  int patch_cols{};
  int token_rows{};
  int token_cols{};
};

struct PreparedImage {
  ImageGrid grid;
  std::vector<float> pixels;
};

ImageGrid PlanImage(int width, int height);
PreparedImage PreprocessRgb8(const std::uint8_t* rgb, int width, int height);
std::vector<std::uint32_t> PlaceholderTokens(const ImageGrid& grid);

struct VisionResult {
  ImageGrid grid;
  std::vector<float> embeddings;
};

using VisionProgress = std::function<void(std::string_view, std::size_t, std::size_t)>;

class VisionTower {
 public:
  explicit VisionTower(VisionOptions options);
  ~VisionTower();
  VisionTower(const VisionTower&) = delete;
  VisionTower& operator=(const VisionTower&) = delete;

  bool loaded() const;
  std::size_t loaded_bytes() const;
  void Load();
  void Unload();
  VisionResult Encode(const PreparedImage& image, const VisionProgress& progress = {});
  VisionResult EncodeRgb8(const std::uint8_t* rgb, int width, int height);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Integration contract for callers:
// 1. Construct VisionTower once with checkpoint and kernel directory; no checkpoint
//    files or device memory are touched until the first Encode/EncodeRgb8.
// 2. For an RGB8 input image, PreprocessRgb8 returns CHW float pixels resized
//    longest-edge 1540, aligned to 28 pixels, normalized with CLIP mean/std.
// 3. Encode returns [token_rows * token_cols, 3072] row-major embeddings.
// 4. PlaceholderTokens returns the token sequence to insert at the image
//    placeholder: each row is token_cols copies of 10 plus 12, and the final
//    12 becomes 13. Replace the token_cols * token_rows occurrences of token
//    10 (in row-major order) with the corresponding rows of Encode's output.
// 5. Call Unload (or destroy VisionTower) to release device weights and workspace.

}  // namespace nemochonk
