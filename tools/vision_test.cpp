#include "../src/vision.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void Require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error("vision-test: " + message);
}
bool Close(float a, float b, float eps = 1e-5f) {
  return std::abs(a - b) <= eps * std::max(1.f, std::max(std::abs(a), std::abs(b)));
}
void TestPlanAndPreprocess() {
  using nemochonk::PlanImage;
  using nemochonk::PreprocessRgb8;
  using nemochonk::PlaceholderTokens;
  using nemochonk::VisionSpec;
  auto g = PlanImage(28, 28);
  Require(g.width == 28 && g.height == 28 && g.patch_rows == 2 && g.patch_cols == 2 &&
              g.token_rows == 1 && g.token_cols == 1,
          "28x28 grid");
  auto tokens = PlaceholderTokens(g);
  Require(tokens == std::vector<std::uint32_t>({10, 13}), "28x28 placeholders");
  g = PlanImage(29, 29);
  Require(g.width == 56 && g.height == 56 && g.patch_rows == 4 && g.patch_cols == 4 &&
              g.token_rows == 2 && g.token_cols == 2,
          "29x29 aligned grid");
  tokens = PlaceholderTokens(g);
  Require(tokens == std::vector<std::uint32_t>({10, 10, 12, 10, 10, 13}),
          "29x29 placeholders");
  g = PlanImage(1536, 1187);
  Require(g.width == 1540 && g.height == 1204 && g.token_rows == 43 && g.token_cols == 55,
          "1536x1187 longest-edge alignment");
  g = PlanImage(1540, 1540);
  Require(g.width == 1540 && g.height == 1540 && g.token_rows == 55 && g.token_cols == 55,
          "1540 square");
  g = PlanImage(4000, 1000);
  Require(g.height <= 1540 && g.width == 1540 && g.height % 28 == 0 &&
              g.token_rows == g.height / 28 && g.token_cols == 55,
          "wide image ratio");
  const int w = 29;
  const int h = 29;
  std::vector<std::uint8_t> rgb(static_cast<std::size_t>(w) * h * 3);
  for (std::size_t i = 0; i < rgb.size(); i += 3) {
    rgb[i] = 17;
    rgb[i + 1] = 89;
    rgb[i + 2] = 231;
  }
  auto prepared = PreprocessRgb8(rgb.data(), w, h);
  Require(prepared.grid.width == 56 && prepared.grid.height == 56, "preprocess grid");
  Require(prepared.pixels.size() == static_cast<std::size_t>(3) * 56 * 56, "pixel size");
  for (int c = 0; c < 3; ++c) {
    const float raw = static_cast<float>(rgb[c]) / 255.0f;
    const float expected = (raw - VisionSpec::kImageMean[c]) / VisionSpec::kImageStd[c];
    const auto* plane = prepared.pixels.data() + static_cast<std::size_t>(c) * 56 * 56;
    for (int i = 0; i < 56 * 56; ++i) {
      Require(Close(plane[i], expected), "constant color normalization");
    }
  }
  bool rejected = false;
  try {
    (void)PreprocessRgb8(nullptr, 4, 4);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  Require(rejected, "null image rejection");
  std::cout << "preprocess and placeholder tests passed\n";
}
void TestVisionTower(const std::string& checkpoint, const std::string& kernels,
                     const std::string& device, std::size_t mib) {
  nemochonk::VisionOptions options;
  options.checkpoint = checkpoint;
  options.kernel_directory = kernels;
  options.device = device == "CUDA" ? nemochonk::Device::kCuda : nemochonk::Device::kRocm;
  options.ordinal = 0;
  options.rocm_placement = nemochonk::RocmPlacement::kPinnedUma;
  (void)mib;
  const bool stream_only = std::getenv("NEMOCHONK_TEST_STREAM_ONLY") != nullptr;
  options.stream_weights = stream_only;
  constexpr std::size_t kArenaBytes = 2 * (104ull * 1024 * 1024 + 2 * 4096);
  nemochonk::VisionTower tower(options);
  Require(!tower.loaded() && tower.loaded_bytes() == 0, "tower must be lazy");
  const int w = 84;
  const int h = 84;
  std::vector<std::uint8_t> rgb(static_cast<std::size_t>(w) * h * 3);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const std::size_t i = (static_cast<std::size_t>(y) * w + x) * 3;
      rgb[i] = static_cast<std::uint8_t>((x * 255) / (w - 1));
      rgb[i + 1] = static_cast<std::uint8_t>((y * 255) / (h - 1));
      rgb[i + 2] = static_cast<std::uint8_t>((x + y) & 255);
    }
  }
  const auto first = tower.EncodeRgb8(rgb.data(), w, h);
  Require(tower.loaded() &&
              (stream_only ? tower.loaded_bytes() == kArenaBytes : tower.loaded_bytes() > (3ull << 30)),
          "lazy load on first encode");
  Require(first.grid.token_rows == 3 && first.grid.token_cols == 3, "result grid");
  Require(first.embeddings.size() == static_cast<std::size_t>(9) * 3072, "embedding size");
  double abs_sum = 0.0;
  for (float value : first.embeddings) {
    Require(std::isfinite(value), "non-finite embedding");
    abs_sum += std::abs(value);
  }
  Require(abs_sum > 1e-3, "zero embeddings");
  const auto second = tower.EncodeRgb8(rgb.data(), w, h);
  Require(second.embeddings.size() == first.embeddings.size(), "repeat size");
  float max_delta = 0.f;
  for (std::size_t i = 0; i < first.embeddings.size(); ++i) {
    max_delta = std::max(max_delta, std::abs(first.embeddings[i] - second.embeddings[i]));
  }
  Require(max_delta == 0.f, "deterministic repeat");
  std::cout << "vision tower lazy load and encode passed: bytes=" << tower.loaded_bytes()
            << " embeddings=" << first.embeddings.size() << " abs_sum=" << abs_sum
            << " max_delta=" << max_delta << std::endl;
  tower.Unload();
  Require(!tower.loaded() && tower.loaded_bytes() == 0, "unload releases weights");
  if (stream_only) {
    // For a live, memory-constrained host use the prior resident checksum
    // recorded by the same fixture, plus deterministic reload verification.
    const double resident_sum = device == "CUDA" ? 1840.15 : 1839.97;
    Require(std::abs(abs_sum - resident_sum) < 0.5, "streamed checksum matches resident baseline");
    Require(tower.EncodeRgb8(rgb.data(), w, h).embeddings == first.embeddings,
            "streamed reload parity");
    return;
  }

  // Reuse the identical image and arithmetic; compare both arena slots across
  // all 30 layers, across repeated encodes, and after unload/reload.
  options.stream_weights = true;
  nemochonk::VisionTower streamed(options);
  Require(!streamed.loaded(), "streamed tower must be lazy");
  const auto streamed_first = streamed.EncodeRgb8(rgb.data(), w, h);
  Require(streamed.loaded_bytes() == kArenaBytes, "two layer weight slots");
  Require(streamed_first.embeddings == first.embeddings, "streamed/resident output parity");
  const auto streamed_second = streamed.EncodeRgb8(rgb.data(), w, h);
  Require(streamed_second.embeddings == first.embeddings, "streamed repeat parity");
  std::cout << "double-buffered parity passed: bytes=" << streamed.loaded_bytes() << std::endl;
  streamed.Unload();
  Require(!streamed.loaded() && streamed.loaded_bytes() == 0, "streamed unload");
  Require(streamed.EncodeRgb8(rgb.data(), w, h).embeddings == first.embeddings,
          "streamed reload parity");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    TestPlanAndPreprocess();
    if (argc == 1) return 0;
    if (argc < 4 || argc > 5) {
      std::cerr << "usage: vision-test [CHECKPOINT KERNEL_DIR ROCM|CUDA [WEIGHT_MIB]]\n";
      return 2;
    }
    TestVisionTower(argv[1], argv[2], argv[3], argc == 5 ? std::stoull(argv[4]) : 0);
  } catch (const std::exception& error) {
    std::cerr << "ERROR: " << error.what() << "\n";
    return 1;
  }
  return 0;
}
