#pragma once

#include <gufo/ext/platform/mapped_file.hpp>
#include <gufo/ext/safetensors.hpp>

#include <cstdint>
#include <filesystem>
#include <span>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace nemochonk {
enum class Mixer { kGdp, kSparseMqa };
enum class Ffn { kNone, kDense, kMoe };
struct Block {
  std::size_t mixer_index{};
  std::size_t ffn_index{};
  Mixer mixer{};
  Ffn ffn{Ffn::kNone};
  // Expert weights share the mixer's checkpoint prefix; dense FFNs do not.
  std::size_t FfnWeightIndex() const {
    return ffn == Ffn::kMoe ? mixer_index : ffn_index;
  }
};
struct Config {
  std::size_t dim{}, sublayers{}, vocab{}, context{}, heads{}, head_dim{};
  std::size_t kv_heads{}, dense_dim{}, experts{}, active_experts{}, shared_experts{};
  std::size_t latent{}, expert_dim{}, residuals{}, topk{}, index_heads{}, index_dim{};
  std::size_t gdp_qk_heads{}, gdp_v_heads{}, gdp_qk_dim{}, gdp_v_dim{}, conv{}, householder{};
  std::size_t mtp_layers{}, mtp_depth{};
  double norm_eps{}, routed_scale{}, relu_clamp{};
  std::vector<Block> blocks;
  static Config Load(const std::filesystem::path& directory);
};
struct TensorView {
  gufo::safetensors::Dtype type{};
  std::vector<std::uint64_t> shape;
  std::uint64_t size_bytes{};
  std::size_t shard{};
  std::uint64_t offset{};
};
struct Mxfp4Matrix {
  const TensorView& packed;
  const TensorView& scale;
  std::size_t rows() const { return packed.shape[0]; }
  std::size_t cols() const { return packed.shape[1] * 2; }
  void DecodeRow(const class Checkpoint& checkpoint, std::size_t row,
                 std::span<float> out) const;
};
struct Expert {
  Mxfp4Matrix up;
  Mxfp4Matrix down;
};
class Checkpoint {
 public:
  explicit Checkpoint(const std::filesystem::path& directory);
  ~Checkpoint();
  Checkpoint(const Checkpoint&) = delete;
  Checkpoint& operator=(const Checkpoint&) = delete;
  const Config& config() const { return config_; }
  const auto& tensors() const { return tensors_; }
  const auto& shard_paths() const { return paths_; }
  const TensorView& At(std::string_view name) const;
  Expert RoutedExpert(std::string_view prefix, std::size_t expert) const;
  void Read(const TensorView& tensor, std::uint64_t offset,
            std::span<std::uint8_t> output) const;
  // Convert the requested BF16 matrix rows to contiguous E4M3 values and
  // E8M0 scales, without reading or expanding the rest of the matrix.
  void PackMxfp8Rows(std::string_view weight, std::size_t first_row,
                     std::size_t rows, std::span<std::uint8_t> values,
                     std::span<std::uint8_t> exponents) const;
  gufo::platform::PlatformFile DuplicateShard(std::size_t shard) const;
  std::uint64_t payload_bytes() const;
  void ValidateLayout() const;
 private:
  Config config_;
  std::vector<std::filesystem::path> paths_;
  struct Shard;
  std::vector<std::unique_ptr<Shard>> shards_;
  std::unordered_map<std::string, TensorView> tensors_;
};
bool Probe(std::string_view directory) noexcept;
float DecodeE2M1(std::uint8_t nibble) noexcept;
float DecodeE8M0(std::uint8_t exponent) noexcept;
}  // namespace nemochonk
