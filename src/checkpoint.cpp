#include "checkpoint.hpp"
#include "reference.hpp"

#include <gufo/ext/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>

namespace nemochonk {
namespace {
namespace fs = std::filesystem;
using gufo::json::Value;
using gufo::safetensors::Dtype;

[[noreturn]] void Fail(const std::string& message) {
  throw std::runtime_error("NemoChonk: " + message);
}
void Require(bool condition, const std::string& message) {
  if (!condition) Fail(message);
}
Value ReadJson(const fs::path& path, std::uint64_t limit) {
  const auto size = fs::file_size(path);
  Require(size > 0 && size <= limit, "invalid metadata size: " + path.string());
  std::ifstream stream(path, std::ios::binary);
  std::string bytes(static_cast<std::size_t>(size), '\0');
  Require(static_cast<bool>(stream.read(bytes.data(), bytes.size())),
          "cannot read " + path.string());
  return gufo::json::parse(bytes);
}
const Value& Object(const Value& v, const char* key) {
  const auto* found = v.find(key);
  Require(found && found->is_object(), std::string("invalid object ") + key);
  return *found;
}
std::size_t Pos(const Value& v, const std::string& key) {
  const auto n = v.member_size(key);
  Require(n > 0 && n <= (1u << 30), "invalid positive integer " + key);
  return n;
}
double Positive(const Value& v, const std::string& key) {
  const auto n = v.member_double(key);
  Require(n > 0 && std::isfinite(n), "invalid positive number " + key);
  return n;
}
std::string Prefix(std::size_t index) {
  return "layers." + std::to_string(index) + ".";
}
void Shape(const TensorView& t, Dtype type,
           std::initializer_list<std::uint64_t> shape, const std::string& key) {
  Require(t.type == type && std::ranges::equal(t.shape, shape),
          "unexpected dtype/shape: " + key);
}
}  // namespace

Config Config::Load(const fs::path& directory) {
  const auto p = ReadJson(directory / "params.json", 1 << 20);
  const auto& moe = Object(p, "moe");
  const auto& dsa = Object(p, "dsa");
  const auto& gdp = Object(p, "gdp");
  const auto& mtp = Object(p, "mtp");
  const auto& wide = Object(Object(p, "residual"), "wide_residual");
  const auto& quant = Object(p, "quantization");
  const auto& converted = Object(p, "converted");
  Config c;
  c.dim = Pos(p, "dim"); c.sublayers = Pos(p, "n_layers");
  c.vocab = Pos(p, "vocab_size"); c.context = Pos(p, "max_position_embeddings");
  c.heads = Pos(p, "n_heads"); c.head_dim = Pos(p, "head_dim");
  c.kv_heads = Pos(p, "n_kv_heads"); c.dense_dim = Pos(p, "hidden_dim");
  c.experts = Pos(moe, "num_experts"); c.active_experts = Pos(moe, "num_experts_per_tok");
  c.shared_experts = Pos(moe, "num_shared_experts");
  c.latent = Pos(moe, "expert_latent_dim"); c.expert_dim = Pos(moe, "expert_hidden_dim");
  c.residuals = Pos(wide, "num_residuals"); c.topk = Pos(dsa, "topk");
  c.index_heads = Pos(dsa, "n_heads"); c.index_dim = Pos(dsa, "head_dim");
  c.gdp_qk_heads = Pos(gdp, "n_qk_heads"); c.gdp_v_heads = Pos(gdp, "n_v_heads");
  c.gdp_qk_dim = Pos(gdp, "qk_head_dim"); c.gdp_v_dim = Pos(gdp, "v_head_dim");
  c.conv = Pos(gdp, "conv_kernel_size"); c.householder = Pos(gdp, "num_householder");
  c.mtp_layers = Pos(mtp, "n_layers"); c.mtp_depth = Pos(mtp, "depth");
  c.norm_eps = Positive(p, "norm_eps"); c.routed_scale = Positive(moe, "routed_scale");
  c.relu_clamp = Positive(p, "squared_relu_tanh_clamp_scale");
  // Restrict the initial extension to the published Nano checkpoint layout.
  const auto* packed = converted.find("PackMxfp4RoutedExperts");
  Require(c.dim == 3072 && c.sublayers == 72 && c.vocab == 262144 &&
          c.context == 1048576 && c.heads == 16 && c.kv_heads == 1 &&
          c.head_dim == 256 && c.dense_dim == 12288 && c.experts == 512 &&
          c.active_experts == 10 && c.shared_experts == 1 && c.latent == 768 &&
          c.expert_dim == 4096 && c.residuals == 3 && c.topk == 2048 &&
          c.index_heads == 4 && c.index_dim == 128 && c.gdp_qk_heads == 24 &&
          c.gdp_v_heads == 24 && c.gdp_qk_dim == 128 && c.gdp_v_dim == 64 &&
          c.conv == 4 && c.householder == 3 && c.mtp_layers == 1 && c.mtp_depth == 3 &&
          packed && packed->as_bool() &&
          moe.member_str("renorm_strategy") == "NORMALIZED_SIGMOID" &&
          moe.member_str("experts_fake_quant") == "mxfp4" &&
          p.member_str("layer_naming_convention") == "megatron" &&
          p.member_str("ffn_type") == "squared_relu" &&
          quant.member_str("qformat_weight") == "fp8_e4m3" &&
          quant.member_size("block_size_out") == 1 &&
          quant.member_size("block_size_in") == 32,
          "unsupported Nano architecture or quantization");
  const auto pattern = p.member_str("hybrid_layer_pattern");
  Require(pattern.size() == c.sublayers, "invalid hybrid pattern length");
  for (std::size_t i = 0; i < pattern.size(); ++i) {
    if (pattern[i] == 'M' || pattern[i] == '*') {
      c.blocks.push_back({i, i, pattern[i] == 'M' ? Mixer::kGdp : Mixer::kSparseMqa});
    } else {
      Require(!c.blocks.empty() && c.blocks.back().ffn == Ffn::kNone &&
              (pattern[i] == '-' || pattern[i] == 'E'), "invalid hybrid pattern");
      c.blocks.back().ffn_index = i;
      c.blocks.back().ffn = pattern[i] == '-' ? Ffn::kDense : Ffn::kMoe;
    }
  }
  Require(c.blocks.size() == 40, "unexpected number of mixer blocks");
  // Nano's sparse indexers are unshared; don't silently interpret other layouts.
  std::string sharing;
  for (std::size_t i = 0; i < pattern.size(); ++i) {
    if (i) sharing += ',';
    sharing += pattern[i] == '*' ? "full" : "off";
  }
  Require(dsa.member_str("sharing") == sharing, "unsupported sparse index sharing");
  return c;
}

bool Probe(std::string_view directory) noexcept {
  try {
    fs::path path(directory);
    if (!fs::is_directory(path) ||
        !fs::is_regular_file(path / "consolidated.safetensors.index.json") ||
        !fs::is_regular_file(path / "tekken.json")) return false;
    Config::Load(path);
    return true;
  } catch (...) { return false; }
}

struct Checkpoint::Shard {
  gufo::platform::PlatformFile file = gufo::platform::kInvalidFile;
  std::uint64_t size{};
  explicit Shard(const fs::path& path) {
    std::string error;
    file = gufo::platform::OpenReadFile(path, &error);
    if (!gufo::platform::FileValid(file)) Fail("cannot open " + path.string() + ": " + error);
    const auto length = gufo::platform::FileSizeBytes(file);
    if (!length) {
      gufo::platform::CloseFile(file);
      Fail("cannot determine shard size: " + path.string());
    }
    size = *length;
  }
  ~Shard() { gufo::platform::CloseFile(file); }
  void Read(std::uint64_t offset, std::span<std::uint8_t> output) const {
    Require(offset <= size && output.size() <= size - offset, "read exceeds shard");
    while (!output.empty()) {
      const auto n = gufo::platform::ReadFileAt(file, output.data(), output.size(), offset);
      Require(n > 0 && n <= output.size(), "short shard read");
      offset += n;
      output = output.subspan(n);
    }
  }
};
Checkpoint::~Checkpoint() = default;

Checkpoint::Checkpoint(const fs::path& directory) : config_(Config::Load(directory)) {
  Require(fs::is_regular_file(directory / "tekken.json"), "missing tekken.json");
  const auto index = ReadJson(directory / "consolidated.safetensors.index.json", 32 << 20);
  const auto& weights = Object(index, "weight_map");
  std::map<std::string, std::size_t> files;
  std::unordered_map<std::string, std::string> expected;
  expected.reserve(weights.size());
  for (const auto& [name, value] : weights.members()) {
    const auto shard = value.str();
    const fs::path leaf(shard);
    Require(!shard.empty() && leaf.filename() == leaf && !leaf.is_absolute() &&
            leaf.extension() == ".safetensors", "invalid shard name: " + shard);
    Require(expected.emplace(name, shard).second, "duplicate index tensor: " + name);
    files.try_emplace(shard, files.size());
  }
  Require(files.size() == 4 && !expected.empty(), "expected four Nano shards");
  shards_.reserve(files.size());
  paths_.reserve(files.size());
  tensors_.reserve(expected.size());
  for (const auto& [name, ignored] : files) {
    (void)ignored;
    auto path = directory / name;
    auto shard = std::make_unique<Shard>(path);
    std::array<std::uint8_t, gufo::safetensors::kLengthBytes> prefix{};
    shard->Read(0, prefix);
    const auto length = gufo::safetensors::HeaderLength(std::as_bytes(std::span(prefix)), shard->size);
    std::vector<std::uint8_t> header_bytes(length);
    shard->Read(prefix.size(), header_bytes);
    const auto header = gufo::safetensors::ParseHeader(std::as_bytes(std::span(header_bytes)), shard->size);
    for (const auto& tensor : header.tensors) {
      const auto it = expected.find(tensor.name);
      Require(it != expected.end() && it->second == name,
              "tensor missing from index or in wrong shard: " + tensor.name);
      const auto offset = header.payload_offset + tensor.begin;
      TensorView view{tensor.dtype, tensor.shape,
                      tensor.end - tensor.begin,
                      shards_.size(), offset};
      Require(tensors_.emplace(tensor.name, std::move(view)).second,
              "duplicate tensor: " + tensor.name);
    }
    paths_.push_back(path);
    shards_.push_back(std::move(shard));
  }
  Require(tensors_.size() == expected.size(), "index references missing tensors");
  const auto& metadata = Object(index, "metadata");
  Require(metadata.member_size("total_size") == payload_bytes(),
          "index total_size disagrees with shard payloads");
  ValidateLayout();
}

const TensorView& Checkpoint::At(std::string_view name) const {
  const auto it = tensors_.find(std::string(name));
  if (it == tensors_.end()) Fail("missing tensor: " + std::string(name));
  return it->second;
}

Expert Checkpoint::RoutedExpert(std::string_view prefix, std::size_t expert) const {
  Require(expert < config_.experts, "expert index out of range");
  const auto p = std::string(prefix) + "experts." + std::to_string(expert) + ".";
  const auto& up = At(p + "w1.weight");
  const auto& us = At(p + "w1.weight_scale");
  const auto& down = At(p + "w2.weight");
  const auto& ds = At(p + "w2.weight_scale");
  Shape(up, Dtype::kU8, {config_.expert_dim, config_.latent / 2}, p + "w1.weight");
  Shape(us, Dtype::kU8, {config_.expert_dim, config_.latent / 32}, p + "w1.weight_scale");
  Shape(down, Dtype::kU8, {config_.latent, config_.expert_dim / 2}, p + "w2.weight");
  Shape(ds, Dtype::kU8, {config_.latent, config_.expert_dim / 32}, p + "w2.weight_scale");
  return {{up, us}, {down, ds}};
}

void Checkpoint::ValidateLayout() const {
  const auto& c = config_;
  auto bf = [&](const std::string& name, std::initializer_list<std::uint64_t> shape) {
    Shape(At(name), Dtype::kBF16, shape, name);
  };
  bf("tok_embeddings.weight", {c.vocab, c.dim});
  bf("output.weight", {c.vocab, c.dim});
  bf("norm.weight", {c.dim});
  bf("wide_residual_readout.read_logit", {c.residuals});
  auto validate_moe = [&](const std::string& p) {
    bf(p + "gate.weight", {c.experts, c.dim});
    Shape(At(p + "router_biases"), Dtype::kF32, {c.experts}, p + "router_biases");
    bf(p + "routed_expert_down_proj.weight", {c.latent, c.dim});
    bf(p + "routed_expert_up_proj.weight", {c.dim, c.latent});
    bf(p + "routed_expert_norm.weight", {c.latent});
    bf(p + "shared_experts.w1.weight", {c.expert_dim, c.dim});
    bf(p + "shared_experts.w2.weight", {c.dim, c.expert_dim});
    for (std::size_t e = 0; e < c.experts; ++e) (void)RoutedExpert(p, e);
  };
  for (const auto& block : c.blocks) {
    const auto p = Prefix(block.mixer_index);
    bf(p + "attention_norm.weight", {c.dim});
    const auto a = p + "attention.";
    if (block.mixer == Mixer::kGdp) {
      const auto q = c.gdp_qk_heads * c.gdp_qk_dim;
      const auto v = c.gdp_v_heads * c.gdp_v_dim;
      bf(a + "wq.weight", {q, c.dim});
      bf(a + "wk.weight", {q * c.householder, c.dim});
      bf(a + "wv.weight", {v * c.householder, c.dim});
      bf(a + "wo.weight", {c.dim, v});
      bf(a + "q_conv1d.weight", {q, c.conv});
      bf(a + "k_conv1d.weight", {q * c.householder, c.conv});
      bf(a + "v_conv1d.weight", {v * c.householder, c.conv});
      bf(a + "w_beta.weight", {c.gdp_v_heads * c.householder, c.dim});
      bf(a + "w_decay.weight", {c.gdp_v_heads, c.dim});
    } else {
      bf(a + "wq.weight", {c.heads * c.head_dim, c.dim});
      bf(a + "wk.weight", {c.kv_heads * c.head_dim, c.dim});
      bf(a + "wv.weight", {c.kv_heads * c.head_dim, c.dim});
      bf(a + "wo.weight", {c.dim, c.heads * c.head_dim});
      bf(a + "indexer.wq_b.weight", {c.index_heads * c.index_dim, c.dim});
      bf(a + "indexer.wk.weight", {c.index_dim, c.dim});
    }
    bf(p + "attention_connection.reader.read_logit", {c.residuals});
    bf(p + "attention_connection.writer.write_logit", {c.residuals});
    bf(p + "attention_connection.writer.discount.retention_logit", {c.residuals});
    if (block.ffn == Ffn::kNone) continue;
    const auto f = Prefix(block.FfnWeightIndex());
    bf(f + "ffn_norm.weight", {c.dim});
    bf(f + "ffn_connection.reader.read_logit", {c.residuals});
    bf(f + "ffn_connection.writer.write_logit", {c.residuals});
    bf(f + "ffn_connection.writer.discount.retention_logit", {c.residuals});
    if (block.ffn == Ffn::kDense) {
      bf(f + "ffn.ffn.w1.weight", {c.dense_dim, c.dim});
      bf(f + "ffn.ffn.w2.weight", {c.dim, c.dense_dim});
    } else {
      validate_moe(f);
      bf(f + "shortcut_moe_pre_norm.weight", {c.dim});
      bf(f + "shortcut_moe_reader.read_logit", {c.residuals});
    }
  }
  validate_moe("mtp_layers.0.");
  // Raw trunk weights are BF16 paired with FP32 block scales, not FP8 bytes.
  // A future uploader may convert to (E4M3,E8M0) but must not multiply BF16 by scale.
  for (const auto& [name, scale] : tensors_) {
    constexpr std::string_view suffix = ".qscale_weight";
    if (!name.ends_with(suffix)) continue;
    const auto base = name.substr(0, name.size() - suffix.size()) + ".weight";
    const auto& w = At(base);
    Require(w.type == Dtype::kBF16 && w.shape.size() == 2 &&
            scale.type == Dtype::kF32 && scale.shape.size() == 2 &&
            w.shape[0] == scale.shape[0] && w.shape[1] == scale.shape[1] * 32,
            "invalid BF16/MXFP8 scale pair: " + base);
  }
}

void Checkpoint::Read(const TensorView& tensor, std::uint64_t offset,
                      std::span<std::uint8_t> output) const {
  Require(tensor.shard < shards_.size() && offset <= tensor.size_bytes &&
          output.size() <= tensor.size_bytes - offset &&
          tensor.offset <= shards_[tensor.shard]->size &&
          tensor.size_bytes <= shards_[tensor.shard]->size - tensor.offset,
          "read exceeds tensor");
  shards_[tensor.shard]->Read(tensor.offset + offset, output);
}

gufo::platform::PlatformFile Checkpoint::DuplicateShard(std::size_t shard) const {
  Require(shard < shards_.size(), "invalid shard index");
  const auto fd = gufo::platform::DuplicateFile(shards_[shard]->file);
  Require(gufo::platform::FileValid(fd), "could not duplicate shard file handle");
  return fd;  // Caller owns the handle.
}
void Checkpoint::PackMxfp8Rows(std::string_view name, std::size_t first_row,
                              std::size_t rows, std::span<std::uint8_t> values,
                              std::span<std::uint8_t> exponents) const {
  constexpr std::string_view suffix = ".weight";
  Require(name.ends_with(suffix), "expected a matrix weight name");
  const auto& w = At(name);
  const auto& s = At(std::string(name.substr(0, name.size() - suffix.size())) +
                     ".qscale_weight");
  Require(w.type == Dtype::kBF16 && w.shape.size() == 2 &&
          s.type == Dtype::kF32 && s.shape.size() == 2 &&
          w.shape[0] == s.shape[0] && w.shape[1] == s.shape[1] * 32 &&
          first_row <= w.shape[0] && rows <= w.shape[0] - first_row,
          "invalid MXFP8 row selection");
  const auto cols = static_cast<std::size_t>(w.shape[1]);
  Require(values.size() == rows * cols && exponents.size() == rows * cols / 32,
          "invalid MXFP8 destination size");
  // Only a single raw BF16 row and scale row are staged at a time.
  std::vector<std::uint8_t> raw(cols * 2), scales(cols / 8);
  for (std::size_t row = 0; row < rows; ++row) {
    Read(w, (first_row + row) * raw.size(), raw);
    Read(s, (first_row + row) * scales.size(), scales);
    reference::PackMxfp8(raw, scales, values.subspan(row * cols, cols),
                         exponents.subspan(row * cols / 32, cols / 32));
  }
}

std::uint64_t Checkpoint::payload_bytes() const {
  std::uint64_t total = 0;
  for (const auto& [name, tensor] : tensors_) {
    (void)name;
    total += tensor.size_bytes;
  }
  return total;
}

float DecodeE2M1(std::uint8_t nibble) noexcept {
  constexpr float values[] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  const auto v = values[nibble & 7];
  return nibble & 8 ? -v : v;
}
float DecodeE8M0(std::uint8_t exponent) noexcept {
  return exponent == 255 ? std::numeric_limits<float>::quiet_NaN()
                         : std::ldexp(1.0f, static_cast<int>(exponent) - 127);
}
void Mxfp4Matrix::DecodeRow(const Checkpoint& checkpoint, std::size_t row,
                            std::span<float> out) const {
  Require(row < rows() && out.size() == cols(), "invalid MXFP4 row");
  std::vector<std::uint8_t> packed_row(cols() / 2), scale_row(cols() / 32);
  checkpoint.Read(packed, row * packed_row.size(), packed_row);
  checkpoint.Read(scale, row * scale_row.size(), scale_row);
  for (std::size_t col = 0; col < cols(); ++col) {
    const auto nibble = (packed_row[col / 2] >> (4 * (col & 1))) & 15;
    out[col] = DecodeE2M1(nibble) * DecodeE8M0(scale_row[col / 32]);
  }
}
}  // namespace nemochonk
