#include "mtp.hpp"
#include "device_kernels.hpp"

#include <gufo/ext/platform/library.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace nemochonk {
namespace {
using gpu::Call;
using gpu::Op;
using Dtype = gufo::safetensors::Dtype;
constexpr std::size_t kIndexRow = 132, kKvRow = 528;
[[noreturn]] void Fail(std::string message) {
  throw std::runtime_error("NemoChonk MTP: " + message);
}
void Require(bool condition, std::string message) {
  if (!condition) Fail(std::move(message));
}
std::size_t DeviceIndex(Device d) { return d == Device::kRocm ? 0 : 1; }
struct Buffer {
  std::shared_ptr<void> owner;
  std::size_t size{};
  void* ptr() const { return owner.get(); }
  void* offset(std::size_t n) const {
    Require(n <= size, "buffer offset out of range");
    return reinterpret_cast<void*>(reinterpret_cast<std::uintptr_t>(ptr()) + n);
  }
};
std::span<const std::uint8_t> Bytes(const void* p, std::size_t n) {
  return {static_cast<const std::uint8_t*>(p), n};
}
std::span<std::uint8_t> MutableBytes(void* p, std::size_t n) {
  return {static_cast<std::uint8_t*>(p), n};
}
class Gpu {
 public:
  Gpu(Device device, int ordinal, const std::filesystem::path& path,
      RocmPlacement rocm)
      : library_(path.string()), ordinal_(ordinal),
        allocator_(device == Device::kRocm ? MakeRocmAllocator(ordinal, rocm)
                                           : MakeCudaAllocator(ordinal)) {}
  Buffer Alloc(std::size_t bytes) const {
    Require(bytes > 0, "zero allocation");
    auto p = allocator_.allocate(bytes);
    Require(bool(p), "device allocation failed");
    return {std::move(p), bytes};
  }
  void Upload(const Buffer& b, std::span<const std::uint8_t> bytes) const {
    Require(bytes.size() <= b.size, "upload exceeds buffer");
    allocator_.upload(b.ptr(), 0, bytes);
  }
  void UploadAt(const Buffer& b, std::size_t offset,
                std::span<const std::uint8_t> bytes) const {
    Require(offset <= b.size && bytes.size() <= b.size - offset,
            "upload exceeds buffer");
    allocator_.upload(b.ptr(), offset, bytes);
  }
  void Download(const Buffer& b, std::span<std::uint8_t> bytes) const {
    Require(bytes.size() <= b.size, "download exceeds buffer");
    Check(download_(ordinal_, bytes.data(), b.ptr(), bytes.size()));
  }
  void DownloadAt(const Buffer& b, std::size_t offset,
                  std::span<std::uint8_t> bytes) const {
    Require(offset <= b.size && bytes.size() <= b.size - offset,
            "download exceeds buffer");
    const auto* source = reinterpret_cast<const std::uint8_t*>(b.ptr()) + offset;
    Check(download_(ordinal_, bytes.data(), source, bytes.size()));
  }
  void Zero(const Buffer& b) const { Check(zero_(ordinal_, b.ptr(), b.size)); }
  void Sync() const { Check(sync_(ordinal_)); }
  void Run(Op op, std::initializer_list<void*> pointers,
           std::initializer_list<std::int64_t> dims = {},
           std::initializer_list<float> scalars = {}) const {
    Require(pointers.size() <= 12 && dims.size() <= 8 && scalars.size() <= 4,
            "invalid kernel call");
    Call c{};
    std::size_t i = 0;
    for (auto* p : pointers) c.p[i++] = p;
    i = 0;
    for (auto n : dims) c.n[i++] = n;
    i = 0;
    for (auto f : scalars) c.f[i++] = f;
    Check(launch_(ordinal_, int(op), &c));
  }
  std::size_t SortBytes(std::size_t len) const {
    std::size_t n = 0;
    Check(sort_bytes_(ordinal_, int(len), &n));
    return n;
  }
  void Sort(std::size_t len, const Buffer& work, const Buffer& scores,
            const Buffer& sorted, const Buffer& ids, const Buffer& result) const {
    Check(sort_(ordinal_, int(len), work.ptr(), work.size,
                static_cast<const float*>(scores.ptr()),
                static_cast<float*>(sorted.ptr()),
                static_cast<const int*>(ids.ptr()), static_cast<int*>(result.ptr())));
  }
  const DeviceAllocator& allocator() const { return allocator_; }
  bool DenseWeightTransposed() const { return dense_transposed_() != 0; }
 private:
  template <class T> T Symbol(const char* name) {
    return reinterpret_cast<T>(library_.Symbol(name));
  }
  void Check(int status) const {
    if (status) Fail(error_(status));
  }
  gufo::platform::Library library_;
  int ordinal_;
  DeviceAllocator allocator_;
  gpu::Launch launch_ = Symbol<gpu::Launch>("nc_launch");
  gpu::Sync sync_ = Symbol<gpu::Sync>("nc_sync");
  gpu::Transfer download_ = Symbol<gpu::Transfer>("nc_download");
  gpu::Zero zero_ = Symbol<gpu::Zero>("nc_zero");
  gpu::SortBytes sort_bytes_ = Symbol<gpu::SortBytes>("nc_sort_bytes");
  gpu::Sort sort_ = Symbol<gpu::Sort>("nc_sort");
  gpu::Error error_ = Symbol<gpu::Error>("nc_error");
  int (*dense_transposed_)() = Symbol<int(*)()>("nc_dense_transposed_weights");
};
}  // namespace

struct MtpModel::Impl {
  Config c;
  MtpOptions options;
  const ResidentWeights* resident{};
  MtpSharedWeights shared;
  Device mtp_device{};
  Device embed_device{};
  Device lm_device{};
  std::uint64_t embed_rows{};
  std::uint64_t lm_rows{};
  std::array<std::unique_ptr<Gpu>, 2> gpu;
  Buffer expert_table;
  std::mutex mutex;

  Impl(const Config& config, const ResidentWeights& weights, MtpSharedWeights sh,
       const MtpOptions& opt)
      : c(config), options(opt), resident(&weights), shared(sh) {
    Require(c.mtp_layers == 1, "only one MTP layer is supported");
    Require(options.context > 0 && options.context <= c.context,
            "invalid MTP context capacity");
    Require(shared.embedding != nullptr && shared.lm_head != nullptr,
            "shared embedding and lm_head tensors are required");
    const auto check_shared = [&](const DeviceTensor& t, const char* label) {
      Require(t.type == Dtype::kBF16 && t.shape.size() == 2 && t.shape[0] > 0 &&
                  t.shape[1] == c.dim,
              std::string("invalid shared tensor: ") + label);
    };
    check_shared(*shared.embedding, "embedding");
    check_shared(*shared.lm_head, "lm_head");
    embed_device = shared.embedding->device;
    lm_device = shared.lm_head->device;
    embed_rows = shared.embedding->shape[0];
    lm_rows = shared.lm_head->shape[0];
    const auto& linear = weights.At("mtp_linear.weight");
    mtp_device = linear.device;
    auto ensure = [&](Device d) -> Gpu& {
      auto& slot = gpu[DeviceIndex(d)];
      if (!slot) {
        slot = std::make_unique<Gpu>(
            d, d == Device::kRocm ? options.rocm_device : options.cuda_device,
            options.kernel_directory /
                (d == Device::kRocm ? "libnemochonk_hip.so"
                                    : "libnemochonk_cuda.so"),
            options.rocm_placement);
      }
      return *slot;
    };
    ensure(mtp_device);
    ensure(embed_device);
    ensure(lm_device);
    auto check = [&](const std::string& name, Dtype type,
                     std::initializer_list<std::uint64_t> shape) -> const void* {
      const auto& t = resident->At(name);
      Require(t.device == mtp_device,
              "MTP tensor on wrong device: " + name);
      Require(t.type == type && t.shape.size() == shape.size() &&
                  std::equal(t.shape.begin(), t.shape.end(), shape.begin(),
                             shape.end()),
              "unexpected MTP dtype/shape: " + name);
      return t.ptr;
    };
    auto scale = [&](const std::string& matrix, std::uint64_t rows,
                     std::uint64_t cols) {
      (void)check(matrix + ".qscale_weight", Dtype::kF32,
                  {rows, cols / 32});
    };
    const auto dim = c.dim;
    const auto qdim = c.heads * c.head_dim;
    const auto kvdim = c.kv_heads * c.head_dim;
    check("mtp_norm_e.weight", Dtype::kBF16, {dim});
    check("mtp_norm_h.weight", Dtype::kBF16, {dim});
    check("mtp_norm.weight", Dtype::kBF16, {dim});
    check("mtp_linear.weight", Dtype::kBF16, {dim, 2 * dim});
    scale("mtp_linear", dim, 2 * dim);
    const std::string b = "mtp_layers.0.";
    const std::string a = b + "attention.";
    const std::string ix = a + "indexer.";
    check(a + "wq.weight", Dtype::kBF16, {qdim, dim});
    scale(a + "wq", qdim, dim);
    check(a + "wk.weight", Dtype::kBF16, {kvdim, dim});
    scale(a + "wk", kvdim, dim);
    check(a + "wv.weight", Dtype::kBF16, {kvdim, dim});
    scale(a + "wv", kvdim, dim);
    check(a + "wo.weight", Dtype::kBF16, {dim, qdim});
    scale(a + "wo", dim, qdim);
    check(ix + "q_input_norm.weight", Dtype::kBF16, {dim});
    check(ix + "q_input_norm.bias", Dtype::kBF16, {dim});
    check(ix + "wq_b.weight", Dtype::kBF16,
          {c.index_heads * c.index_dim, dim});
    scale(ix + "wq_b", c.index_heads * c.index_dim, dim);
    check(ix + "wk.weight", Dtype::kBF16, {c.index_dim, dim});
    check(ix + "weights_proj.weight", Dtype::kBF16, {c.index_heads, dim});
    check(ix + "k_norm.weight", Dtype::kBF16, {c.index_dim});
    check(ix + "k_norm.bias", Dtype::kBF16, {c.index_dim});
    check(b + "attention_norm.weight", Dtype::kBF16, {dim});
    check(b + "ffn_norm.weight", Dtype::kBF16, {dim});
    check(b + "shortcut_moe_pre_norm.weight", Dtype::kBF16, {dim});
    check(b + "gate.weight", Dtype::kBF16, {c.experts, dim});
    check(b + "router_biases", Dtype::kF32, {c.experts});
    check(b + "routed_expert_down_proj.weight", Dtype::kBF16,
          {c.latent, dim});
    check(b + "routed_expert_up_proj.weight", Dtype::kBF16,
          {dim, c.latent});
    check(b + "routed_expert_norm.weight", Dtype::kBF16, {c.latent});
    check(b + "shared_experts.w1.weight", Dtype::kBF16,
          {c.expert_dim, dim});
    scale(b + "shared_experts.w1", c.expert_dim, dim);
    check(b + "shared_experts.w2.weight", Dtype::kBF16,
          {dim, c.expert_dim});
    scale(b + "shared_experts.w2", dim, c.expert_dim);
    std::vector<gpu::ExpertPtrs> table;
    table.reserve(c.experts);
    for (std::size_t e = 0; e < c.experts; ++e) {
      const auto p = b + "experts." + std::to_string(e) + ".";
      const auto* up = check(p + "w1.weight", Dtype::kU8,
                             {c.expert_dim, c.latent / 2});
      const auto* us = check(p + "w1.weight_scale", Dtype::kU8,
                             {c.expert_dim, c.latent / 32});
      const auto* down = check(p + "w2.weight", Dtype::kU8,
                               {c.latent, c.expert_dim / 2});
      const auto* ds = check(p + "w2.weight_scale", Dtype::kU8,
                             {c.latent, c.expert_dim / 32});
      table.push_back({static_cast<const std::uint8_t*>(up),
                       static_cast<const std::uint8_t*>(us),
                       static_cast<const std::uint8_t*>(down),
                       static_cast<const std::uint8_t*>(ds)});
    }
    auto& g = GpuFor(mtp_device);
    expert_table = g.Alloc(table.size() * sizeof(gpu::ExpertPtrs));
    g.Upload(expert_table, Bytes(table.data(), expert_table.size));
  }
  Gpu& GpuFor(Device d) const {
    auto* p = gpu[DeviceIndex(d)].get();
    Require(p != nullptr, "MTP device runtime not loaded");
    return *p;
  }
  void* W(const std::string& name, Device d) const {
    const auto& t = resident->At(name);
    Require(t.device == d, "MTP cross-device tensor: " + name);
    return t.ptr;
  }
};

struct MtpSession::Impl {
  std::shared_ptr<MtpModel> parent;
  MtpModel::Impl& model;
  Buffer kv, index;
  Buffer residual, x, shortcut, update, hnorm, embed, concat, hidden_in,
      final_hidden;
  Buffer quant, q, k, v, mix, hidden, latent, route_logits, route_ids,
      route_weights, expert_result, routed, ik, iq, iw, scores, sorted, ids,
      sorted_ids, attn_scores, sort_work;
  Buffer logits, lm_input, embed_remote, argmax_scores, argmax_ids, argmax_token;
  Buffer b_embed, b_hnorm, b_concat, b_residual, b_x, b_k, b_v,
      b_ik, b_quant, b_xbf16, batch_embed_remote, gemv_ws, lm_gemv_ws;
  std::size_t batch_cap{};
  std::vector<float> embed_host, hidden_host, logits_host, batch_embed_host;

  explicit Impl(std::shared_ptr<MtpModel> p)
      : parent(std::move(p)), model(*parent->impl_) {
    const auto& c = model.c;
    auto& g = model.GpuFor(model.mtp_device);
    auto floats = [&](std::size_t n) { return g.Alloc(n * sizeof(float)); };
    auto ints = [&](std::size_t n) { return g.Alloc(n * sizeof(int)); };
    const auto dim = c.dim;
    const auto qdim = c.heads * c.head_dim;
    const auto kvdim = c.kv_heads * c.head_dim;
    const auto context = model.options.context;
    kv = g.Alloc(context * kKvRow);
    index = g.Alloc(context * kIndexRow);
    residual = floats(dim);
    x = floats(dim);
    shortcut = floats(dim);
    update = floats(dim);
    hnorm = floats(dim);
    embed = floats(dim);
    concat = floats(2 * dim);
    hidden_in = floats(dim);
    final_hidden = floats(dim);
    const auto quant_width =
        std::max<std::size_t>(2 * dim, c.expert_dim * c.active_experts);
    quant = floats(quant_width);
    q = floats(qdim);
    k = floats(kvdim);
    v = floats(kvdim);
    mix = floats(qdim);
    hidden = floats(c.expert_dim * c.active_experts);
    latent = floats(c.latent);
    route_logits = floats(c.experts);
    route_ids = ints(c.active_experts);
    route_weights = floats(c.active_experts);
    expert_result = floats(c.active_experts * c.latent);
    routed = floats(dim);
    ik = floats(dim);
    iq = floats(c.index_heads * c.index_dim);
    iw = floats(c.index_heads);
    scores = floats(context);
    sorted = floats(context);
    ids = ints(context);
    sorted_ids = ints(context);
    attn_scores = floats(c.heads * c.topk);
    if (context > c.topk) {
      const auto bytes = std::max<std::size_t>(1, g.SortBytes(context));
      sort_work = g.Alloc(bytes);
    }
    if (model.lm_device == model.mtp_device) {
      logits = g.Alloc(model.lm_rows * sizeof(float));
    } else {
      auto& lg = model.GpuFor(model.lm_device);
      logits = lg.Alloc(model.lm_rows * sizeof(float));
      lm_input = lg.Alloc(dim * sizeof(float));
    }
    std::size_t gemv_ws_bytes = 0;
    const bool tn_enabled = model.options.mxfp8_rounding &&
        model.options.dense_weights_prepacked && g.DenseWeightTransposed();
    if (tn_enabled)
      for (const std::size_t rows : {c.dim, c.expert_dim, c.latent, c.experts,
          c.heads * c.head_dim, c.kv_heads * c.head_dim,
          c.index_heads * c.index_dim, c.index_dim, c.index_heads})
        gemv_ws_bytes = std::max(gemv_ws_bytes,
            std::max(gpu::GemvTransposedWorkspaceBytes(std::int64_t(rows)),
                     gpu::GemvTransposedBatchWorkspaceBytes(std::int64_t(rows), 8)));
    gemv_ws = g.Alloc(std::max<std::size_t>(4, gemv_ws_bytes));
    {
      auto& lg = model.GpuFor(model.lm_device);
      const bool lm_tn = model.options.mxfp8_rounding &&
          model.options.dense_weights_prepacked && lg.DenseWeightTransposed();
      const auto lm_bytes = lm_tn ? gpu::GemvTransposedWorkspaceBytes(
          std::int64_t(model.lm_rows)) : 0;
      lm_gemv_ws = lg.Alloc(std::max<std::size_t>(4, lm_bytes));
    }
    {
      auto& lg = model.GpuFor(model.lm_device);
      argmax_scores = lg.Alloc(gpu::kArgmaxMaxBlocks*sizeof(float));
      argmax_ids = lg.Alloc(gpu::kArgmaxMaxBlocks*sizeof(int));
      argmax_token = lg.Alloc(sizeof(std::uint32_t));
    }
    if (model.embed_device == model.mtp_device) {
      embed_remote = {nullptr, 0};
    } else {
      embed_remote = model.GpuFor(model.embed_device).Alloc(dim * sizeof(float));
    }
    embed_host.resize(dim);
    hidden_host.resize(dim);
    logits_host.resize(model.lm_rows);
    Reset();
  }
  Buffer& S(const Buffer& b) { return const_cast<Buffer&>(b); }
  void Quant(void* input, void* output, std::size_t count, int group = 32,
             float floor = 0.f) {
    model.GpuFor(model.mtp_device)
        .Run(Op::kQuantRound, {input, output},
             {std::int64_t(count), group}, {floor});
  }
  void Gemv(const std::string& matrix, void* input, void* output) {
    auto& g = model.GpuFor(model.mtp_device);
    const auto& t = model.resident->At(matrix + ".weight");
    const auto* scales = model.resident->Find(matrix + ".qscale_weight");
    void* scale_ptr = nullptr;
    if (scales != nullptr && model.options.mxfp8_rounding) {
      Quant(input, quant.ptr(), t.shape[1]);
      input = quant.ptr();
      scale_ptr = model.options.dense_weights_prepacked ? nullptr : scales->ptr;
    }
    const bool tn = model.options.mxfp8_rounding &&
        model.options.dense_weights_prepacked &&
        DenseGemmWeightName(matrix + ".weight") && g.DenseWeightTransposed();
    if (tn) {
      Require(gpu::GemvTransposedWorkspaceBytes(std::int64_t(t.shape[0])) <=
                  gemv_ws.size,
              "MTP gemv workspace overflow");
      g.Run(Op::kGemvTn, {t.ptr, input, output, gemv_ws.ptr()},
            {std::int64_t(t.shape[0]), std::int64_t(t.shape[1])});
    } else {
      g.Run(Op::kGemv, {t.ptr, input, output, scale_ptr},
            {std::int64_t(t.shape[0]), std::int64_t(t.shape[1])});
    }
  }
  void Norm(void* input, void* output, const std::string& prefix,
            std::size_t width, bool layer_norm = false, float eps = 0.f) {
    auto& g = model.GpuFor(model.mtp_device);
    g.Run(Op::kNorm,
          {input, output, model.W(prefix + ".weight", model.mtp_device),
           layer_norm ? model.W(prefix + ".bias", model.mtp_device) : nullptr},
          {std::int64_t(width), 1, layer_norm ? 1 : 0},
          {eps ? eps : float(model.c.norm_eps)});
  }
  void NormBatch(void* input, void* output, const std::string& prefix,
                 std::size_t width, std::size_t batch, bool layer_norm = false,
                 float eps = 0.f) {
    auto& g = model.GpuFor(model.mtp_device);
    g.Run(Op::kNorm,
          {input, output, model.W(prefix + ".weight", model.mtp_device),
           layer_norm ? model.W(prefix + ".bias", model.mtp_device) : nullptr},
          {std::int64_t(width), std::int64_t(batch), layer_norm ? 1 : 0, 1},
          {eps ? eps : float(model.c.norm_eps)});
  }
  void EnsureBatch(std::size_t batch) {
    if (batch <= batch_cap) return;
    const auto& c = model.c;
    auto& g = model.GpuFor(model.mtp_device);
    auto floats = [&](std::size_t n) { return g.Alloc(n * sizeof(float)); };
    const auto dim = c.dim;
    const auto kvdim = c.kv_heads * c.head_dim;
    const auto max_cols = 2 * dim;
    b_embed = floats(batch * dim);
    b_hnorm = floats(batch * dim);
    b_concat = floats(batch * 2 * dim);
    b_residual = floats(batch * dim);
    b_x = floats(batch * dim);
    b_k = floats(batch * kvdim);
    b_v = floats(batch * kvdim);
    b_ik = floats(batch * c.index_dim);
    b_quant = floats(batch * max_cols);
    b_xbf16 = g.Alloc(batch * max_cols * sizeof(std::uint16_t));
    if (model.embed_device != model.mtp_device) {
      auto& eg = model.GpuFor(model.embed_device);
      batch_embed_remote = eg.Alloc(batch * dim * sizeof(float));
      batch_embed_host.resize(batch * dim);
    }
    batch_cap = batch;
  }
  void GemmBatch(const std::string& matrix, void* input, void* output,
                 std::size_t batch) {
    auto& g = model.GpuFor(model.mtp_device);
    const auto& t = model.resident->At(matrix + ".weight");
    Require(t.device == model.mtp_device && t.type == Dtype::kBF16 &&
                t.shape.size() == 2,
            "invalid MTP matrix: " + matrix);
    const auto rows = t.shape[0];
    const auto cols = t.shape[1];
    const auto* scales = model.resident->Find(matrix + ".qscale_weight");
    Require(batch * cols <= b_xbf16.size / sizeof(std::uint16_t),
            "MTP batch bf16 scratch overflow");
    const bool tn = model.options.mxfp8_rounding &&
        model.options.dense_weights_prepacked &&
        DenseGemmWeightName(matrix + ".weight") && g.DenseWeightTransposed();
    if (scales != nullptr && model.options.mxfp8_rounding) {
      Require(scales->device == model.mtp_device &&
                  scales->type == Dtype::kF32 && cols % 32 == 0 &&
                  scales->shape.size() == 2 && scales->shape[0] == rows &&
                  scales->shape[1] == cols / 32,
              "invalid MTP scale: " + matrix);
      Require(batch * cols <= b_quant.size / sizeof(float),
              "MTP batch quant scratch overflow");
      if (!model.options.dense_weights_prepacked) {
        Quant(input, b_quant.ptr(), batch * cols);
        g.Run(Op::kGemm,
              {t.ptr, b_quant.ptr(), output, scales->ptr},
              {std::int64_t(rows), std::int64_t(cols), std::int64_t(batch)});
        return;
      }
    }
    if (model.mtp_device == Device::kRocm && batch <= 8) {
      if (scales != nullptr && model.options.mxfp8_rounding) {
        Quant(input, b_quant.ptr(), batch * cols);
        input = b_quant.ptr();
      }
      if (tn) {
        Require(gpu::GemvTransposedBatchWorkspaceBytes(
                    std::int64_t(rows), int(batch)) <= gemv_ws.size,
                "MTP gemv batch workspace overflow");
        g.Run(Op::kGemvTnBatch, {t.ptr, input, output, gemv_ws.ptr()},
              {std::int64_t(rows), std::int64_t(cols),
               std::int64_t(batch)});
      } else {
        g.Run(Op::kGemvBatch, {t.ptr, input, output, nullptr},
              {std::int64_t(rows), std::int64_t(cols),
               std::int64_t(batch)});
      }
      return;
    }
    Require(batch * cols <= b_xbf16.size / sizeof(std::uint16_t),
            "MTP batch bf16 scratch overflow");
    if (scales != nullptr && model.options.mxfp8_rounding) {
      g.Run(Op::kQuantCastBf16, {input, b_xbf16.ptr()},
            {std::int64_t(batch * cols)});
    } else {
      g.Run(Op::kCastBf16, {input, b_xbf16.ptr()},
            {std::int64_t(batch * cols)});
    }
    g.Run(tn ? Op::kGemmTn : Op::kGemm,
          {t.ptr, b_xbf16.ptr(), output, nullptr},
          {std::int64_t(rows), std::int64_t(cols), std::int64_t(batch)});
  }
  void SparseMqa(std::size_t position, bool cache_only = false) {
    auto& g = model.GpuFor(model.mtp_device);
    const auto& c = model.c;
    const auto a = std::string("mtp_layers.0.attention.");
    const auto ix = a + "indexer.";
    const auto len = position + 1;
    const auto selected = std::min<std::size_t>(len, c.topk);
    if (!cache_only) Gemv(a + "wq", x.ptr(), q.ptr());
    Gemv(a + "wk", x.ptr(), k.ptr());
    Gemv(a + "wv", x.ptr(), v.ptr());
    g.Run(Op::kCacheWrite, {k.ptr(), v.ptr(), kv.ptr()},
          {std::int64_t(c.head_dim), 2, kKvRow, std::int64_t(position)});
    if (!cache_only) {
      Norm(x.ptr(), ik.ptr(), ix + "q_input_norm", c.dim, true, 1e-6f);
      Gemv(ix + "wq_b", ik.ptr(), iq.ptr());
    }
    Gemv(ix + "wk", x.ptr(), ik.ptr());
    if (!cache_only) Gemv(ix + "weights_proj", x.ptr(), iw.ptr());
    Norm(ik.ptr(), ik.ptr(), ix + "k_norm", c.index_dim, true, 1e-6f);
    if (!cache_only)
      Quant(iq.ptr(), iq.ptr(), c.index_heads * c.index_dim, 128, 1e-10f);
    g.Run(Op::kCacheWrite, {ik.ptr(), nullptr, index.ptr()},
          {std::int64_t(c.index_dim), 1, kIndexRow, std::int64_t(position)},
          {1e-10f});
    if (cache_only) return;
    g.Run(Op::kIndexScore,
          {iq.ptr(), iw.ptr(), index.ptr(), scores.ptr(), ids.ptr()},
          {std::int64_t(c.index_heads), std::int64_t(c.index_dim), kIndexRow,
           std::int64_t(len)});
    const Buffer* indices = &ids;
    if (len > c.topk) {
      g.Sort(len, sort_work, scores, sorted, ids, sorted_ids);
      indices = &sorted_ids;
    }
    g.Run(Op::kAttentionScore,
          {q.ptr(), kv.ptr(), indices->ptr(), attn_scores.ptr()},
          {std::int64_t(c.head_dim), std::int64_t(selected), kKvRow,
           std::int64_t(c.heads)});
    g.Run(Op::kSoftmax, {attn_scores.ptr()},
          {std::int64_t(selected), std::int64_t(c.heads)});
    g.Run(Op::kAttentionValue,
          {attn_scores.ptr(), kv.ptr(), indices->ptr(), mix.ptr()},
          {std::int64_t(c.head_dim), std::int64_t(selected), kKvRow,
           std::int64_t(c.heads)});
    Gemv(a + "wo", mix.ptr(), update.ptr());
  }
  void WriteCacheBatch(std::size_t first_position, std::size_t batch) {
    auto& g = model.GpuFor(model.mtp_device);
    const auto& c = model.c;
    const auto a = std::string("mtp_layers.0.attention.");
    const auto ix = a + "indexer.";
    GemmBatch(a + "wk", b_x.ptr(), b_k.ptr(), batch);
    GemmBatch(a + "wv", b_x.ptr(), b_v.ptr(), batch);
    GemmBatch(ix + "wk", b_x.ptr(), b_ik.ptr(), batch);
    NormBatch(b_ik.ptr(), b_ik.ptr(), ix + "k_norm", c.index_dim, batch,
              true, 1e-6f);
    g.Run(Op::kCacheWrite, {b_k.ptr(), b_v.ptr(), kv.ptr()},
          {std::int64_t(c.head_dim), 2, kKvRow, 0, std::int64_t(batch),
           std::int64_t(first_position)});
    g.Run(Op::kCacheWrite, {b_ik.ptr(), nullptr, index.ptr()},
          {std::int64_t(c.index_dim), 1, kIndexRow, 0, std::int64_t(batch),
           std::int64_t(first_position)}, {1e-10f});
  }
  void PrefillBatch(std::span<const float> target_hidden_batch,
                    std::span<const std::uint32_t> shifted_tokens,
                    std::size_t first_position, std::size_t batch) {
    const auto& c = model.c;
    if (const char* error = CheckMtpPrefillBatchArgs(
            target_hidden_batch, shifted_tokens, first_position, batch, c.dim,
            model.options.context, model.embed_rows)) {
      Fail(error);
    }
    EnsureBatch(batch);
    auto& g = model.GpuFor(model.mtp_device);
    const auto dim = c.dim;
    const auto hidden_bytes = batch * dim * sizeof(float);
    g.Upload(b_residual,
             Bytes(target_hidden_batch.data(), hidden_bytes));
    NormBatch(b_residual.ptr(), b_hnorm.ptr(), "mtp_norm_h", dim, batch);
    if (model.embed_device == model.mtp_device) {
      for (std::size_t t = 0; t < batch; ++t) {
        g.Run(Op::kEmbed,
              {model.shared.embedding->ptr,
               b_embed.offset(t * dim * sizeof(float))},
              {std::int64_t(dim), 1, std::int64_t(shifted_tokens[t])});
      }
    } else {
      auto& eg = model.GpuFor(model.embed_device);
      for (std::size_t t = 0; t < batch; ++t) {
        eg.Run(Op::kEmbed,
               {model.shared.embedding->ptr,
                batch_embed_remote.offset(t * dim * sizeof(float))},
               {std::int64_t(dim), 1, std::int64_t(shifted_tokens[t])});
      }
      eg.Download(batch_embed_remote,
                  MutableBytes(batch_embed_host.data(), hidden_bytes));
      g.Upload(b_embed,
               Bytes(batch_embed_host.data(), hidden_bytes));
    }
    NormBatch(b_embed.ptr(), b_embed.ptr(), "mtp_norm_e", dim, batch);
    g.Zero(b_concat);
    for (std::size_t t = 0; t < batch; ++t) {
      g.Run(Op::kAdd,
            {b_concat.offset(t * 2 * dim * sizeof(float)),
             b_embed.offset(t * dim * sizeof(float))},
            {std::int64_t(dim)});
      g.Run(Op::kAdd,
            {b_concat.offset((t * 2 * dim + dim) * sizeof(float)),
             b_hnorm.offset(t * dim * sizeof(float))},
            {std::int64_t(dim)});
    }
    GemmBatch("mtp_linear", b_concat.ptr(), b_residual.ptr(), batch);
    const auto b = std::string("mtp_layers.0.");
    NormBatch(b_residual.ptr(), b_x.ptr(), b + "attention_norm", dim, batch);
    WriteCacheBatch(first_position, batch);
  }
  MtpStepResult StepDevice(const float* hidden_ptr, std::uint32_t token,
                           std::size_t position, bool want_logits,
                           bool want_hidden, bool compute_token = true) {
    auto& g = model.GpuFor(model.mtp_device);
    const auto& c = model.c;
    Require(position < model.options.context, "MTP position outside context");
    Require(token < model.embed_rows, "MTP token outside embedding table");
    if (model.embed_device == model.mtp_device) {
      g.Run(Op::kEmbed, {model.shared.embedding->ptr, embed.ptr()},
            {std::int64_t(c.dim), 1, std::int64_t(token)});
    } else {
      auto& eg = model.GpuFor(model.embed_device);
      eg.Run(Op::kEmbed, {model.shared.embedding->ptr, embed_remote.ptr()},
             {std::int64_t(c.dim), 1, std::int64_t(token)});
      eg.Download(embed_remote, MutableBytes(embed_host.data(),
                                             embed_host.size() * sizeof(float)));
      g.Upload(embed, Bytes(embed_host.data(), embed_host.size() * sizeof(float)));
    }
    Norm(embed.ptr(), embed.ptr(), "mtp_norm_e", c.dim);
    Norm(const_cast<float*>(hidden_ptr), hnorm.ptr(), "mtp_norm_h", c.dim);
    g.Zero(concat);
    g.Run(Op::kAdd, {concat.ptr(), embed.ptr()}, {std::int64_t(c.dim)});
    g.Run(Op::kAdd, {concat.offset(c.dim * sizeof(float)), hnorm.ptr()},
          {std::int64_t(c.dim)});
    Gemv("mtp_linear", concat.ptr(), residual.ptr());
    const std::string b = "mtp_layers.0.";
    const bool cache_only = !compute_token && !want_hidden;
    if (!cache_only)
      Norm(residual.ptr(), shortcut.ptr(), b + "shortcut_moe_pre_norm", c.dim);
    Norm(residual.ptr(), x.ptr(), b + "attention_norm", c.dim);
    SparseMqa(position, cache_only);
    if (cache_only) return {};
    g.Run(Op::kAdd, {residual.ptr(), update.ptr()}, {std::int64_t(c.dim)});
    Norm(residual.ptr(), x.ptr(), b + "ffn_norm", c.dim);
    Gemv(b + "gate", shortcut.ptr(), route_logits.ptr());
    g.Run(Op::kRoute,
          {route_logits.ptr(), model.W(b + "router_biases", model.mtp_device),
           route_ids.ptr(), route_weights.ptr()},
          {std::int64_t(c.experts), std::int64_t(c.active_experts)},
          {float(c.routed_scale)});
    Gemv(b + "routed_expert_down_proj", shortcut.ptr(), latent.ptr());
    void* latent_ptr = latent.ptr();
    if (model.options.mxfp8_rounding) {
      Quant(latent.ptr(), quant.ptr(), c.latent);
      latent_ptr = quant.ptr();
    }
    g.Run(Op::kExpertUp,
          {model.expert_table.ptr(), route_ids.ptr(), latent_ptr, hidden.ptr()},
          {std::int64_t(c.expert_dim), std::int64_t(c.latent),
           std::int64_t(c.active_experts)},
          {float(c.relu_clamp)});
    if (model.options.mxfp8_rounding) {
      Quant(hidden.ptr(), hidden.ptr(), c.expert_dim * c.active_experts);
    }
    g.Run(Op::kExpertDown,
          {model.expert_table.ptr(), route_ids.ptr(), hidden.ptr(),
           expert_result.ptr()},
          {std::int64_t(c.latent), std::int64_t(c.expert_dim),
           std::int64_t(c.active_experts)});
    g.Run(Op::kExpertReduce,
          {expert_result.ptr(), route_weights.ptr(), latent.ptr()},
          {std::int64_t(c.latent), std::int64_t(c.active_experts)});
    Norm(latent.ptr(), latent.ptr(), b + "routed_expert_norm", c.latent);
    Gemv(b + "routed_expert_up_proj", latent.ptr(), routed.ptr());
    Gemv(b + "shared_experts.w1", x.ptr(), hidden.ptr());
    g.Run(Op::kRelu2, {hidden.ptr()}, {std::int64_t(c.expert_dim)},
          {float(c.relu_clamp)});
    Gemv(b + "shared_experts.w2", hidden.ptr(), update.ptr());
    g.Run(Op::kAdd, {update.ptr(), routed.ptr()}, {std::int64_t(c.dim)});
    g.Run(Op::kAdd, {residual.ptr(), update.ptr()}, {std::int64_t(c.dim)});
    Norm(residual.ptr(), final_hidden.ptr(), "mtp_norm", c.dim);
    MtpStepResult result;
    if (compute_token) {
      if (model.lm_device == model.mtp_device) {
        const bool tn = model.options.mxfp8_rounding &&
            model.options.dense_weights_prepacked && g.DenseWeightTransposed();
        if (tn)
          g.Run(Op::kGemvTn,
                {model.shared.lm_head->ptr, final_hidden.ptr(), logits.ptr(),
                 lm_gemv_ws.ptr()},
                {std::int64_t(model.lm_rows), std::int64_t(c.dim)});
        else
          g.Run(Op::kGemv,
                {model.shared.lm_head->ptr, final_hidden.ptr(), logits.ptr(),
                 nullptr},
                {std::int64_t(model.lm_rows), std::int64_t(c.dim)});
      } else {
        g.Download(final_hidden, MutableBytes(hidden_host.data(),
                                              hidden_host.size() * sizeof(float)));
        auto& lg = model.GpuFor(model.lm_device);
        lg.Upload(lm_input, Bytes(hidden_host.data(),
                                  hidden_host.size() * sizeof(float)));
        const bool tn = model.options.mxfp8_rounding &&
            model.options.dense_weights_prepacked && lg.DenseWeightTransposed();
        if (tn)
          lg.Run(Op::kGemvTn,
                 {model.shared.lm_head->ptr, lm_input.ptr(), logits.ptr(),
                  lm_gemv_ws.ptr()},
                 {std::int64_t(model.lm_rows), std::int64_t(c.dim)});
        else
          lg.Run(Op::kGemv,
                 {model.shared.lm_head->ptr, lm_input.ptr(), logits.ptr(),
                  nullptr},
                 {std::int64_t(model.lm_rows), std::int64_t(c.dim)});
      }
      const auto& lg = model.GpuFor(model.lm_device);
      std::uint32_t best_id = 0;
      if (want_logits) {
        lg.Download(logits, MutableBytes(logits_host.data(),
                                         logits_host.size() * sizeof(float)));
        float best = -std::numeric_limits<float>::infinity();
        for (std::size_t i=0;i<logits_host.size();++i) {
          const float v=logits_host[i];
          if(v>best) {best=v;best_id=static_cast<std::uint32_t>(i);}
        }
      } else {
        lg.Run(Op::kArgmax,{logits.ptr(),argmax_scores.ptr(),argmax_ids.ptr(),
                           argmax_token.ptr()},{std::int64_t(model.lm_rows)});
        lg.Download(argmax_token,MutableBytes(&best_id,sizeof(best_id)));
      }
      Require(best_id < model.embed_rows,
              "MTP draft token outside embedding table");
      result.token = best_id;
      if (want_logits) result.logits = logits_host;
    }
    if (want_hidden) {
      g.Download(final_hidden,
                 MutableBytes(hidden_host.data(),
                              hidden_host.size() * sizeof(float)));
      result.hidden = hidden_host;
    }
    return result;
  }
  void Reset() {
    auto& g = model.GpuFor(model.mtp_device);
    g.Zero(kv);
    g.Zero(index);
    g.Sync();
  }
};

MtpModel::MtpModel(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
MtpModel::~MtpModel() = default;
std::shared_ptr<MtpModel> MtpModel::Open(const Config& config,
                                         const ResidentWeights& weights,
                                         MtpSharedWeights shared,
                                         const MtpOptions& options) {
  return std::shared_ptr<MtpModel>(
      new MtpModel(std::make_unique<Impl>(config, weights, shared, options)));
}
const Config& MtpModel::config() const { return impl_->c; }
Device MtpModel::device() const { return impl_->mtp_device; }
std::size_t MtpModel::context() const { return impl_->options.context; }
std::size_t MtpModel::depth() const { return impl_->c.mtp_depth; }
std::unique_ptr<MtpSession> MtpModel::NewSession() {
  std::scoped_lock lock(impl_->mutex);
  return std::unique_ptr<MtpSession>(
      new MtpSession(std::make_unique<MtpSession::Impl>(shared_from_this())));
}

MtpSession::MtpSession(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
MtpSession::~MtpSession() = default;
MtpStepResult MtpSession::Step(std::span<const float> target_hidden,
                               std::uint32_t next_token, std::size_t position,
                               bool return_logits, bool return_hidden,
                               bool compute_token) {
  Require(target_hidden.size() == impl_->model.c.dim,
          "MTP hidden state has wrong size");
  if (return_logits) compute_token = true;
  auto& g = impl_->model.GpuFor(impl_->model.mtp_device);
  g.Upload(impl_->hidden_in,
           Bytes(target_hidden.data(), target_hidden.size() * sizeof(float)));
  return impl_->StepDevice(static_cast<const float*>(impl_->hidden_in.ptr()),
                           next_token, position, return_logits, return_hidden,
                           compute_token);
}
std::vector<std::uint32_t> MtpSession::Draft(
    std::span<const float> target_hidden, std::uint32_t next_token,
    std::size_t first_position, std::size_t depth,
    std::vector<float>* last_logits) {
  if (depth == 0) depth = impl_->model.c.mtp_depth;
  Require(depth > 0 && depth <= impl_->model.c.mtp_depth,
          "MTP draft depth out of range");
  Require(target_hidden.size() == impl_->model.c.dim,
          "MTP hidden state has wrong size");
  auto& g = impl_->model.GpuFor(impl_->model.mtp_device);
  g.Upload(impl_->hidden_in,
           Bytes(target_hidden.data(), target_hidden.size() * sizeof(float)));
  const float* hidden_ptr = static_cast<const float*>(impl_->hidden_in.ptr());
  std::vector<std::uint32_t> tokens;
  tokens.reserve(depth);
  std::uint32_t token = next_token;
  for (std::size_t i = 0; i < depth; ++i) {
    const bool last = i + 1 == depth;
    auto result = impl_->StepDevice(hidden_ptr, token, first_position + i,
                                    last && last_logits != nullptr, false);
    tokens.push_back(result.token);
    if (last && last_logits != nullptr) *last_logits = std::move(result.logits);
    token = result.token;
    hidden_ptr = static_cast<const float*>(impl_->final_hidden.ptr());
  }
  return tokens;
}
void MtpSession::PrefillBatch(std::span<const float> target_hidden_batch,
                              std::span<const std::uint32_t> shifted_tokens,
                              std::size_t first_position,
                              std::size_t batch_rows) {
  impl_->PrefillBatch(target_hidden_batch, shifted_tokens, first_position,
                      batch_rows);
}
void MtpSession::Reset() { impl_->Reset(); }
std::size_t MtpSession::StateBytes() const {
  return impl_->kv.size + impl_->index.size;
}
void MtpSession::CaptureRow(std::size_t position,
                            std::span<std::uint8_t> output) const {
  Require(output.size() == kRowBytes, "invalid MTP row size");
  Require(position < impl_->model.options.context,
          "MTP row position outside context");
  auto& g = impl_->model.GpuFor(impl_->model.mtp_device);
  g.Sync();
  g.DownloadAt(impl_->kv, position * kKvRow, output.first(kKvRow));
  g.DownloadAt(impl_->index, position * kIndexRow, output.subspan(kKvRow));
  g.Sync();
}
void MtpSession::RestoreRow(std::size_t position,
                            std::span<const std::uint8_t> input) {
  Require(input.size() == kRowBytes, "invalid MTP row size");
  Require(position < impl_->model.options.context,
          "MTP row position outside context");
  auto& g = impl_->model.GpuFor(impl_->model.mtp_device);
  g.UploadAt(impl_->kv, position * kKvRow, input.first(kKvRow));
  g.UploadAt(impl_->index, position * kIndexRow, input.subspan(kKvRow));
  g.Sync();
}
void MtpSession::CaptureSnapshot(std::span<std::uint8_t> output) const {
  Require(output.size() == StateBytes(), "invalid MTP snapshot size");
  CaptureSnapshotPiece(0, output);
}
void MtpSession::CaptureSnapshotPiece(std::size_t offset, std::span<std::uint8_t> output) const {
  Require(offset <= StateBytes() && output.size() <= StateBytes()-offset,
          "invalid MTP snapshot piece");
  auto& g = impl_->model.GpuFor(impl_->model.mtp_device);
  g.Sync();
  if (offset < impl_->kv.size) {
    const auto n = std::min(output.size(), impl_->kv.size-offset);
    g.DownloadAt(impl_->kv, offset, output.first(n));
    output = output.subspan(n);
    offset += n;
  }
  if (!output.empty()) g.DownloadAt(impl_->index, offset-impl_->kv.size, output);
  g.Sync();
}
void MtpSession::RestoreSnapshot(std::span<const std::uint8_t> input) {
  Require(input.size() == StateBytes(), "invalid MTP snapshot size");
  RestoreSnapshotPiece(0, input);
}
void MtpSession::RestoreSnapshotPiece(std::size_t offset, std::span<const std::uint8_t> input) {
  Require(offset <= StateBytes() && input.size() <= StateBytes()-offset,
          "invalid MTP snapshot piece");
  auto& g = impl_->model.GpuFor(impl_->model.mtp_device);
  if (offset < impl_->kv.size) {
    const auto n = std::min(input.size(), impl_->kv.size-offset);
    g.UploadAt(impl_->kv, offset, input.first(n));
    input = input.subspan(n);
    offset += n;
  }
  if (!input.empty()) g.UploadAt(impl_->index, offset-impl_->kv.size, input);
  g.Sync();
}
}  // namespace nemochonk
