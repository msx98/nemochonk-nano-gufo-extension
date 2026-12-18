#include "../../src/mtp.hpp"
#include "../../src/device_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <dlfcn.h>

namespace {
std::uint16_t ToBf16(float value) {
  std::uint32_t bits{};
  std::memcpy(&bits, &value, sizeof(bits));
  const std::uint32_t lsb = (bits >> 16) & 1;
  bits += 0x7fffu + lsb;
  return static_cast<std::uint16_t>(bits >> 16);
}
struct Lcg {
  std::uint64_t state{0x123456789abcdef0ull};
  std::uint32_t Next() {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<std::uint32_t>(state >> 32);
  }
  float Signed(float scale) {
    return (float(Next() >> 8) / 16777216.0f - 0.5f) * scale;
  }
};
bool AllFinite(const std::vector<float>& values) {
  return std::all_of(values.begin(), values.end(),
                     [](float v) { return std::isfinite(v); });
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: mtp_test CHECKPOINT KERNEL_DIR [--rocm-mib N] "
                 "[--cuda-mib N] [--context N] [--depth N] [--embed-rows N] "
                 "[--lm-rows N]\n";
    return 2;
  }
  try {
    std::uint64_t rocm_mib = 0, cuda_mib = 4096;
    std::size_t context = 32, depth = 3, embed_rows = 64, lm_rows = 128;
    for (int i = 3; i < argc; ++i) {
      const std::string flag = argv[i];
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + flag);
      const std::string value = argv[++i];
      if (flag == "--rocm-mib") rocm_mib = std::stoull(value);
      else if (flag == "--cuda-mib") cuda_mib = std::stoull(value);
      else if (flag == "--context") context = std::stoull(value);
      else if (flag == "--depth") depth = std::stoull(value);
      else if (flag == "--embed-rows") embed_rows = std::stoull(value);
      else if (flag == "--lm-rows") lm_rows = std::stoull(value);
      else throw std::runtime_error("unknown flag " + flag);
    }
    nemochonk::Checkpoint checkpoint(argv[1]);
    const auto& config = checkpoint.config();
    nemochonk::PlacementOptions placement;
    placement.rocm_bytes = rocm_mib << 20;
    placement.cuda_bytes = cuda_mib << 20;
    placement.vision = false;
    placement.mtp = true;
    placement.mtp_only = true;
    const auto plan = nemochonk::PlanResident(checkpoint, placement);
    if (plan.arenas.size() != 1)
      throw std::runtime_error("expected one MTP arena");
    const auto device = plan.arenas[0].device;
    nemochonk::DeviceAllocator rocm, cuda;
    if (plan.rocm_bytes) {
      rocm = nemochonk::MakeRocmAllocator(0, nemochonk::RocmPlacement::kPinnedUma);
    }
    if (plan.cuda_bytes) cuda = nemochonk::MakeCudaAllocator(0);
    const nemochonk::DeviceAllocator empty;
    const auto load_start = std::chrono::steady_clock::now();
    nemochonk::ResidentWeights weights(
        checkpoint, plan, plan.rocm_bytes ? rocm : empty,
        plan.cuda_bytes ? cuda : empty, 32u << 20, true);
    const auto load_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - load_start)
                             .count();
    std::cout << "loaded MTP weights device="
              << (device == nemochonk::Device::kCuda ? "CUDA" : "ROCm")
              << " mib=" << (plan.rocm_bytes + plan.cuda_bytes) / 1048576.0
              << " tensors=" << plan.tensor_count << " ms=" << load_ms
              << std::endl;
    void* lib = dlopen((std::string(argv[2]) + "/libnemochonk_hip.so").c_str(), RTLD_NOW);
    if (!lib) throw std::runtime_error(std::string("dlopen failed: ") + dlerror());
    auto launch = reinterpret_cast<int(*)(int, int, const void*)>(dlsym(lib, "nc_launch"));
    auto sync = reinterpret_cast<int(*)(int)>(dlsym(lib, "nc_sync"));
    std::size_t prepacked = 0;
    for (const auto& [name, view] : checkpoint.tensors()) {
      if (name == "tok_embeddings.weight" || !name.ends_with(".weight")) continue;
      if (view.type != gufo::safetensors::Dtype::kBF16 || view.shape.size() != 2 ||
          view.shape[1] % 32 != 0) continue;
      const auto sname = name.substr(0, name.size() - 7) + ".qscale_weight";
      const auto* scales = weights.Find(sname);
      const auto* weight = weights.Find(name);
      if (scales == nullptr || weight == nullptr) continue;
      nemochonk::gpu::Call call{};
      call.p[0] = weight->ptr;
      call.p[1] = scales->ptr;
      call.n[0] = std::int64_t(weight->shape[0]);
      call.n[1] = std::int64_t(weight->shape[1]);
      if (launch(0, int(nemochonk::gpu::Op::kPrepackMxfp8Tn), &call) != 0)
        throw std::runtime_error("prepack tn failed: " + name);
      ++prepacked;
    }
    if (sync(0) != 0) throw std::runtime_error("prepack sync failed");
    std::cout << "prepacked transposed matrices=" << prepacked << std::endl;
    const auto& alloc = device == nemochonk::Device::kCuda ? cuda : rocm;
    Lcg rng;
    const auto make_table = [&](std::size_t rows, const char* label, bool transpose) {
      const auto bytes = rows * config.dim * sizeof(std::uint16_t);
      std::vector<std::uint16_t> host(rows * config.dim);
      for (auto& v : host) v = ToBf16(rng.Signed(0.2f));
      if (transpose) {
        std::vector<std::uint16_t> tr(host.size());
        for (std::size_t r = 0; r < rows; ++r)
          for (std::size_t c = 0; c < config.dim; ++c)
            tr[c * rows + r] = host[r * config.dim + c];
        host.swap(tr);
      }
      auto allocation = alloc.allocate(bytes);
      if (!allocation) throw std::runtime_error(std::string("alloc ") + label);
      alloc.upload(allocation.get(), 0,
                   {reinterpret_cast<const std::uint8_t*>(host.data()), bytes});
      nemochonk::DeviceTensor tensor{device, allocation.get(), bytes,
                                     gufo::safetensors::Dtype::kBF16,
                                     {rows, config.dim}};
      return std::make_pair(std::move(allocation), tensor);
    };
    auto embed_table = make_table(embed_rows, "embedding", false);
    auto lm_table = make_table(lm_rows, "lm_head", true);
    nemochonk::MtpSharedWeights shared{&embed_table.second, &lm_table.second};
    nemochonk::MtpOptions options;
    options.kernel_directory = argv[2];
    options.context = context;
    options.rocm_device = 0;
    options.cuda_device = 0;
    options.rocm_placement = nemochonk::RocmPlacement::kPinnedUma;
    options.mxfp8_rounding = true;
    options.dense_weights_prepacked = true;
    auto model = nemochonk::MtpModel::Open(config, weights, shared, options);
    auto session = model->NewSession();
    std::cout << "opened MTP model depth=" << model->depth()
              << " context=" << model->context()
              << " state_bytes=" << session->StateBytes() << std::endl;
    const auto make_hidden = [&](float shift) {
      std::vector<float> hidden(config.dim);
      for (std::size_t i = 0; i < hidden.size(); ++i) {
        hidden[i] = 0.25f * std::sin(0.013f * float(i) + shift) +
                    0.1f * std::cos(0.071f * float(i) - shift);
      }
      return hidden;
    };
    const auto hidden = make_hidden(0.3f);
    const std::uint32_t first_token = 5;
    const auto r0 = session->Step(hidden, first_token, 0, true, true);
    if (r0.logits.size() != lm_rows || r0.hidden.size() != config.dim ||
        !AllFinite(r0.logits) || !AllFinite(r0.hidden))
      throw std::runtime_error("invalid first step result");
    std::cout << "step0 token=" << r0.token << " logits[0..3]=";
    for (std::size_t i = 0; i < std::min<std::size_t>(4, r0.logits.size()); ++i)
      std::cout << (i ? "," : "") << r0.logits[i];
    std::cout << " hidden[0..2]=";
    for (std::size_t i = 0; i < 3; ++i)
      std::cout << (i ? "," : "") << r0.hidden[i];
    std::cout << std::endl;
    session->Reset();
    const auto again = session->Step(hidden, first_token, 0, true, true);
    if (again.token != r0.token || again.logits != r0.logits ||
        again.hidden != r0.hidden)
      throw std::runtime_error("MTP reset is not deterministic");
    session->Reset();
    std::vector<float> draft_logits;
    const auto draft =
        session->Draft(hidden, first_token, 0, depth, &draft_logits);
    if (draft.size() != depth || draft_logits.size() != lm_rows ||
        !AllFinite(draft_logits))
      throw std::runtime_error("invalid draft result");
    std::cout << "draft tokens:";
    for (auto t : draft) std::cout << " " << t;
    std::cout << std::endl;
    session->Reset();
    const auto s0 = session->Step(hidden, first_token, 0, true, true);
    const auto s1 = session->Step(s0.hidden, s0.token, 1, true, true);
    const auto s2 = session->Step(s1.hidden, s1.token, 2, true, true);
    if (draft[0] != s0.token || draft[1] != s1.token || draft[2] != s2.token)
      throw std::runtime_error("sequential draft tokens disagree");
    if (draft_logits != s2.logits)
      throw std::runtime_error("sequential draft logits disagree");
    std::cout << "sequential depth check passed" << std::endl;
    const auto overwrite =
        session->Step(hidden, first_token, 0, true, true);
    if (overwrite.logits != r0.logits)
      throw std::runtime_error("position 0 overwrite is not deterministic");
    const auto overwrite1 =
        session->Step(overwrite.hidden, overwrite.token, 1, true, true);
    if (overwrite1.logits != s1.logits)
      throw std::runtime_error("position 1 overwrite is not deterministic");
    const auto other = session->Step(hidden, first_token + 1, 0, true, true);
    if (other.logits == r0.logits)
      throw std::runtime_error("token change did not alter MTP logits");
    std::cout << "overwrite/rollback and token sensitivity checks passed"
              << std::endl;
    // The cache-only batch must preserve both already-written rows and
    // future draft logits relative to the scalar full-step implementation.
    if (context >= 7 && embed_rows >= 10) {
      session->Reset();
      auto batched = model->NewSession();
      const std::vector<std::uint32_t> ids{2,3,4,5,6};
      std::vector<float> rows;
      for (std::size_t i=0; i<ids.size(); ++i) {
        const auto h = make_hidden(float(i)*0.17f);
        rows.insert(rows.end(),h.begin(),h.end());
        session->Step(h,ids[i],i,false,false,true);
      }
      batched->PrefillBatch(std::span(rows).first(2*config.dim),
                            std::span(ids).first(2),0,2);
      batched->PrefillBatch(std::span(rows).subspan(2*config.dim),
                            std::span(ids).subspan(2),2,3);
      const auto next = make_hidden(0.95f);
      const auto expected = session->Step(next,7,5,true,true);
      const auto actual = batched->Step(next,7,5,true,true);
      double error=0, power=0;
      for (std::size_t i=0;i<expected.logits.size();++i) {
        const double d=expected.logits[i]-actual.logits[i];
        error+=d*d; power+=double(expected.logits[i])*expected.logits[i];
      }
      const double rel=std::sqrt(error/std::max(power,1e-20));
      std::cout<<"cache-only batch relative logits L2="<<rel<<std::endl;
      if (!AllFinite(actual.logits)||rel>0.02||actual.token!=expected.token)
        throw std::runtime_error("MTP cache-only batch continuation mismatch");
    }
    std::cout << "MTP TEST PASS" << std::endl;
  } catch (const std::exception& error) {
    std::cerr << "ERROR: " << error.what() << std::endl;
    return 1;
  }
  return 0;
}
