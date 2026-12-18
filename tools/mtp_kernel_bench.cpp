// Isolated microbenchmark for small-batch MTP verification kernels.
// Uses synthetic real-shape weights on one device; no checkpoint load.
#include "device_kernels.hpp"
#include "grouped_moe.hpp"

#if defined(MTP_HIP)
#include <hip/hip_runtime.h>
using RuntimeError = hipError_t;
constexpr RuntimeError kRuntimeSuccess = hipSuccess;
inline RuntimeError RuntimeMalloc(void** p, std::size_t n) { return hipMalloc(p, n); }
inline RuntimeError RuntimeFree(void* p) { return hipFree(p); }
inline RuntimeError RuntimeUpload(void* dst, const void* src, std::size_t n) {
  return hipMemcpy(dst, src, n, hipMemcpyHostToDevice);
}
inline RuntimeError RuntimeDownload(void* dst, const void* src, std::size_t n) {
  return hipMemcpy(dst, src, n, hipMemcpyDeviceToHost);
}
inline RuntimeError RuntimeMemset(void* dst, int v, std::size_t n) { return hipMemset(dst, v, n); }
inline RuntimeError RuntimeSetDevice(int ordinal) { return hipSetDevice(ordinal); }
inline RuntimeError RuntimeSynchronize() { return hipDeviceSynchronize(); }
inline RuntimeError EventCreate(hipEvent_t* e) { return hipEventCreate(e); }
inline RuntimeError EventRecord(hipEvent_t e) { return hipEventRecord(e, nullptr); }
inline RuntimeError EventElapsed(hipEvent_t a, hipEvent_t b, float* ms) { return hipEventElapsedTime(ms, a, b); }
inline RuntimeError EventDestroy(hipEvent_t e) { return hipEventDestroy(e); }
using RuntimeEvent = hipEvent_t;
inline const char* RuntimeErrorString(RuntimeError e) { return hipGetErrorString(e); }
#else
#include <cuda_runtime.h>
using RuntimeError = cudaError_t;
constexpr RuntimeError kRuntimeSuccess = cudaSuccess;
inline RuntimeError RuntimeMalloc(void** p, std::size_t n) { return cudaMalloc(p, n); }
inline RuntimeError RuntimeFree(void* p) { return cudaFree(p); }
inline RuntimeError RuntimeUpload(void* dst, const void* src, std::size_t n) {
  return cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice);
}
inline RuntimeError RuntimeDownload(void* dst, const void* src, std::size_t n) {
  return cudaMemcpy(dst, src, n, cudaMemcpyDeviceToHost);
}
inline RuntimeError RuntimeMemset(void* dst, int v, std::size_t n) { return cudaMemset(dst, v, n); }
inline RuntimeError RuntimeSetDevice(int ordinal) { return cudaSetDevice(ordinal); }
inline RuntimeError RuntimeSynchronize() { return cudaDeviceSynchronize(); }
inline RuntimeError EventCreate(cudaEvent_t* e) { return cudaEventCreate(e); }
inline RuntimeError EventRecord(cudaEvent_t e) { return cudaEventRecord(e, nullptr); }
inline RuntimeError EventElapsed(cudaEvent_t a, cudaEvent_t b, float* ms) { return cudaEventElapsedTime(ms, a, b); }
inline RuntimeError EventDestroy(cudaEvent_t e) { return cudaEventDestroy(e); }
using RuntimeEvent = cudaEvent_t;
inline const char* RuntimeErrorString(RuntimeError e) { return cudaGetErrorString(e); }
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using nemochonk::gpu::Call;
using nemochonk::gpu::ComputeGroupedMoeLayout;
using nemochonk::gpu::ExpertPtrs;
using nemochonk::gpu::GroupedMoeCall;
using nemochonk::gpu::Op;
extern "C" int nc_launch(int ordinal, int opcode, const Call* call);
extern "C" const char* nc_dense_backend();
extern "C" const char* nc_error(int status);

namespace {
void CheckRuntime(RuntimeError e, const char* what) {
  if (e != kRuntimeSuccess)
    throw std::runtime_error(std::string(what) + ": " + RuntimeErrorString(e));
}
void Run(Op op, std::initializer_list<void*> pointers,
         std::initializer_list<std::int64_t> dims = {},
         std::initializer_list<float> scalars = {}) {
  Call c{};
  std::copy(pointers.begin(), pointers.end(), c.p);
  std::copy(dims.begin(), dims.end(), c.n);
  std::copy(scalars.begin(), scalars.end(), c.f);
  const int st = nc_launch(0, int(op), &c);
  if (st != 0) throw std::runtime_error(std::string("launch failed: ") + nc_error(st));
}
struct DeviceBuffer {
  void* ptr{};
  std::size_t bytes{};
  explicit DeviceBuffer(std::size_t n) : bytes(n) {
    if (n == 0) throw std::runtime_error("zero device allocation");
    CheckRuntime(RuntimeMalloc(&ptr, n), "device malloc");
  }
  ~DeviceBuffer() { if (ptr != nullptr) (void)RuntimeFree(ptr); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  void Upload(const void* src, std::size_t n) {
    CheckRuntime(RuntimeUpload(ptr, src, n), "upload");
  }
  void Fill(int v) { CheckRuntime(RuntimeMemset(ptr, v, bytes), "memset"); }
};
template<class Fn>
float TimeMs(RuntimeEvent start, RuntimeEvent stop, Fn&& fn, int iterations) {
  fn();
  CheckRuntime(RuntimeSynchronize(), "warm sync");
  CheckRuntime(EventRecord(start), "event start");
  for (int i = 0; i < iterations; ++i) fn();
  CheckRuntime(EventRecord(stop), "event stop");
  CheckRuntime(RuntimeSynchronize(), "sync");
  float ms = 0.f;
  CheckRuntime(EventElapsed(start, stop, &ms), "elapsed");
  return ms / float(iterations);
}
std::uint16_t Bf16Bits(float x) {
  std::uint32_t bits{};
  std::memcpy(&bits, &x, 4);
  bits += 0x8000u + ((bits >> 16) & 1u);
  return static_cast<std::uint16_t>(bits >> 16);
}
struct DenseShape {
  const char* name;
  int rows, cols, batch, iterations;
};
void BenchDense(const DenseShape& shape, RuntimeEvent start, RuntimeEvent stop) {
  const int rows = shape.rows, cols = shape.cols, batch = shape.batch;
  const std::size_t weight_elems = std::size_t(rows) * cols;
  const std::size_t weight_bytes = weight_elems * 2;
  const std::size_t cold_bytes = std::size_t{256} << 20;
  const int copies = int(std::min<std::size_t>(std::size_t{1024},
      std::max<std::size_t>(1, (cold_bytes + weight_bytes - 1) / weight_bytes)));
  std::vector<std::uint16_t> weight(weight_elems, Bf16Bits(0.01f));
  for (std::size_t i = 0; i < weight.size(); i += 97) weight[i] = Bf16Bits(0.03f);
  std::vector<float> scales(std::size_t(rows) * (cols / 32), 1.f);
  DeviceBuffer dw(weight_bytes * copies), ds(scales.size() * 4);
  for (int c = 0; c < copies; ++c) {
    void* dst = static_cast<std::uint8_t*>(dw.ptr) + std::size_t(c) * weight_bytes;
    CheckRuntime(RuntimeUpload(dst, weight.data(), weight_bytes), "upload copy");
  }
  ds.Upload(scales.data(), scales.size() * 4);
  for (int c = 0; c < copies; ++c) {
    void* copy_ptr = static_cast<std::uint8_t*>(dw.ptr) + std::size_t(c) * weight_bytes;
    Run(Op::kPrepackMxfp8, {copy_ptr, ds.ptr}, {rows, cols});
  }
  DeviceBuffer dx(std::size_t(batch) * cols * 4);
  DeviceBuffer dq(std::size_t(batch) * cols * 4);
  DeviceBuffer dxb(std::size_t(batch) * cols * 2);
  DeviceBuffer dy(std::size_t(batch) * rows * 4);
  dx.Fill(0);
  const int iterations = std::max(shape.iterations, copies * 2);
  auto ptr_at = [&](int i) {
    return static_cast<std::uint8_t*>(dw.ptr) + std::size_t(i % copies) * weight_bytes;
  };
  const float gather_ms = TimeMs(start, stop, [&] {
    Run(Op::kQuantRound, {dx.ptr, dq.ptr}, {std::int64_t(batch) * cols, 32}, {0.f});
  }, iterations);
  const float cast_ms = TimeMs(start, stop, [&] {
    Run(Op::kCastBf16, {dq.ptr, dxb.ptr}, {std::int64_t(batch) * cols});
  }, iterations);
  int cursor = 0;
  const float gemm_ms = TimeMs(start, stop, [&] {
    Run(Op::kGemm, {ptr_at(cursor++), dxb.ptr, dy.ptr, nullptr},
        {rows, cols, batch});
  }, iterations);
  cursor = 0;
  const float gemv_ms = TimeMs(start, stop, [&] {
    Run(Op::kGemv, {ptr_at(cursor++), dq.ptr, dy.ptr, nullptr}, {rows, cols});
  }, iterations);
  cursor = 0;
  const float full_ms = TimeMs(start, stop, [&] {
    Run(Op::kQuantRound, {dx.ptr, dq.ptr}, {std::int64_t(batch) * cols, 32}, {0.f});
    Run(Op::kCastBf16, {dq.ptr, dxb.ptr}, {std::int64_t(batch) * cols});
    Run(Op::kGemm, {ptr_at(cursor++), dxb.ptr, dy.ptr, nullptr},
        {rows, cols, batch});
  }, iterations);
  cursor = 0;
  const float batch_ms = TimeMs(start, stop, [&] {
    Run(Op::kGemvBatch, {ptr_at(cursor++), dq.ptr, dy.ptr, nullptr},
        {rows, cols, batch});
  }, iterations);
  std::printf("dense name=%-18s rows=%-6d cols=%-5d B=%d copies=%d quant_ms=%.4f cast_ms=%.4f "
              "gemm_ms=%.4f full_ms=%.4f gemv1_ms=%.4f gemv4x_ms=%.4f gemvbatch_ms=%.4f\n",
              shape.name, rows, cols, batch, copies, gather_ms, cast_ms, gemm_ms,
              full_ms, gemv_ms, 4.f * gemv_ms, batch_ms);
  std::fflush(stdout);
}
struct MoeWeights {
  DeviceBuffer up, up_scale, down, down_scale, table;
  MoeWeights(int experts, int latent, int expert_dim)
      : up(std::size_t(experts) * expert_dim * (latent / 2)),
        up_scale(std::size_t(experts) * expert_dim * (latent / 32)),
        down(std::size_t(experts) * latent * (expert_dim / 2)),
        down_scale(std::size_t(experts) * latent * (expert_dim / 32)),
        table(std::size_t(experts) * sizeof(ExpertPtrs)) {
    up.Fill(0x11);
    up_scale.Fill(127);
    down.Fill(0x11);
    down_scale.Fill(127);
    std::vector<ExpertPtrs> host(experts);
    const std::size_t up_row = std::size_t(expert_dim) * (latent / 2);
    const std::size_t up_srow = std::size_t(expert_dim) * (latent / 32);
    const std::size_t down_row = std::size_t(latent) * (expert_dim / 2);
    const std::size_t down_srow = std::size_t(latent) * (expert_dim / 32);
    for (int e = 0; e < experts; ++e) {
      host[e].up = static_cast<const std::uint8_t*>(up.ptr) + std::size_t(e) * up_row;
      host[e].up_scale = static_cast<const std::uint8_t*>(up_scale.ptr) + std::size_t(e) * up_srow;
      host[e].down = static_cast<const std::uint8_t*>(down.ptr) + std::size_t(e) * down_row;
      host[e].down_scale = static_cast<const std::uint8_t*>(down_scale.ptr) + std::size_t(e) * down_srow;
    }
    table.Upload(host.data(), host.size() * sizeof(ExpertPtrs));
  }
};
void BenchMoe(int B, RuntimeEvent start, RuntimeEvent stop, const MoeWeights& w,
              bool skip_grouped) {
  constexpr int kExperts = 512, kTopk = 10, kLatent = 768, kDim = 4096;
  std::mt19937 rng(1234 + B);
  std::vector<int> ids(std::size_t(B) * kTopk);
  std::vector<float> route_w(std::size_t(B) * kTopk, 0.1f);
  std::vector<float> latent(std::size_t(B) * kLatent, 0.01f);
  std::vector<int> perm(kExperts);
  for (int i = 0; i < kExperts; ++i) perm[i] = i;
  for (int t = 0; t < B; ++t) {
    std::shuffle(perm.begin(), perm.end(), rng);
    for (int k = 0; k < kTopk; ++k) ids[std::size_t(t) * kTopk + k] = perm[k] + (t * 13) % 512;
    for (int k = 0; k < kTopk; ++k) ids[std::size_t(t) * kTopk + k] %= kExperts;
  }
  DeviceBuffer dids(ids.size() * sizeof(int));
  DeviceBuffer dw(route_w.size() * 4);
  DeviceBuffer dlat(std::size_t(B) * kLatent * 4);
  DeviceBuffer dout(std::size_t(B) * kLatent * 4);
  DeviceBuffer dhidden(std::size_t(kDim) * kTopk * 4);
  DeviceBuffer dreduce(std::size_t(kTopk) * kLatent * 4);
  dids.Upload(ids.data(), ids.size() * sizeof(int));
  dw.Upload(route_w.data(), route_w.size() * 4);
  dlat.Upload(latent.data(), latent.size() * 4);
  const auto layout = ComputeGroupedMoeLayout(B, kTopk, kExperts, kLatent, kDim);
  DeviceBuffer workspace(layout.total_bytes);
  const int iterations = 5;
  GroupedMoeCall call{};
  call.experts = static_cast<const ExpertPtrs*>(w.table.ptr);
  call.route_ids = static_cast<const int*>(dids.ptr);
  call.route_weights = static_cast<const float*>(dw.ptr);
  call.latent_in = static_cast<const float*>(dlat.ptr);
  call.latent_out = static_cast<float*>(dout.ptr);
  call.workspace = workspace.ptr;
  call.B = B;
  call.topk = kTopk;
  call.expert_count = kExperts;
  call.latent = kLatent;
  call.expert_dim = kDim;
  call.relu_clamp = 16.f;
  call.mxfp8_rounding = 1;
  const float grouped_ms = skip_grouped ? 0.f : TimeMs(start, stop, [&] {
    const int st = nc_grouped_moe(0, &call);
    if (st != 0) throw std::runtime_error(std::string("grouped: ") + nc_grouped_moe_error(st));
  }, iterations);
  const float scalar_ms = TimeMs(start, stop, [&] {
    for (int t = 0; t < B; ++t) {
      int* slot_ids = static_cast<int*>(dids.ptr) + t * kTopk;
      float* slot_w = static_cast<float*>(dw.ptr) + t * kTopk;
      float* in = static_cast<float*>(dlat.ptr) + t * kLatent;
      float* out = static_cast<float*>(dout.ptr) + t * kLatent;
      Run(Op::kExpertUp, {w.table.ptr, slot_ids, in, dhidden.ptr},
          {kDim, kLatent, kTopk}, {16.f});
      Run(Op::kQuantRound, {dhidden.ptr, dhidden.ptr}, {std::int64_t(kDim) * kTopk, 32});
      Run(Op::kExpertDown, {w.table.ptr, slot_ids, dhidden.ptr, dreduce.ptr},
          {kLatent, kDim, kTopk});
      Run(Op::kExpertReduce, {dreduce.ptr, slot_w, out}, {kLatent, kTopk});
    }
  }, iterations);
  std::printf("moe B=%d grouped_ms=%.4f scalar_ms=%.4f\n", B, grouped_ms, scalar_ms);
  std::fflush(stdout);
}
}  // namespace

int main(int argc, char** argv) {
  try {
    const std::string mode = argc > 1 ? argv[1] : "all";
    const bool only_moe = mode == "moe" || mode == "moe_scalar";
    const bool only_dense = mode == "dense";
    const bool skip_grouped = mode == "moe_scalar";
    CheckRuntime(RuntimeSetDevice(0), "set device");
    RuntimeEvent start{}, stop{};
    CheckRuntime(EventCreate(&start), "event create");
    CheckRuntime(EventCreate(&stop), "event create");
    std::printf("MTP KERNEL BENCH backend=%s\n", nc_dense_backend());
    if (mode != "all") {
      DeviceBuffer warm(16u << 20);
      warm.Fill(1);
      const auto warm_start = std::chrono::steady_clock::now();
      while (std::chrono::steady_clock::now() - warm_start < std::chrono::milliseconds(400))
        Run(Op::kAdd, {warm.ptr, warm.ptr}, {std::int64_t(4u << 20)});
      CheckRuntime(RuntimeSynchronize(), "warm sync");
    }
    const DenseShape shapes[] = {
        {"output", 262144, 3072, 4, 3},
        {"gdp_wq", 3072, 3072, 4, 5},
        {"gdp_wk", 9216, 3072, 4, 5},
        {"gdp_wv", 4608, 3072, 4, 5},
        {"gdp_w_beta", 72, 3072, 4, 10},
        {"gdp_wo", 3072, 1536, 4, 8},
        {"sparse_wq", 4096, 3072, 4, 5},
        {"sparse_wo", 3072, 4096, 4, 5},
        {"index_wq_b", 512, 3072, 4, 10},
        {"dense_w1", 12288, 3072, 4, 3},
        {"dense_w2", 3072, 12288, 4, 3},
        {"moe_gate", 512, 3072, 4, 10},
        {"moe_down", 768, 3072, 4, 8},
        {"moe_up", 3072, 768, 4, 8},
        {"shared_w1", 4096, 3072, 4, 4},
        {"shared_w2", 3072, 4096, 4, 4},
    };
    if (!only_moe) for (const auto& s : shapes) BenchDense(s, start, stop);
    if (!only_dense) {
      std::printf("allocating synthetic expert weights\n");
      std::fflush(stdout);
      MoeWeights weights(512, 768, 4096);
      for (int B : {1, 2, 3, 4}) BenchMoe(B, start, stop, weights, skip_grouped);
    }
    CheckRuntime(EventDestroy(start), "event destroy");
    CheckRuntime(EventDestroy(stop), "event destroy");
    std::printf("MTP KERNEL BENCH PASS\n");
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "MTP KERNEL BENCH FAIL: " << e.what() << "\n";
    return 1;
  }
}
