#include "device_kernels.hpp"

#if defined(DENSE_CUDA)
#include <cuda_runtime.h>
using RuntimeError = cudaError_t;
constexpr RuntimeError kRuntimeSuccess = cudaSuccess;
using RuntimeEvent = cudaEvent_t;
inline RuntimeError RuntimeMalloc(void** ptr, std::size_t bytes) { return cudaMalloc(ptr, bytes); }
inline RuntimeError RuntimeFree(void* ptr) { return cudaFree(ptr); }
inline RuntimeError RuntimeUpload(void* dst, const void* src, std::size_t bytes) {
  return cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
}
inline RuntimeError RuntimeDownload(void* dst, const void* src, std::size_t bytes) {
  return cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost);
}
inline RuntimeError RuntimeSetDevice(int ordinal) { return cudaSetDevice(ordinal); }
inline RuntimeError RuntimeSynchronize() { return cudaDeviceSynchronize(); }
inline RuntimeError EventCreate(RuntimeEvent* event) { return cudaEventCreate(event); }
inline RuntimeError EventRecord(RuntimeEvent event) { return cudaEventRecord(event, nullptr); }
inline RuntimeError EventElapsed(RuntimeEvent a, RuntimeEvent b, float* ms) {
  return cudaEventElapsedTime(ms, a, b);
}
inline RuntimeError EventDestroy(RuntimeEvent event) { return cudaEventDestroy(event); }
#else
#include <hip/hip_runtime.h>
using RuntimeError = hipError_t;
constexpr RuntimeError kRuntimeSuccess = hipSuccess;
using RuntimeEvent = hipEvent_t;
inline RuntimeError RuntimeMalloc(void** ptr, std::size_t bytes) { return hipMalloc(ptr, bytes); }
inline RuntimeError RuntimeFree(void* ptr) { return hipFree(ptr); }
inline RuntimeError RuntimeUpload(void* dst, const void* src, std::size_t bytes) {
  return hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice);
}
inline RuntimeError RuntimeDownload(void* dst, const void* src, std::size_t bytes) {
  return hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost);
}
inline RuntimeError RuntimeSetDevice(int ordinal) { return hipSetDevice(ordinal); }
inline RuntimeError RuntimeSynchronize() { return hipDeviceSynchronize(); }
inline RuntimeError EventCreate(RuntimeEvent* event) { return hipEventCreate(event); }
inline RuntimeError EventRecord(RuntimeEvent event) { return hipEventRecord(event, nullptr); }
inline RuntimeError EventElapsed(RuntimeEvent a, RuntimeEvent b, float* ms) {
  return hipEventElapsedTime(ms, a, b);
}
inline RuntimeError EventDestroy(RuntimeEvent event) { return hipEventDestroy(event); }
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using nemochonk::gpu::Call;
using nemochonk::gpu::Op;
extern "C" int nc_launch(int ordinal, int opcode, const Call* call);
extern "C" const char* nc_dense_backend();

namespace {
void CheckRuntime(RuntimeError status, const char* what) {
  if (status != kRuntimeSuccess) {
    throw std::runtime_error(std::string(what) + ": " + std::to_string(int(status)));
  }
}
void Run(Op op, std::initializer_list<void*> pointers,
         std::initializer_list<std::int64_t> dims = {},
         std::initializer_list<float> scalars = {}) {
  Call call{};
  std::ranges::copy(pointers, call.p);
  std::ranges::copy(dims, call.n);
  std::ranges::copy(scalars, call.f);
  const int status = nc_launch(0, int(op), &call);
  if (status != 0) throw std::runtime_error("kernel launch failed: " + std::to_string(status));
}
struct DeviceBuffer {
  void* ptr{};
  std::size_t bytes{};
  explicit DeviceBuffer(std::size_t n) : bytes(n) {
    CheckRuntime(RuntimeMalloc(&ptr, n), "device malloc");
  }
  ~DeviceBuffer() {
    if (ptr != nullptr) {
      const RuntimeError status = RuntimeFree(ptr);
      (void)status;
    }
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  void Upload(const void* src, std::size_t n) {
    CheckRuntime(RuntimeUpload(ptr, src, n), "upload");
  }
  void Download(void* dst, std::size_t n) {
    CheckRuntime(RuntimeDownload(dst, ptr, n), "download");
  }
};
std::uint16_t Bf16Bits(float x) {
  std::uint32_t bits{};
  std::memcpy(&bits, &x, 4);
  bits += 0x8000u + ((bits >> 16) & 1u);
  return static_cast<std::uint16_t>(bits >> 16);
}
struct Metrics { float max_abs{}, max_rel{}, max_ref{}; bool argmax_ok{}; };
Metrics Compare(const std::vector<float>& got, const std::vector<float>& ref,
                int rows, int batch) {
  Metrics m{};
  m.argmax_ok = true;
  for (int t = 0; t < batch; ++t) {
    int best_got = 0, best_ref = 0;
    for (int r = 0; r < rows; ++r) {
      const std::size_t i = std::size_t(t) * rows + r;
      const float g = got[i], e = ref[i];
      m.max_abs = std::max(m.max_abs, std::fabs(g - e));
      m.max_rel = std::max(m.max_rel, std::fabs(g - e) / std::max(1e-6f, std::fabs(e)));
      m.max_ref = std::max(m.max_ref, std::fabs(e));
      if (g > got[std::size_t(t) * rows + best_got]) best_got = r;
      if (e > ref[std::size_t(t) * rows + best_ref]) best_ref = r;
    }
    m.argmax_ok = m.argmax_ok && best_got == best_ref;
  }
  return m;
}
template<class Fn>
float TimeMs(RuntimeEvent start, RuntimeEvent stop, Fn&& fn, int iterations) {
  for (int i = 0; i < 1; ++i) fn();
  CheckRuntime(EventRecord(start), "event record start");
  for (int i = 0; i < iterations; ++i) fn();
  CheckRuntime(EventRecord(stop), "event record stop");
  CheckRuntime(RuntimeSynchronize(), "synchronize");
  float ms = 0.f;
  CheckRuntime(EventElapsed(start, stop, &ms), "event elapsed");
  return ms / float(iterations);
}
void BenchmarkShape(int rows, int cols) {
  std::mt19937 rng(20261218u + rows * 17u + cols);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  std::vector<std::uint16_t> weight(std::size_t(rows) * cols);
  for (auto& v : weight) v = Bf16Bits(dist(rng));
  std::vector<float> scales(std::size_t(rows) * (cols / 32));
  for (std::size_t i = 0; i < scales.size(); ++i) scales[i] = std::ldexp(1.f, int(i % 5) - 2);
  DeviceBuffer dwpre(weight.size() * 2), dwraw(weight.size() * 2);
  DeviceBuffer ds(scales.size() * 4);
  dwpre.Upload(weight.data(), weight.size() * 2);
  dwraw.Upload(weight.data(), weight.size() * 2);
  ds.Upload(scales.data(), scales.size() * 4);
  Run(Op::kPrepackMxfp8, {dwpre.ptr, ds.ptr}, {rows, cols});
  RuntimeEvent start{}, stop{};
  CheckRuntime(EventCreate(&start), "event create");
  CheckRuntime(EventCreate(&stop), "event create");
  std::cout << "SHAPE N=" << rows << " K=" << cols << " backend=" << nc_dense_backend() << "\n";
  for (int batch : {1, 16, 64, 256}) {
    std::vector<float> x(std::size_t(batch) * cols);
    for (auto& v : x) v = dist(rng);
    DeviceBuffer dx(x.size() * 4), dq(x.size() * 4), dxb(size_t(batch) * cols * 2);
    DeviceBuffer dy(size_t(batch) * rows * 4), dyref(size_t(batch) * rows * 4);
    dx.Upload(x.data(), x.size() * 4);
    Run(Op::kQuantRound, {dx.ptr, dq.ptr}, {std::int64_t(batch) * cols, 32}, {0.f});
    std::vector<float> xhost(x.size());
    dq.Download(xhost.data(), xhost.size() * 4);
    if (batch == 1) {
      Run(Op::kGemv, {dwpre.ptr, dq.ptr, dy.ptr, nullptr}, {rows, cols});
      Run(Op::kGemvScalar, {dwraw.ptr, dq.ptr, dyref.ptr, ds.ptr}, {rows, cols, 0});
    } else {
      Run(Op::kCastBf16, {dq.ptr, dxb.ptr}, {std::int64_t(batch) * cols});
      Run(Op::kGemm, {dwpre.ptr, dxb.ptr, dy.ptr, nullptr}, {rows, cols, batch});
      Run(Op::kGemmScalar, {dwraw.ptr, dq.ptr, dyref.ptr, ds.ptr}, {rows, cols, batch});
    }
    std::vector<float> got(size_t(batch) * rows), ref(size_t(batch) * rows);
    dy.Download(got.data(), got.size() * 4);
    dyref.Download(ref.data(), ref.size() * 4);
    const Metrics m = Compare(got, ref, rows, batch);
    const float tolerance = 2e-3f * std::max(1.f, m.max_ref);
    const bool pass = m.max_abs <= tolerance && m.argmax_ok;
    float new_ms = 0.f, scalar_ms = 0.f;
    if (batch == 1) {
      new_ms = TimeMs(start, stop, [&] {
        Run(Op::kGemv, {dwpre.ptr, dq.ptr, dy.ptr, nullptr}, {rows, cols});
      }, 10);
      scalar_ms = TimeMs(start, stop, [&] {
        Run(Op::kGemvScalar, {dwraw.ptr, dq.ptr, dyref.ptr, ds.ptr}, {rows, cols, 0});
      }, 1);
    } else {
      const int iterations = (int64_t(rows) * cols * batch > 2000000000ll) ? 1 : 3;
      new_ms = TimeMs(start, stop, [&] {
        Run(Op::kGemm, {dwpre.ptr, dxb.ptr, dy.ptr, nullptr}, {rows, cols, batch});
      }, iterations < 10 ? 10 : iterations);
      scalar_ms = TimeMs(start, stop, [&] {
        Run(Op::kGemmScalar, {dwraw.ptr, dq.ptr, dyref.ptr, ds.ptr}, {rows, cols, batch});
      }, iterations);
    }
    const double gflops_new = 2.0 * double(rows) * double(cols) * double(batch) / (new_ms * 1e6);
    const double gflops_scalar = 2.0 * double(rows) * double(cols) * double(batch) / (scalar_ms * 1e6);
    std::cout << "B=" << batch
              << " max_abs=" << m.max_abs << " max_rel=" << m.max_rel
              << " argmax_ok=" << (m.argmax_ok ? "yes" : "no")
              << " pass=" << (pass ? "yes" : "no")
              << " new_ms=" << new_ms << " scalar_ms=" << scalar_ms
              << " speedup=" << (scalar_ms / new_ms)
              << " new_gflops=" << gflops_new << " scalar_gflops=" << gflops_scalar << "\n";
    if (!pass) throw std::runtime_error("correctness failure");
  }
  CheckRuntime(EventDestroy(start), "event destroy");
  CheckRuntime(EventDestroy(stop), "event destroy");
}
}  // namespace

int main() {
  try {
    CheckRuntime(RuntimeSetDevice(0), "set device");
    std::cout << "DENSE BENCH backend=" << nc_dense_backend() << " device=0\n";
    for (const auto& shape : {std::pair{1024, 1024}, std::pair{4096, 4096},
                              std::pair{12288, 4096}, std::pair{4096, 12288}}) {
      BenchmarkShape(shape.first, shape.second);
    }
    CheckRuntime(RuntimeSynchronize(), "final synchronize");
    std::cout << "DENSE BENCH PASS\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "DENSE BENCH FAIL: " << e.what() << "\n";
    return 1;
  }
}
