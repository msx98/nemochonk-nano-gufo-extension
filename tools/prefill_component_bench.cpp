#include "device_kernels.hpp"

#if defined(BENCH_HIP)
#include <hip/hip_runtime.h>
using RuntimeError = hipError_t;
using RuntimeEvent = hipEvent_t;
constexpr RuntimeError kRuntimeSuccess = hipSuccess;
inline RuntimeError RuntimeMalloc(void** p, std::size_t n) { return hipMalloc(p, n); }
inline RuntimeError RuntimeFree(void* p) { return hipFree(p); }
inline RuntimeError RuntimeUpload(void* d, const void* s, std::size_t n) { return hipMemcpy(d, s, n, hipMemcpyHostToDevice); }
inline RuntimeError RuntimeSetDevice(int o) { return hipSetDevice(o); }
inline RuntimeError RuntimeSynchronize() { return hipDeviceSynchronize(); }
inline const char* RuntimeErrorString(RuntimeError e) { return hipGetErrorString(e); }
inline RuntimeError EventCreate(RuntimeEvent* e) { return hipEventCreate(e); }
inline RuntimeError EventDestroy(RuntimeEvent e) { return hipEventDestroy(e); }
inline RuntimeError EventRecord(RuntimeEvent e) { return hipEventRecord(e, 0); }
inline RuntimeError EventSynchronize(RuntimeEvent e) { return hipEventSynchronize(e); }
inline RuntimeError EventElapsed(RuntimeEvent a, RuntimeEvent b, float* ms) { return hipEventElapsedTime(ms, a, b); }
#else
#include <cuda_runtime.h>
using RuntimeError = cudaError_t;
using RuntimeEvent = cudaEvent_t;
constexpr RuntimeError kRuntimeSuccess = cudaSuccess;
inline RuntimeError RuntimeMalloc(void** p, std::size_t n) { return cudaMalloc(p, n); }
inline RuntimeError RuntimeFree(void* p) { return cudaFree(p); }
inline RuntimeError RuntimeUpload(void* d, const void* s, std::size_t n) { return cudaMemcpy(d, s, n, cudaMemcpyHostToDevice); }
inline RuntimeError RuntimeSetDevice(int o) { return cudaSetDevice(o); }
inline RuntimeError RuntimeSynchronize() { return cudaDeviceSynchronize(); }
inline const char* RuntimeErrorString(RuntimeError e) { return cudaGetErrorString(e); }
inline RuntimeError EventCreate(RuntimeEvent* e) { return cudaEventCreate(e); }
inline RuntimeError EventDestroy(RuntimeEvent e) { return cudaEventDestroy(e); }
inline RuntimeError EventRecord(RuntimeEvent e) { return cudaEventRecord(e, 0); }
inline RuntimeError EventSynchronize(RuntimeEvent e) { return cudaEventSynchronize(e); }
inline RuntimeError EventElapsed(RuntimeEvent a, RuntimeEvent b, float* ms) { return cudaEventElapsedTime(ms, a, b); }
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

using nemochonk::gpu::Call;
using nemochonk::gpu::Op;
extern "C" int nc_launch(int ordinal, int opcode, const Call* call);

namespace {
void CheckRuntime(RuntimeError e, const char* what) {
  if (e != kRuntimeSuccess)
    throw std::runtime_error(std::string(what) + ": " + RuntimeErrorString(e));
}
void CheckLaunch(int status, const char* what) {
  if (status != 0) throw std::runtime_error(std::string(what) + ": launch failed " + std::to_string(status));
}
struct DeviceBuffer {
  void* ptr{};
  std::size_t bytes{};
  explicit DeviceBuffer(std::size_t n) : bytes(n) {
    CheckRuntime(RuntimeMalloc(&ptr, n), "component-bench malloc");
  }
  ~DeviceBuffer() { if (ptr != nullptr) RuntimeFree(ptr); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  void Upload(const void* src, std::size_t n) {
    if (n > bytes) throw std::runtime_error("component-bench upload overflow");
    CheckRuntime(RuntimeUpload(ptr, src, n), "component-bench upload");
  }
};
void Run(Op op, std::initializer_list<void*> pointers,
         std::initializer_list<std::int64_t> dims = {},
         std::initializer_list<float> scalars = {}) {
  if (pointers.size() > 12 || dims.size() > 8 || scalars.size() > 4)
    throw std::runtime_error("component-bench invalid call");
  Call call{};
  std::ranges::copy(pointers, call.p);
  std::ranges::copy(dims, call.n);
  std::ranges::copy(scalars, call.f);
  CheckLaunch(nc_launch(0, int(op), &call), "component-bench launch");
}
std::vector<float> RandomFloats(std::size_t n, float lo, float hi) {
  std::vector<float> v(n);
  std::uint32_t state = 0x1234567u + std::uint32_t(n);
  for (auto& x : v) {
    state = state * 1664525u + 1013904223u;
    const float t = float(state >> 8) * (1.f / 16777216.f);
    x = lo + (hi - lo) * t;
  }
  return v;
}
std::vector<std::uint16_t> RandomBf16(std::size_t n, float lo, float hi) {
  const std::vector<float> f = RandomFloats(n, lo, hi);
  std::vector<std::uint16_t> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &f[i], 4);
    bits += 0x8000u + ((bits >> 16) & 1u);
    out[i] = std::uint16_t(bits >> 16);
  }
  return out;
}
double TimeMs(const std::function<void()>& body, int warmup, int iters, const char* label) {
  for (int i = 0; i < warmup; ++i) body();
  CheckRuntime(RuntimeSynchronize(), "component-bench warmup sync");
  RuntimeEvent start{}, stop{};
  CheckRuntime(EventCreate(&start), "component-bench event create");
  CheckRuntime(EventCreate(&stop), "component-bench event create");
  CheckRuntime(EventRecord(start), "component-bench start record");
  for (int i = 0; i < iters; ++i) body();
  CheckRuntime(EventRecord(stop), "component-bench stop record");
  CheckRuntime(EventSynchronize(stop), "component-bench stop sync");
  float total = 0.f;
  CheckRuntime(EventElapsed(start, stop, &total), "component-bench elapsed");
  CheckRuntime(EventDestroy(start), "component-bench event destroy");
  CheckRuntime(EventDestroy(stop), "component-bench event destroy");
  std::printf("BENCH %s ms=%.4f iters=%d\n", label, double(total) / iters, iters);
  return double(total) / iters;
}

void BenchGdpRecur() {
  std::printf("START bench_gdp_recur\n");
  constexpr int kd = 128, vd = 64, steps = 3, heads = 24, B = 1024;
  DeviceBuffer dq(std::size_t(B) * heads * kd * 4), dk(std::size_t(B) * heads * steps * kd * 4);
  DeviceBuffer dv(std::size_t(B) * heads * steps * vd * 4), dbeta(std::size_t(B) * heads * steps * 4);
  DeviceBuffer ddecay(std::size_t(B) * heads * 4), dmix(std::size_t(B) * heads * vd * 4);
  DeviceBuffer dstate(std::size_t(heads) * vd * kd * 4), da(heads * 2), ddb(heads * 2);
  const auto q = RandomFloats(std::size_t(B) * heads * kd, -1.f, 1.f);
  const auto k = RandomFloats(std::size_t(B) * heads * steps * kd, -.2f, .2f);
  const auto v = RandomFloats(std::size_t(B) * heads * steps * vd, -1.f, 1.f);
  const auto beta = RandomFloats(std::size_t(B) * heads * steps, -1.f, 1.f);
  const auto decay = RandomFloats(std::size_t(B) * heads, -1.f, 1.f);
  const auto state = RandomFloats(std::size_t(heads) * vd * kd, -.1f, .1f);
  const auto a = RandomBf16(heads, -.4f, -.1f), bias = RandomBf16(heads, -.5f, -.3f);
  dq.Upload(q.data(), q.size() * 4); dk.Upload(k.data(), k.size() * 4);
  dv.Upload(v.data(), v.size() * 4); dbeta.Upload(beta.data(), beta.size() * 4);
  ddecay.Upload(decay.data(), decay.size() * 4); dstate.Upload(state.data(), state.size() * 4);
  da.Upload(a.data(), a.size() * 2); ddb.Upload(bias.data(), bias.size() * 2);
  const double ms = TimeMs([&] {
    Run(Op::kGdpChunk, {dq.ptr, dk.ptr, dv.ptr, dbeta.ptr, ddecay.ptr, dmix.ptr,
                        dstate.ptr, da.ptr, ddb.ptr}, {kd, vd, steps, heads, B});
  }, 2, 10, "gdp_recur_B1024_layer");
  std::printf("DONE bench_gdp_recur ms=%.4f\n", ms);
}

void BenchConvBatch() {
  std::printf("START bench_conv_batch\n");
  constexpr int taps = 4, B = 1024;
  double total = 0.0;
  for (int width : {3072, 9216, 4608}) {
    DeviceBuffer dx(std::size_t(B) * width * 4), dh(std::size_t(width) * (taps - 1) * 4);
    DeviceBuffer dw(std::size_t(width) * taps * 2);
    const auto x = RandomFloats(std::size_t(B) * width, -.5f, .5f);
    const auto h = RandomFloats(std::size_t(width) * (taps - 1), -.5f, .5f);
    const auto w = RandomBf16(std::size_t(width) * taps, -.5f, .5f);
    dx.Upload(x.data(), x.size() * 4); dh.Upload(h.data(), h.size() * 4);
    dw.Upload(w.data(), w.size() * 2);
    const std::string label = "conv_batch_width" + std::to_string(width) + "_B1024";
    const double ms = TimeMs([&] {
      Run(Op::kConvBatch, {dx.ptr, dw.ptr, dh.ptr}, {width, taps, B});
    }, 2, 10, label.c_str());
    total += ms;
  }
  std::printf("BENCH conv_batch_layer_total ms=%.4f\n", total);
  std::printf("DONE bench_conv_batch ms=%.4f\n", total);
}

void BenchGdpNorm() {
  std::printf("START bench_gdp_norm\n");
  constexpr int qgroups = 1024 * 24, kgroups = 1024 * 24 * 3, dim = 128;
  DeviceBuffer dq(std::size_t(qgroups) * dim * 4), dk(std::size_t(kgroups) * dim * 4);
  const auto q = RandomFloats(std::size_t(qgroups) * dim, -1.f, 1.f);
  const auto k = RandomFloats(std::size_t(kgroups) * dim, -1.f, 1.f);
  dq.Upload(q.data(), q.size() * 4); dk.Upload(k.data(), k.size() * 4);
  const double msq = TimeMs([&] {
    Run(Op::kNorm, {dq.ptr, dq.ptr}, {dim, qgroups, 2}, {1e-6f});
  }, 2, 20, "gdp_norm_l2_q_24576x128");
  const double msk = TimeMs([&] {
    Run(Op::kNorm, {dk.ptr, dk.ptr}, {dim, kgroups, 2}, {1e-6f});
  }, 2, 20, "gdp_norm_l2_k_73728x128");
  std::printf("BENCH gdp_norm_layer_total ms=%.4f\n", msq + msk);
  std::printf("DONE bench_gdp_norm ms=%.4f\n", msq + msk);
}

void BenchRoutedNorm() {
  std::printf("START bench_routed_norm\n");
  constexpr int B = 1024, width = 768;
  DeviceBuffer dx(std::size_t(B) * width * 4), dw(width * 2);
  const auto x = RandomFloats(std::size_t(B) * width, -1.f, 1.f);
  const auto w = RandomBf16(width, .5f, 1.5f);
  dx.Upload(x.data(), x.size() * 4); dw.Upload(w.data(), w.size() * 2);
  const double ms = TimeMs([&] {
    Run(Op::kNorm, {dx.ptr, dx.ptr, dw.ptr, nullptr}, {width, B, 0, 0}, {1e-5f});
  }, 2, 20, "routed_expert_norm_1024x768");
  std::printf("DONE bench_routed_norm ms=%.4f\n", ms);
}

void BenchGatedRmsBatch() {
  std::printf("START bench_gated_rms_batch\n");
  constexpr int width = 64, heads = 24, B = 1024;
  DeviceBuffer dx(std::size_t(B) * heads * width * 4), dgate(std::size_t(B) * heads * width * 4);
  DeviceBuffer dw(std::size_t(heads) * width * 2);
  const auto x = RandomFloats(std::size_t(B) * heads * width, -1.f, 1.f);
  const auto gate = RandomFloats(std::size_t(B) * heads * width, -1.f, 1.f);
  const auto w = RandomBf16(std::size_t(heads) * width, .5f, 1.5f);
  dx.Upload(x.data(), x.size() * 4); dgate.Upload(gate.data(), gate.size() * 4);
  dw.Upload(w.data(), w.size() * 2);
  const double ms = TimeMs([&] {
    Run(Op::kGatedRmsBatch, {dx.ptr, dgate.ptr, dw.ptr}, {width, heads, B}, {1e-5f});
  }, 2, 20, "gdp_gated_rms_batch_1024x24x64");
  std::printf("DONE bench_gated_rms_batch ms=%.4f\n", ms);
}

void BenchReadNorm() {
  std::printf("START bench_read_norm\n");
  constexpr int width = 3072, streams = 3, B = 1024;
  DeviceBuffer dres(std::size_t(B) * streams * width * 4), dout(std::size_t(B) * width * 4);
  DeviceBuffer dread(streams * 2), dw(width * 2);
  const auto res = RandomFloats(std::size_t(B) * streams * width, -1.f, 1.f);
  const auto reader = RandomBf16(streams, -.5f, .5f);
  const auto w = RandomBf16(width, .5f, 1.5f);
  dres.Upload(res.data(), res.size() * 4);
  dread.Upload(reader.data(), reader.size() * 2); dw.Upload(w.data(), w.size() * 2);
  const double ms = TimeMs([&] {
    Run(Op::kReadNorm, {dres.ptr, dread.ptr, dw.ptr, dout.ptr}, {width, streams, B}, {1e-5f});
  }, 2, 20, "read_norm_1024x3072x3");
  std::printf("DONE bench_read_norm ms=%.4f\n", ms);
}

void BenchWideWrite() {
  std::printf("START bench_wide_write\n");
  constexpr int width = 3072, streams = 3, B = 1024;
  DeviceBuffer dres(std::size_t(B) * streams * width * 4), dupd(std::size_t(B) * width * 4);
  DeviceBuffer dw(streams * 2), dr(streams * 2);
  const auto res = RandomFloats(std::size_t(B) * streams * width, -1.f, 1.f);
  const auto upd = RandomFloats(std::size_t(B) * width, -1.f, 1.f);
  const auto writer = RandomBf16(streams, -.5f, .5f);
  const auto retention = RandomBf16(streams, -.5f, .5f);
  dres.Upload(res.data(), res.size() * 4); dupd.Upload(upd.data(), upd.size() * 4);
  dw.Upload(writer.data(), writer.size() * 2); dr.Upload(retention.data(), retention.size() * 2);
  const double ms = TimeMs([&] {
    Run(Op::kWideWrite, {dres.ptr, dupd.ptr, dw.ptr, dr.ptr}, {width, streams, B}, {.1f});
  }, 2, 20, "wide_write_1024x3072x3");
  std::printf("DONE bench_wide_write ms=%.4f\n", ms);
}
}  // namespace

int main(int argc, char** argv) {
  std::printf("START prefill_component_bench main\n");
  try {
    CheckRuntime(RuntimeSetDevice(0), "component-bench set device");
    std::string which = argc > 1 ? argv[1] : "all";
    if (which == "all" || which == "gdp") BenchGdpRecur();
    if (which == "all" || which == "conv") BenchConvBatch();
    if (which == "all" || which == "norm") {
      BenchGdpNorm();
      BenchRoutedNorm();
      BenchGatedRmsBatch();
    }
    if (which == "all" || which == "readwrite") {
      BenchReadNorm();
      BenchWideWrite();
    }
    CheckRuntime(RuntimeSynchronize(), "component-bench final sync");
    std::printf("ALL PREFILL COMPONENT BENCH COMPLETED\n");
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL prefill_component_bench: %s\n", error.what());
    return 1;
  }
  std::printf("DONE prefill_component_bench main\n");
  return 0;
}
