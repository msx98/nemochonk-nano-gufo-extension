#include "grouped_moe.hpp"

#if defined(GROUPED_HIP)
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
inline RuntimeError RuntimeSetDevice(int ordinal) { return hipSetDevice(ordinal); }
inline RuntimeError RuntimeSynchronize() { return hipDeviceSynchronize(); }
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
inline RuntimeError RuntimeSetDevice(int ordinal) { return cudaSetDevice(ordinal); }
inline RuntimeError RuntimeSynchronize() { return cudaDeviceSynchronize(); }
inline const char* RuntimeErrorString(RuntimeError e) { return cudaGetErrorString(e); }
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using nemochonk::gpu::ComputeGroupedMoeLayout;
using nemochonk::gpu::ExpertPtrs;
using nemochonk::gpu::GroupedMoeCall;

namespace {
void CheckRuntime(RuntimeError e, const char* what) {
  if (e != kRuntimeSuccess) throw std::runtime_error(std::string(what) + ": " + RuntimeErrorString(e));
}

void CheckCall(int status, const char* what) {
  if (status != 0)
    throw std::runtime_error(std::string(what) + ": " + ::nc_grouped_moe_error(status));
}

struct DeviceBuffer {
  void* ptr{};
  std::size_t bytes{};
  explicit DeviceBuffer(std::size_t n) : bytes(n) {
    if (n == 0) throw std::runtime_error("zero device allocation");
    CheckRuntime(RuntimeMalloc(&ptr, n), "device malloc");
  }
  ~DeviceBuffer() { if (ptr != nullptr) RuntimeFree(ptr); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  void Upload(const void* src, std::size_t n) {
    if (n > bytes) throw std::runtime_error("upload too large");
    CheckRuntime(RuntimeUpload(ptr, src, n), "device upload");
  }
  void UploadAt(std::size_t offset, const void* src, std::size_t n) {
    if (offset + n > bytes) throw std::runtime_error("upload offset too large");
    CheckRuntime(RuntimeUpload(static_cast<std::uint8_t*>(ptr) + offset, src, n), "device upload");
  }
  void Download(void* dst, std::size_t n) {
    if (n > bytes) throw std::runtime_error("download too large");
    CheckRuntime(RuntimeDownload(dst, ptr, n), "device download");
  }
};

constexpr float kE2m1[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                             -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

float HostE8m0(std::uint8_t e) {
  if (e == 255) return std::numeric_limits<float>::quiet_NaN();
  if (e == 0) return 5.8774717541114375e-39f;
  return std::ldexp(1.f, int(e) - 127);
}

float HostE4m3(std::uint8_t x) {
  const int e = (x >> 3) & 15, m = x & 7;
  if (e == 15 && m == 7) return std::nanf("");
  const float v = e == 0 ? std::ldexp(float(m), -9) : std::ldexp(1.f + float(m) / 8.f, e - 7);
  return (x & 128) ? -v : v;
}

std::uint8_t HostPackE4m3(float v) {
  const unsigned sign = std::signbit(v) ? 128 : 0;
  const float x = std::fabs(v);
  if (std::isnan(x)) return std::uint8_t(sign | 127);
  if (x >= 448.f) return std::uint8_t(sign | 126);
  if (x < 0.015625f) return std::uint8_t(sign | int(std::nearbyint(std::ldexp(x, 9))));
  int e = 0;
  std::frexp(x, &e);
  --e;
  int s = int(std::nearbyint(std::ldexp(x, 3 - e)));
  if (s == 16) { ++e; s = 8; }
  return std::uint8_t(sign | ((e + 7) * 8 + s - 8));
}

float HostBlockScale(float amax) {
  const float x = amax / 448.f;
  if (x == 0.f) return 0.f;
  float value = x;
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, 4);
  bits = (bits + 0x7fffffu) & 0x7f800000u;
  std::memcpy(&value, &bits, 4);
  return value;
}

float HostRelu2(float x, float clamp) {
  const float v = std::max(0.f, clamp * std::tanh(x / clamp));
  return v * v;
}

void HostQuantize(std::vector<float>& values) {
  const std::size_t n = values.size();
  for (std::size_t base = 0; base < n; base += 32) {
    const std::size_t width = std::min<std::size_t>(32, n - base);
    float amax = 0.f;
    for (std::size_t j = 0; j < width; ++j) amax = std::max(amax, std::fabs(values[base + j]));
    const float scale = HostBlockScale(amax);
    for (std::size_t j = 0; j < width; ++j)
      values[base + j] = scale == 0.f ? 0.f : HostE4m3(HostPackE4m3(values[base + j] / scale)) * scale;
  }
}

struct HostWeights {
  int experts{}, latent{}, expert_dim{};
  std::vector<std::uint8_t> up, up_scale, down, down_scale;
};

void FillDeviceChunked(DeviceBuffer& buffer, std::size_t chunk_bytes, bool random,
                       std::uint32_t seed) {
  std::vector<std::uint8_t> chunk(std::min<std::size_t>(chunk_bytes, buffer.bytes));
  if (random) {
    std::mt19937 rng(seed);
    for (auto& b : chunk) b = std::uint8_t(rng());
  } else {
    std::fill(chunk.begin(), chunk.end(), std::uint8_t(127));
  }
  for (std::size_t off = 0; off < buffer.bytes; off += chunk.size())
    buffer.UploadAt(off, chunk.data(), std::min(chunk.size(), buffer.bytes - off));
}

struct DeviceWeights {
  DeviceBuffer up, up_scale, down, down_scale, table;
  int experts{};
  DeviceWeights(int expert_count, int latent, int expert_dim)
      : up(std::size_t(expert_count) * expert_dim * (latent / 2)),
        up_scale(std::size_t(expert_count) * expert_dim * (latent / 32)),
        down(std::size_t(expert_count) * latent * (expert_dim / 2)),
        down_scale(std::size_t(expert_count) * latent * (expert_dim / 32)),
        table(std::size_t(expert_count) * sizeof(ExpertPtrs)), experts(expert_count) {
    FillDeviceChunked(up, 8u << 20, true, 101);
    FillDeviceChunked(up_scale, 8u << 20, false, 102);
    FillDeviceChunked(down, 8u << 20, true, 103);
    FillDeviceChunked(down_scale, 8u << 20, false, 104);
    std::vector<ExpertPtrs> host(expert_count);
    const std::size_t up_row = std::size_t(expert_dim) * (latent / 2);
    const std::size_t up_srow = std::size_t(expert_dim) * (latent / 32);
    const std::size_t down_row = std::size_t(latent) * (expert_dim / 2);
    const std::size_t down_srow = std::size_t(latent) * (expert_dim / 32);
    for (int e = 0; e < expert_count; ++e) {
      host[e].up = static_cast<const std::uint8_t*>(up.ptr) + e * up_row;
      host[e].up_scale = static_cast<const std::uint8_t*>(up_scale.ptr) + e * up_srow;
      host[e].down = static_cast<const std::uint8_t*>(down.ptr) + e * down_row;
      host[e].down_scale = static_cast<const std::uint8_t*>(down_scale.ptr) + e * down_srow;
    }
    table.Upload(host.data(), host.size() * sizeof(ExpertPtrs));
  }
  DeviceWeights(const HostWeights& h)
      : up(h.up.size()), up_scale(h.up_scale.size()), down(h.down.size()),
        down_scale(h.down_scale.size()), table(std::size_t(h.experts) * sizeof(ExpertPtrs)),
        experts(h.experts) {
    up.Upload(h.up.data(), h.up.size());
    up_scale.Upload(h.up_scale.data(), h.up_scale.size());
    down.Upload(h.down.data(), h.down.size());
    down_scale.Upload(h.down_scale.data(), h.down_scale.size());
    std::vector<ExpertPtrs> host(h.experts);
    const std::size_t up_row = std::size_t(h.expert_dim) * (h.latent / 2);
    const std::size_t up_srow = std::size_t(h.expert_dim) * (h.latent / 32);
    const std::size_t down_row = std::size_t(h.latent) * (h.expert_dim / 2);
    const std::size_t down_srow = std::size_t(h.latent) * (h.expert_dim / 32);
    for (int e = 0; e < h.experts; ++e) {
      host[e].up = static_cast<const std::uint8_t*>(up.ptr) + e * up_row;
      host[e].up_scale = static_cast<const std::uint8_t*>(up_scale.ptr) + e * up_srow;
      host[e].down = static_cast<const std::uint8_t*>(down.ptr) + e * down_row;
      host[e].down_scale = static_cast<const std::uint8_t*>(down_scale.ptr) + e * down_srow;
    }
    table.Upload(host.data(), host.size() * sizeof(ExpertPtrs));
  }
  const ExpertPtrs* ptr() const { return static_cast<const ExpertPtrs*>(table.ptr); }
};

HostWeights MakeHostWeights(int experts, int latent, int expert_dim, std::uint32_t seed) {
  HostWeights h;
  h.experts = experts;
  h.latent = latent;
  h.expert_dim = expert_dim;
  const std::size_t up_bytes = std::size_t(experts) * expert_dim * (latent / 2);
  const std::size_t up_s = std::size_t(experts) * expert_dim * (latent / 32);
  const std::size_t down_bytes = std::size_t(experts) * latent * (expert_dim / 2);
  const std::size_t down_s = std::size_t(experts) * latent * (expert_dim / 32);
  h.up.resize(up_bytes);
  h.up_scale.resize(up_s);
  h.down.resize(down_bytes);
  h.down_scale.resize(down_s);
  std::mt19937 rng(seed);
  for (auto& b : h.up) b = std::uint8_t(rng());
  for (auto& b : h.down) b = std::uint8_t(rng());
  std::uniform_int_distribution<int> exp_dist(124, 129);
  for (auto& b : h.up_scale) b = std::uint8_t(exp_dist(rng));
  for (auto& b : h.down_scale) b = std::uint8_t(exp_dist(rng));
  return h;
}

std::size_t CheckedWeightBytes(int experts, int latent, int expert_dim) {
  const std::size_t up = std::size_t(experts) * expert_dim * (latent / 2);
  const std::size_t ups = std::size_t(experts) * expert_dim * (latent / 32);
  const std::size_t down = std::size_t(experts) * latent * (expert_dim / 2);
  const std::size_t downs = std::size_t(experts) * latent * (expert_dim / 32);
  return up + ups + down + downs;
}

std::vector<float> ScalarOracle(const HostWeights& h, const std::vector<int>& ids,
                                const std::vector<float>& weights,
                                const std::vector<float>& latent_in, int B, int topk,
                                float clamp, bool mxfp8) {
  const int N = B * topk;
  const int E = h.experts, L = h.latent, D = h.expert_dim;
  std::vector<float> input = latent_in;
  if (mxfp8) HostQuantize(input);
  std::vector<float> hidden(std::size_t(N) * D, 0.f);
  std::vector<float> expert_out(std::size_t(N) * L, 0.f);
  const std::size_t up_row = std::size_t(D) * (L / 2);
  const std::size_t up_srow = std::size_t(D) * (L / 32);
  const std::size_t down_row = std::size_t(L) * (D / 2);
  const std::size_t down_srow = std::size_t(L) * (D / 32);
  std::vector<float> hid_row(D);
  for (int slot = 0; slot < N; ++slot) {
    const int e = ids[slot];
    const int tok = slot / topk;
    const float* x = input.data() + std::size_t(tok) * L;
    const std::uint8_t* up = h.up.data() + std::size_t(e) * up_row;
    const std::uint8_t* up_s = h.up_scale.data() + std::size_t(e) * up_srow;
    for (int n = 0; n < D; ++n) {
      const std::uint8_t* row = up + std::size_t(n) * (L / 2);
      const std::uint8_t* srow = up_s + std::size_t(n) * (L / 32);
      float acc = 0.f;
      for (int k = 0; k < L; k += 32) {
        const float scale = HostE8m0(srow[k / 32]);
        const int limit = std::min(32, L - k);
        for (int j = 0; j < limit; j += 2) {
          const std::uint8_t byte = row[(k + j) / 2];
          acc = std::fma(kE2m1[byte & 15] * scale, x[k + j], acc);
          if (j + 1 < limit)
            acc = std::fma(kE2m1[byte >> 4] * scale, x[k + j + 1], acc);
        }
      }
      hid_row[n] = HostRelu2(acc, clamp);
    }
    if (mxfp8) HostQuantize(hid_row);
    std::copy(hid_row.begin(), hid_row.end(), hidden.begin() + std::size_t(slot) * D);
    const std::uint8_t* down = h.down.data() + std::size_t(e) * down_row;
    const std::uint8_t* down_s = h.down_scale.data() + std::size_t(e) * down_srow;
    float* out = expert_out.data() + std::size_t(slot) * L;
    for (int n = 0; n < L; ++n) {
      const std::uint8_t* row = down + std::size_t(n) * (D / 2);
      const std::uint8_t* srow = down_s + std::size_t(n) * (D / 32);
      float acc = 0.f;
      for (int k = 0; k < D; k += 32) {
        const float scale = HostE8m0(srow[k / 32]);
        const int limit = std::min(32, D - k);
        for (int j = 0; j < limit; j += 2) {
          const std::uint8_t byte = row[(k + j) / 2];
          acc = std::fma(kE2m1[byte & 15] * scale, hid_row[k + j], acc);
          if (j + 1 < limit)
            acc = std::fma(kE2m1[byte >> 4] * scale, hid_row[k + j + 1], acc);
        }
      }
      out[n] = acc;
    }
  }
  std::vector<float> result(std::size_t(B) * L, 0.f);
  for (int t = 0; t < B; ++t)
    for (int k = 0; k < topk; ++k) {
      const float w = weights[t * topk + k];
      const float* src = expert_out.data() + std::size_t(t * topk + k) * L;
      float* dst = result.data() + std::size_t(t) * L;
      for (int d = 0; d < L; ++d) dst[d] = std::fma(w, src[d], dst[d]);
    }
  return result;
}

struct RouteData {
  std::vector<int> ids;
  std::vector<float> weights, latent;
};

RouteData MakeRouteData(int B, int topk, int E, int latent, const std::string& mode,
                        std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  RouteData r;
  r.ids.resize(std::size_t(B) * topk);
  r.weights.resize(std::size_t(B) * topk);
  r.latent.resize(std::size_t(B) * latent);
  for (auto& v : r.latent) v = dist(rng);
  std::vector<int> perm(E);
  std::iota(perm.begin(), perm.end(), 0);
  for (int t = 0; t < B; ++t) {
    std::shuffle(perm.begin(), perm.end(), rng);
    float total = 0.f;
    for (int k = 0; k < topk; ++k) {
      int e = 0;
      if (mode == "uniform") e = perm[k % E];
      else if (mode == "skewed") e = int(rng() % std::max(1, std::min(4, E)));
      else if (mode == "empty") e = int(rng() % std::max(1, std::min(2, E)));
      else if (mode == "single") e = 0;
      else throw std::runtime_error("unknown route mode: " + mode);
      r.ids[t * topk + k] = e;
      const float w = 0.05f + std::fabs(dist(rng));
      r.weights[t * topk + k] = w;
      total += w;
    }
    for (int k = 0; k < topk; ++k) r.weights[t * topk + k] /= total;
  }
  return r;
}

struct RunResult {
  std::vector<float> out;
  double ms{};
};

RunResult RunGrouped(const DeviceWeights& dw, const RouteData& rd, int B, int topk,
                     int latent, int expert_dim, bool mxfp8, int iters, bool timed) {
  const int E = dw.experts;
  const int N = B * topk;
  DeviceBuffer ids(std::size_t(N) * sizeof(int)), weights(std::size_t(N) * sizeof(float));
  DeviceBuffer latent_in(std::size_t(B) * latent * sizeof(float));
  DeviceBuffer latent_out(std::size_t(B) * latent * sizeof(float));
  std::vector<float> host_latent = rd.latent;
  if (mxfp8) HostQuantize(host_latent);
  ids.Upload(rd.ids.data(), rd.ids.size() * sizeof(int));
  weights.Upload(rd.weights.data(), rd.weights.size() * sizeof(float));
  latent_in.Upload(host_latent.data(), host_latent.size() * sizeof(float));
  DeviceBuffer workspace(nc_grouped_moe_workspace_bytes(B, topk, E, latent, expert_dim));
  GroupedMoeCall call{};
  call.experts = dw.ptr();
  call.route_ids = static_cast<const int*>(ids.ptr);
  call.route_weights = static_cast<const float*>(weights.ptr);
  call.latent_in = static_cast<const float*>(latent_in.ptr);
  call.latent_out = static_cast<float*>(latent_out.ptr);
  call.workspace = workspace.ptr;
  call.B = B;
  call.topk = topk;
  call.expert_count = E;
  call.latent = latent;
  call.expert_dim = expert_dim;
  call.relu_clamp = 4.f;
  call.mxfp8_rounding = mxfp8 ? 1 : 0;
  const int warmups = timed ? 2 : 0;
  for (int i = 0; i < warmups; ++i) CheckCall(nc_grouped_moe(0, &call), "grouped warmup");
  const std::vector<double> samples = [&]() {
    std::vector<double> v;
    const int count = timed ? iters : 1;
    for (int i = 0; i < count; ++i) {
      CheckRuntime(RuntimeSynchronize(), "pre-sync");
      const auto start = std::chrono::steady_clock::now();
      CheckCall(nc_grouped_moe(0, &call), "grouped moe");
      CheckRuntime(RuntimeSynchronize(), "post-sync");
      const auto stop = std::chrono::steady_clock::now();
      v.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
    }
    return v;
  }();
  RunResult result;
  result.out.resize(std::size_t(B) * latent);
  latent_out.Download(result.out.data(), result.out.size() * sizeof(float));
  result.ms = samples.empty() ? 0.0 : samples[samples.size() / 2];
  return result;
}

void CompareAndReport(const std::string& name, const std::vector<float>& got,
                      const std::vector<float>& expected) {
  if (got.size() != expected.size()) throw std::runtime_error("size mismatch");
  float max_abs = 0.f, ref_max = 0.f;
  double err2 = 0.0, ref2 = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (!std::isfinite(got[i])) throw std::runtime_error(name + ": non-finite output");
    const float d = std::fabs(got[i] - expected[i]);
    max_abs = std::max(max_abs, d);
    ref_max = std::max(ref_max, std::fabs(expected[i]));
    err2 += double(d) * d;
    ref2 += double(expected[i]) * expected[i];
  }
  const float rel_l2 = ref2 > 0.0 ? float(std::sqrt(err2 / ref2)) : 0.f;
  const float tol_abs = 0.02f * std::max(1.f, ref_max);
  std::cout << (rel_l2 <= 0.02f && max_abs <= tol_abs ? "PASS " : "FAIL ") << name
            << " max_abs=" << max_abs << " ref_max=" << ref_max << " rel_l2=" << rel_l2 << "\n";
  if (rel_l2 > 0.02f || max_abs > tol_abs)
    throw std::runtime_error(name + ": numerical tolerance exceeded");
}

void TestCorrectness(const std::string& name, int B, int topk, int E, int latent,
                     int expert_dim, const std::string& mode, bool mxfp8, bool oracle,
                     std::uint32_t seed) {
  const auto h = MakeHostWeights(E, latent, expert_dim, seed);
  const auto dw = DeviceWeights(h);
  const auto rd = MakeRouteData(B, topk, E, latent, mode, seed + 17);
  const auto got = RunGrouped(dw, rd, B, topk, latent, expert_dim, mxfp8, 1, false);
  const std::string label = name + " B=" + std::to_string(B) + " topk=" + std::to_string(topk) +
                            " E=" + std::to_string(E) + " L=" + std::to_string(latent) +
                            " D=" + std::to_string(expert_dim) + " mode=" + mode +
                            " mxfp8=" + std::to_string(int(mxfp8));
  if (oracle) {
    const auto expected = ScalarOracle(h, rd.ids, rd.weights, rd.latent, B, topk, 4.f, mxfp8);
    CompareAndReport(label, got.out, expected);
  } else {
    std::cout << "INFO " << label << " (timing-only, oracle skipped)\n";
  }
}

void BenchRealShape(int B, int iters, bool mxfp8) {
  constexpr int topk = 10, E = 512, latent = 768, expert_dim = 4096;
  static DeviceWeights* cached = nullptr;
  static int cached_E = 0;
  if (cached == nullptr || cached_E != E) {
    const auto start = std::chrono::steady_clock::now();
    cached = new DeviceWeights(E, latent, expert_dim);
    const auto stop = std::chrono::steady_clock::now();
    (void)CheckedWeightBytes(E, latent, expert_dim);
    cached_E = E;
    std::cout << "INFO allocated real-shape weights E=" << E << " L=" << latent
              << " D=" << expert_dim << " in "
              << std::chrono::duration<double>(stop - start).count() << " s\n";
  }
  const auto rd = MakeRouteData(B, topk, E, latent, "uniform", 1234 + B);
  const auto r = RunGrouped(*cached, rd, B, topk, latent, expert_dim, mxfp8, iters, true);
  const int N = B * topk;
  const double flops = 4.0 * double(N) * double(latent) * double(expert_dim);
  const double gflops = flops / (r.ms * 1e6);
  std::cout << "BENCH B=" << B << " topk=" << topk << " E=" << E << " L=" << latent
            << " D=" << expert_dim << " mxfp8=" << int(mxfp8) << " median_ms=" << r.ms
            << " useful_gflops=" << gflops << "\n";
}
}  // namespace

int main(int argc, char** argv) {
  try {
    CheckRuntime(RuntimeSetDevice(0), "set device");
    std::string mode = "all";
    if (argc > 1) mode = argv[1];
    const bool do_correct = mode == "all" || mode == "correctness";
    const bool do_bench = mode == "all" || mode == "bench";
    if (do_correct) {
      TestCorrectness("small", 1, 4, 16, 64, 128, "uniform", true, true, 11);
      TestCorrectness("small", 1, 4, 16, 64, 128, "empty", true, true, 12);
      TestCorrectness("small", 16, 10, 32, 128, 256, "uniform", true, true, 13);
      TestCorrectness("small", 16, 10, 32, 128, 256, "skewed", false, true, 14);
      TestCorrectness("small", 64, 10, 512, 128, 256, "uniform", true, true, 15);
      TestCorrectness("small", 64, 10, 512, 128, 256, "empty", true, true, 16);
      TestCorrectness("small", 256, 10, 512, 128, 256, "uniform", true, true, 17);
      TestCorrectness("small", 256, 10, 512, 128, 256, "skewed", true, true, 18);
      TestCorrectness("small", 256, 10, 512, 128, 256, "single", false, true, 19);
      TestCorrectness("realshape", 1, 10, 16, 768, 4096, "empty", true, true, 21);
      TestCorrectness("realshape", 16, 10, 16, 768, 4096, "uniform", true, true, 22);
      TestCorrectness("realshape", 64, 10, 16, 768, 4096, "skewed", true, true, 23);
    }
    if (do_bench) {
      std::vector<int> bench_bs = {1, 16, 64, 256, 512, 1024};
      bool bench_mxfp8 = true;
      if (argc > 2) bench_bs = {std::stoi(argv[2])};
      if (argc > 3) bench_mxfp8 = std::stoi(argv[3]) != 0;
      for (int B : bench_bs) BenchRealShape(B, 5, bench_mxfp8);
    }
    std::cout << "ALL GROUPED MOE MICROBENCH TESTS COMPLETED\n";
    CheckRuntime(RuntimeSynchronize(), "final sync");
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << "\n";
    return 1;
  }
  return 0;
}
