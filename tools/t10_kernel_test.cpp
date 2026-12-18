#include "device_kernels.hpp"

#if defined(PREFILL_CUDA)
#include <cuda_runtime.h>
using RuntimeError = cudaError_t;
constexpr RuntimeError kRuntimeSuccess = cudaSuccess;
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
inline const char* RuntimeErrorString(RuntimeError status) { return cudaGetErrorString(status); }
#else
#include <hip/hip_runtime.h>
using RuntimeError = hipError_t;
constexpr RuntimeError kRuntimeSuccess = hipSuccess;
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
inline const char* RuntimeErrorString(RuntimeError status) { return hipGetErrorString(status); }
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

using nemochonk::gpu::Call;
using nemochonk::gpu::Op;
extern "C" int nc_launch(int ordinal, int opcode, const Call* call);

namespace {
void CheckRuntime(RuntimeError status, const char* what) {
  if (status != kRuntimeSuccess)
    throw std::runtime_error(std::string(what) + ": " + RuntimeErrorString(status));
}
void CheckLaunch(int status) {
  if (status != 0) throw std::runtime_error("kernel launch failed: " + std::to_string(status));
}
struct DeviceBuffer {
  void* ptr{};
  std::size_t bytes{};
  explicit DeviceBuffer(std::size_t n) : bytes(n) {
    CheckRuntime(RuntimeMalloc(&ptr, n), "device malloc");
  }
  ~DeviceBuffer() {
    if (ptr != nullptr) CheckRuntime(RuntimeFree(ptr), "device free");
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  void Upload(const void* src, std::size_t n) {
    if (n > bytes) throw std::runtime_error("upload too large");
    CheckRuntime(RuntimeUpload(ptr, src, n), "device upload");
  }
  void Download(void* dst, std::size_t n) {
    if (n > bytes) throw std::runtime_error("download too large");
    CheckRuntime(RuntimeDownload(dst, ptr, n), "device download");
  }
};
void Run(Op op, std::initializer_list<void*> pointers,
         std::initializer_list<std::int64_t> dims = {},
         std::initializer_list<float> scalars = {}) {
  if (pointers.size() > 12 || dims.size() > 8 || scalars.size() > 4)
    throw std::runtime_error("invalid kernel call");
  Call call{};
  std::ranges::copy(pointers, call.p);
  std::ranges::copy(dims, call.n);
  std::ranges::copy(scalars, call.f);
  CheckLaunch(nc_launch(0, int(op), &call));
}
std::uint16_t Bf16Bits(float x) {
  std::uint32_t bits{};
  std::memcpy(&bits, &x, 4);
  bits += 0x8000u + ((bits >> 16) & 1u);
  return static_cast<std::uint16_t>(bits >> 16);
}
float MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) throw std::runtime_error("size mismatch");
  float best = 0.f;
  for (std::size_t i = 0; i < a.size(); ++i) best = std::max(best, std::fabs(a[i] - b[i]));
  return best;
}
float MaxAbs(const std::vector<float>& a) {
  float best = 0.f;
  for (const float v : a) best = std::max(best, std::fabs(v));
  return best;
}
void RequireClose(const std::vector<float>& got, const std::vector<float>& ref,
                  float tol, const char* what) {
  const float diff = MaxAbsDiff(got, ref);
  const float limit = tol * (1.f + std::max(MaxAbs(got), MaxAbs(ref)));
  if (!(diff <= limit)) {
    std::cerr << "FAIL " << what << " max_abs_diff=" << diff << " limit=" << limit << "\n";
    throw std::runtime_error(what);
  }
  std::cout << "PASS " << what << " max_abs_diff=" << diff << "\n";
}

void TestGemvBatch() {
  for (const int cols : {64, 35}) {
    constexpr int rows = 23;
    constexpr int max_batch = 8;
    std::mt19937 rng(850 + cols);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<std::uint16_t> w(std::size_t(rows) * cols);
    std::vector<float> x(std::size_t(max_batch) * cols);
    for (auto& v : w) v = Bf16Bits(dist(rng));
    for (auto& v : x) v = dist(rng);
    DeviceBuffer dw(w.size() * 2), dx(x.size() * 4), dy(std::size_t(max_batch) * rows * 4);
    DeviceBuffer dref(std::size_t(max_batch) * rows * 4);
    dw.Upload(w.data(), w.size() * 2);
    dx.Upload(x.data(), x.size() * 4);
    for (int batch = 1; batch <= max_batch; ++batch) {
      Run(Op::kGemvBatch, {dw.ptr, dx.ptr, dy.ptr, nullptr}, {rows, cols, batch});
      for (int b = 0; b < batch; ++b)
        Run(Op::kGemv, {dw.ptr, static_cast<float*>(dx.ptr) + std::size_t(b) * cols,
                        static_cast<float*>(dref.ptr) + std::size_t(b) * rows, nullptr},
            {rows, cols});
      std::vector<float> got(std::size_t(batch) * rows), ref(got.size());
      dy.Download(got.data(), got.size() * 4);
      dref.Download(ref.data(), ref.size() * 4);
      const std::string label = "gemv_batch cols=" + std::to_string(cols) +
                                " B=" + std::to_string(batch);
      RequireClose(got, ref, 1e-6f, label.c_str());
    }
  }
}
constexpr float kE2m1[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                            -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
void TestExpert() {
  for (bool down : {false, true}) {
    constexpr int rows = 37, cols = 1024, slots = 3, experts = 4;
    const int cols_extra = cols;
    std::mt19937 rng(860 + int(down));
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> scale_dist(120, 132);
    DeviceBuffer up(experts * rows * (cols_extra / 2));
    DeviceBuffer up_scale(experts * rows * (cols_extra / 32));
    DeviceBuffer dp(experts * rows * (cols_extra / 2));
    DeviceBuffer dp_scale(experts * rows * (cols_extra / 32));
    DeviceBuffer table(experts * sizeof(nemochonk::gpu::ExpertPtrs));
    std::vector<std::uint8_t> h_up(up.bytes), h_us(up_scale.bytes);
    std::vector<std::uint8_t> h_dp(dp.bytes), h_ds(dp_scale.bytes);
    for (auto& v : h_up) v = std::uint8_t(byte_dist(rng));
    for (auto& v : h_dp) v = std::uint8_t(byte_dist(rng));
    for (auto& v : h_us) v = std::uint8_t(scale_dist(rng));
    for (auto& v : h_ds) v = std::uint8_t(scale_dist(rng));
    up.Upload(h_up.data(), h_up.size());
    up_scale.Upload(h_us.data(), h_us.size());
    dp.Upload(h_dp.data(), h_dp.size());
    dp_scale.Upload(h_ds.data(), h_ds.size());
    const std::size_t wrow = std::size_t(rows) * (cols_extra / 2);
    const std::size_t srow = std::size_t(rows) * (cols_extra / 32);
    std::vector<nemochonk::gpu::ExpertPtrs> host_table(experts);
    for (int e = 0; e < experts; ++e) {
      host_table[e].up = static_cast<const std::uint8_t*>(up.ptr) + std::size_t(e) * wrow;
      host_table[e].up_scale = static_cast<const std::uint8_t*>(up_scale.ptr) + std::size_t(e) * srow;
      host_table[e].down = static_cast<const std::uint8_t*>(dp.ptr) + std::size_t(e) * wrow;
      host_table[e].down_scale = static_cast<const std::uint8_t*>(dp_scale.ptr) + std::size_t(e) * srow;
    }
    table.Upload(host_table.data(), host_table.size() * sizeof(nemochonk::gpu::ExpertPtrs));
    std::vector<int> ids{2, 0, 3};
    std::vector<float> x(std::size_t(down ? slots : 1) * cols_extra);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    for (auto& v : x) v = dist(rng);
    DeviceBuffer dids(ids.size() * 4), dx(x.size() * 4), dout(slots * rows * 4);
    dids.Upload(ids.data(), ids.size() * 4);
    dx.Upload(x.data(), x.size() * 4);
    const float clamp = 16.f;
    Run(down ? Op::kExpertDown : Op::kExpertUp,
        {table.ptr, dids.ptr, dx.ptr, dout.ptr},
        {rows, cols_extra, slots}, {clamp});
    std::vector<float> got(slots * rows);
    dout.Download(got.data(), got.size() * 4);
    const std::uint8_t* wbuf = down ? h_dp.data() : h_up.data();
    const std::uint8_t* sbuf = down ? h_ds.data() : h_us.data();
    std::vector<float> ref(got.size());
    for (int s = 0; s < slots; ++s) {
      const int e = ids[s];
      const float* xs = x.data() + std::size_t(down ? s : 0) * cols_extra;
      for (int r = 0; r < rows; ++r) {
        const std::uint8_t* wr = wbuf + std::size_t(e) * wrow + std::size_t(r) * (cols_extra / 2);
        const std::uint8_t* sr = sbuf + std::size_t(e) * srow + std::size_t(r) * (cols_extra / 32);
        float sum = 0.f;
        for (int i = 0; i < cols_extra / 2; ++i) {
          const std::uint32_t bits = std::uint32_t(sr[i >> 4]) << 23;
          float scale{};
          std::memcpy(&scale, &bits, 4);
          const std::uint8_t byte = wr[i];
          sum = std::fmaf(kE2m1[byte & 15] * scale, xs[2 * i], sum);
          sum = std::fmaf(kE2m1[byte >> 4] * scale, xs[2 * i + 1], sum);
        }
        if (!down) {
          const float v = std::max(0.f, clamp * std::tanh(sum / clamp));
          sum = v * v;
        }
        ref[std::size_t(s) * rows + r] = sum;
      }
    }
    const std::string label = down ? "expert_down" : "expert_up";
    RequireClose(got, ref, 1e-5f, label.c_str());
  }
}
void TestConvBatch() {
  for (int B : {1, 2, 5}) {
    constexpr int W = 24, taps = 4;
    std::mt19937 rng(100 + B);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<float> x(std::size_t(B) * W), hist(std::size_t(W) * (taps - 1));
    std::vector<std::uint16_t> w(std::size_t(W) * taps);
    for (auto& v : x) v = dist(rng);
    for (auto& v : hist) v = dist(rng);
    for (auto& v : w) v = Bf16Bits(dist(rng));
    DeviceBuffer dx(std::size_t(B) * W * 4), dx_ref(std::size_t(B) * W * 4);
    DeviceBuffer dh(hist.size() * 4), dh_ref(hist.size() * 4);
    DeviceBuffer dw(w.size() * 2);
    dx.Upload(x.data(), x.size() * 4);
    dx_ref.Upload(x.data(), x.size() * 4);
    dh.Upload(hist.data(), hist.size() * 4);
    dh_ref.Upload(hist.data(), hist.size() * 4);
    dw.Upload(w.data(), w.size() * 2);
    Run(Op::kConvBatch, {dx.ptr, dw.ptr, dh.ptr}, {W, taps, B});
    auto* xr = static_cast<float*>(dx_ref.ptr);
    for (int b = 0; b < B; ++b)
      Run(Op::kConv, {xr + std::size_t(b) * W, dw.ptr, dh_ref.ptr}, {W, taps});
    std::vector<float> got(std::size_t(B) * W), ref(std::size_t(B) * W);
    std::vector<float> hist_got(hist.size()), hist_ref(hist.size());
    dx.Download(got.data(), got.size() * 4);
    dx_ref.Download(ref.data(), ref.size() * 4);
    dh.Download(hist_got.data(), hist_got.size() * 4);
    dh_ref.Download(hist_ref.data(), hist_ref.size() * 4);
    const float scale = 1.f + std::max(MaxAbs(got), MaxAbs(ref));
    const float diff = std::max(MaxAbsDiff(got, ref), MaxAbsDiff(hist_got, hist_ref));
    if (!(diff <= 1e-6f * scale))
      throw std::runtime_error("conv_batch mismatch B=" + std::to_string(B));
    std::cout << "PASS conv_batch B=" << B << " max_abs_diff=" << diff << "\n";
  }
}

void TestGdpChunk() {
  constexpr int kd = 128, vd = 64, steps = 3, heads = 2;
  for (int B : {1, 3}) {
    std::mt19937 rng(200 + B);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<float> q(std::size_t(B) * heads * kd), k(std::size_t(B) * heads * steps * kd);
    std::vector<float> v(std::size_t(B) * heads * steps * vd), beta(std::size_t(B) * heads * steps);
    std::vector<float> decay(std::size_t(B) * heads);
    std::vector<float> state(std::size_t(heads) * vd * kd), mix(std::size_t(B) * heads * vd);
    std::vector<std::uint16_t> a_log(heads), dt_bias(heads);
    for (auto& x : q) x = dist(rng);
    for (auto& x : k) x = dist(rng) * 0.2f;
    for (auto& x : v) x = dist(rng);
    for (auto& x : beta) x = dist(rng);
    for (auto& x : decay) x = dist(rng);
    for (auto& x : state) x = dist(rng) * 0.1f;
    for (int h = 0; h < heads; ++h) {
      a_log[h] = Bf16Bits(-0.2f - 0.3f * h);
      dt_bias[h] = Bf16Bits(-0.5f + 0.2f * h);
    }
    DeviceBuffer dq(q.size() * 4), dk(k.size() * 4), dv(v.size() * 4);
    DeviceBuffer dbeta(beta.size() * 4), ddecay(decay.size() * 4);
    DeviceBuffer dmix(mix.size() * 4), dstate(state.size() * 4), dstate_ref(state.size() * 4);
    DeviceBuffer da(a_log.size() * 2), ddb(dt_bias.size() * 2);
    dq.Upload(q.data(), q.size() * 4);
    dk.Upload(k.data(), k.size() * 4);
    dv.Upload(v.data(), v.size() * 4);
    dbeta.Upload(beta.data(), beta.size() * 4);
    ddecay.Upload(decay.data(), decay.size() * 4);
    dstate.Upload(state.data(), state.size() * 4);
    dstate_ref.Upload(state.data(), state.size() * 4);
    da.Upload(a_log.data(), a_log.size() * 2);
    ddb.Upload(dt_bias.data(), dt_bias.size() * 2);
    Run(Op::kGdpChunk, {dq.ptr, dk.ptr, dv.ptr, dbeta.ptr, ddecay.ptr, dmix.ptr,
                        dstate.ptr, da.ptr, ddb.ptr},
        {kd, vd, steps, heads, B});
    std::vector<float> mix_ref(mix.size());
    auto* qf = static_cast<float*>(dq.ptr);
    auto* kf = static_cast<float*>(dk.ptr);
    auto* vf = static_cast<float*>(dv.ptr);
    auto* bf = static_cast<float*>(dbeta.ptr);
    auto* df = static_cast<float*>(ddecay.ptr);
    for (int t = 0; t < B; ++t) {
      const std::size_t qoff = std::size_t(t) * heads * kd;
      const std::size_t koff = std::size_t(t) * heads * steps * kd;
      const std::size_t voff = std::size_t(t) * heads * steps * vd;
      const std::size_t boff = std::size_t(t) * heads * steps;
      const std::size_t doff = std::size_t(t) * heads;
      const std::size_t moff = std::size_t(t) * heads * vd;
      DeviceBuffer dmix_t(heads * vd * 4);
      Run(Op::kGdp, {qf + qoff, kf + koff, vf + voff, bf + boff, df + doff,
                     dmix_t.ptr, dstate_ref.ptr, da.ptr, ddb.ptr},
          {kd, vd, steps, heads});
      dmix_t.Download(&mix_ref[moff], std::size_t(heads) * vd * 4);
    }
    std::vector<float> mix_got(mix.size()), state_got(state.size()), state_ref(state.size());
    dmix.Download(mix_got.data(), mix_got.size() * 4);
    dstate.Download(state_got.data(), state_got.size() * 4);
    dstate_ref.Download(state_ref.data(), state_ref.size() * 4);
    RequireClose(mix_got, mix_ref, 1e-5f, ("gdp_chunk mix B=" + std::to_string(B)).c_str());
    RequireClose(state_got, state_ref, 1e-5f, ("gdp_chunk state B=" + std::to_string(B)).c_str());
  }
}

void TestGatedRmsBatch() {
  constexpr int width = 64, heads = 3, B = 4;
  std::mt19937 rng(303);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  std::vector<float> x(std::size_t(B) * heads * width), gate(x.size());
  std::vector<std::uint16_t> w(heads * width);
  for (auto& v : x) v = dist(rng);
  for (auto& v : gate) v = dist(rng);
  for (auto& v : w) v = Bf16Bits(dist(rng));
  DeviceBuffer dx(x.size() * 4), dgate(gate.size() * 4), dw(w.size() * 2);
  dx.Upload(x.data(), x.size() * 4);
  dgate.Upload(gate.data(), gate.size() * 4);
  dw.Upload(w.data(), w.size() * 2);
  Run(Op::kGatedRmsBatch, {dx.ptr, dgate.ptr, dw.ptr}, {width, heads, B}, {1e-6f});
  std::vector<float> got(x.size());
  dx.Download(got.data(), got.size() * 4);
  std::vector<float> ref(x.size());
  for (int t = 0; t < B; ++t) {
    const std::size_t off = std::size_t(t) * heads * width;
    DeviceBuffer sx(heads * width * 4), sg(heads * width * 4);
    sx.Upload(&x[off], heads * width * 4);
    sg.Upload(&gate[off], heads * width * 4);
    Run(Op::kGatedRms, {sx.ptr, sg.ptr, dw.ptr}, {width, heads}, {1e-6f});
    sx.Download(&ref[off], heads * width * 4);
  }
  RequireClose(got, ref, 1e-5f, "gated_rms_batch");
}

void TestCacheWriteBatch() {
  constexpr int head_dim = 256, parts = 2, kv_row = 528, B = 3, base = 4, rows = 16;
  std::mt19937 rng(404);
  std::uniform_real_distribution<float> dist(-2.f, 2.f);
  std::vector<float> k(B * head_dim), v(B * head_dim);
  for (auto& x : k) x = dist(rng);
  for (auto& x : v) x = dist(rng);
  std::vector<std::uint8_t> kv_got(rows * kv_row, 0), kv_ref(rows * kv_row, 0);
  DeviceBuffer dk(k.size() * 4), dv(v.size() * 4), dkv(rows * kv_row);
  dk.Upload(k.data(), k.size() * 4);
  dv.Upload(v.data(), v.size() * 4);
  dkv.Upload(kv_got.data(), kv_got.size());
  Run(Op::kCacheWrite, {dk.ptr, dv.ptr, dkv.ptr},
      {head_dim, parts, kv_row, 0, B, base});
  dkv.Download(kv_got.data(), kv_got.size());
  DeviceBuffer dkv_ref(rows * kv_row);
  dkv_ref.Upload(kv_ref.data(), kv_ref.size());
  auto* kf = static_cast<float*>(dk.ptr);
  auto* vf = static_cast<float*>(dv.ptr);
  for (int t = 0; t < B; ++t)
    Run(Op::kCacheWrite, {kf + std::size_t(t) * head_dim, vf + std::size_t(t) * head_dim,
                          dkv_ref.ptr},
        {head_dim, parts, kv_row, base + t});
  dkv_ref.Download(kv_ref.data(), kv_ref.size());
  if (kv_got != kv_ref) throw std::runtime_error("cache_write KV batch mismatch");
  std::cout << "PASS cache_write KV batch exact\n";

  constexpr int index_dim = 128, index_row = 132;
  std::vector<float> ik(B * index_dim);
  for (auto& x : ik) x = dist(rng);
  std::vector<std::uint8_t> index_got(rows * index_row, 0), index_ref(rows * index_row, 0);
  DeviceBuffer dik(ik.size() * 4), didx(rows * index_row), didx_ref(rows * index_row);
  dik.Upload(ik.data(), ik.size() * 4);
  didx.Upload(index_got.data(), index_got.size());
  didx_ref.Upload(index_ref.data(), index_ref.size());
  Run(Op::kCacheWrite, {dik.ptr, nullptr, didx.ptr},
      {index_dim, 1, index_row, 0, B, base}, {1e-10f});
  didx.Download(index_got.data(), index_got.size());
  auto* ikf = static_cast<float*>(dik.ptr);
  for (int t = 0; t < B; ++t)
    Run(Op::kCacheWrite, {ikf + std::size_t(t) * index_dim, nullptr, didx_ref.ptr},
        {index_dim, 1, index_row, base + t}, {1e-10f});
  didx_ref.Download(index_ref.data(), index_ref.size());
  if (index_got != index_ref) throw std::runtime_error("cache_write index batch mismatch");
  std::cout << "PASS cache_write index batch exact\n";
}

std::vector<std::uint8_t> MakeIndexCache(int rows, int width, int stride, std::mt19937& rng) {
  std::vector<std::uint8_t> cache(std::size_t(rows) * stride, 0);
  std::uniform_int_distribution<int> byte_dist(0, 254);
  const float scale_choices[4] = {0.25f, 0.5f, 1.f, 2.f};
  for (int r = 0; r < rows; ++r) {
    auto* row = cache.data() + std::size_t(r) * stride;
    for (int i = 0; i < width; ++i) {
      int b = byte_dist(rng);
      if (b == 0x7f) b = 0x7e;
      row[i] = static_cast<std::uint8_t>(b);
    }
    const float scale = scale_choices[rng() % 4];
    std::memcpy(row + width, &scale, sizeof(scale));
  }
  return cache;
}

void TestIndexScoreBatch() {
  constexpr int heads = 4, width = 128, stride = 132, B = 4, base = 6, score_stride = 64;
  constexpr int rows = 32;
  std::mt19937 rng(505);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  auto index_cache = MakeIndexCache(rows, width, stride, rng);
  std::vector<float> iq(B * heads * width), iw(B * heads);
  for (auto& x : iq) x = dist(rng);
  for (auto& x : iw) x = dist(rng);
  DeviceBuffer dcache(index_cache.size()), diq(iq.size() * 4), diw(iw.size() * 4);
  DeviceBuffer dscores(B * score_stride * 4);
  dcache.Upload(index_cache.data(), index_cache.size());
  diq.Upload(iq.data(), iq.size() * 4);
  diw.Upload(iw.data(), iw.size() * 4);
  Run(Op::kIndexScoreBatch, {diq.ptr, diw.ptr, dcache.ptr, dscores.ptr},
      {heads, width, stride, score_stride, B, base});
  std::vector<float> scores(B * score_stride, 0.f);
  dscores.Download(scores.data(), scores.size() * 4);
  auto* iqf = static_cast<float*>(diq.ptr);
  auto* iwf = static_cast<float*>(diw.ptr);
  for (int t = 0; t < B; ++t) {
    const int len = base + t + 1;
    DeviceBuffer ids(len * 4);
    DeviceBuffer single(len * 4);
    Run(Op::kIndexScore, {iqf + std::size_t(t) * heads * width,
                          iwf + std::size_t(t) * heads, dcache.ptr, single.ptr, ids.ptr},
        {heads, width, stride, len});
    std::vector<float> ref(len);
    single.Download(ref.data(), len * 4);
    std::vector<float> got(scores.begin() + std::size_t(t) * score_stride,
                           scores.begin() + std::size_t(t) * score_stride + len);
    RequireClose(got, ref, 2e-5f, ("index_score_batch token=" + std::to_string(t)).c_str());
  }
}

void TestTopKBatch() {
  constexpr int topk = 2048, stride = 4096, B = 3, base = 2049;
  std::mt19937 rng(606);
  std::uniform_real_distribution<float> dist(-4.f, 4.f);
  std::vector<float> scores(B * stride, 0.f);
  for (int b = 0; b < B; ++b) {
    const int len = base + b + 1;
    if (b == 0) {
      for (int i = 0; i < len; ++i) scores[std::size_t(b) * stride + i] = dist(rng);
    } else if (b == 1) {
      for (int i = 0; i < len; ++i)
        scores[std::size_t(b) * stride + i] = float(int(rng() % 200) - 100) * 0.125f;
    } else {
      for (int i = 0; i < len; ++i) scores[std::size_t(b) * stride + i] = 0.5f;
    }
  }
  DeviceBuffer dscores(scores.size() * 4), dids(B * topk * 4);
  dscores.Upload(scores.data(), scores.size() * 4);
  Run(Op::kTopKBatch, {dscores.ptr, dids.ptr}, {topk, stride, B, base});
  std::vector<int> ids(B * topk);
  dids.Download(ids.data(), ids.size() * 4);
  for (int b = 0; b < B; ++b) {
    const int len = base + b + 1;
    const float* row = scores.data() + std::size_t(b) * stride;
    std::vector<float> sorted_scores(row, row + len);
    std::sort(sorted_scores.begin(), sorted_scores.end(), std::greater<float>());
    const float threshold = sorted_scores[topk - 1];
    const int greater = int(std::count_if(row, row + len, [&](float v) { return v > threshold; }));
    const int equal = int(std::count_if(row, row + len, [&](float v) { return v == threshold; }));
    std::vector<char> seen(len, 0);
    int selected_greater = 0, selected_equal = 0;
    int prev_id = -1;
    float prev_score = 0.f;
    for (int j = 0; j < topk; ++j) {
      const int id = ids[std::size_t(b) * topk + j];
      if (id < 0 || id >= len) throw std::runtime_error("topk id out of range");
      if (seen[id]) throw std::runtime_error("topk duplicate id");
      seen[id] = 1;
      const float score = row[id];
      if (score < threshold) throw std::runtime_error("topk selected below threshold");
      if (score > threshold) ++selected_greater;
      if (score == threshold) ++selected_equal;
      if (j > 0 && (prev_score < score || (prev_score == score && prev_id > id)))
        throw std::runtime_error("topk output order mismatch");
      prev_id = id;
      prev_score = score;
    }
    if (selected_greater != greater || selected_equal != topk - greater || greater + equal < topk)
      throw std::runtime_error("topk score multiset mismatch");
    for (int i = 0; i < len; ++i)
      if (row[i] > threshold && !seen[i])
        throw std::runtime_error("topk dropped score above threshold");
    std::cout << "PASS topk_batch token=" << b << " len=" << len
              << " threshold=" << threshold << " greater=" << greater
              << " equal=" << equal << "\n";
  }
}

std::vector<std::uint8_t> MakeKvCache(int rows, int width, int stride, std::mt19937& rng) {
  std::vector<std::uint8_t> cache(std::size_t(rows) * stride, 0);
  std::uniform_int_distribution<int> byte_dist(0, 254);
  const float scale_choices[4] = {0.125f, 0.25f, 0.5f, 1.f};
  for (int r = 0; r < rows; ++r) {
    auto* row = cache.data() + std::size_t(r) * stride;
    for (int i = 0; i < 2 * width; ++i) {
      int b = byte_dist(rng);
      if (b == 0x7f) b = 0x7e;
      row[i] = static_cast<std::uint8_t>(b);
    }
    for (int s = 0; s < 4; ++s) {
      const float scale = scale_choices[rng() % 4];
      std::memcpy(row + 2 * width + std::size_t(s) * sizeof(float), &scale, sizeof(scale));
    }
  }
  return cache;
}

void TestAttentionBatch(int base, int B, bool use_topk_ids) {
  constexpr int width = 256, stride = 528, heads = 2, topk = 2048;
  const int rows = base + B;
  std::mt19937 rng(707 + base);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  auto kv_cache = MakeKvCache(rows, width, stride, rng);
  std::vector<float> q(std::size_t(B) * heads * width);
  for (auto& x : q) x = dist(rng);
  std::vector<int> selected(B * topk, 0);
  for (int b = 0; b < B; ++b) {
    const int len = base + b + 1;
    for (int j = 0; j < topk; ++j) {
      if (!use_topk_ids) selected[std::size_t(b) * topk + j] = 0;
      else selected[std::size_t(b) * topk + j] = (b % 2 == 0) ? j : (len - 1 - j) % len;
    }
  }
  DeviceBuffer dcache(kv_cache.size()), dq(q.size() * 4), dmix(std::size_t(B) * heads * width * 4);
  DeviceBuffer dsid(selected.size() * 4);
  dcache.Upload(kv_cache.data(), kv_cache.size());
  dq.Upload(q.data(), q.size() * 4);
  dsid.Upload(selected.data(), selected.size() * 4);
  Run(Op::kAttentionBatch, {dq.ptr, dcache.ptr, dsid.ptr, dmix.ptr},
      {width, stride, heads, B, base, topk});
  std::vector<float> got(std::size_t(B) * heads * width);
  dmix.Download(got.data(), got.size() * 4);
  std::vector<float> ref(got.size());
  for (int b = 0; b < B; ++b) {
    const int len = base + b + 1;
    const int selected_count = std::min(len, topk);
    DeviceBuffer dids(selected_count * 4), dattn(heads * selected_count * 4);
    if (use_topk_ids) {
      dids.Upload(&selected[std::size_t(b) * topk], selected_count * 4);
    } else {
      std::vector<int> identity(selected_count);
      for (int j = 0; j < selected_count; ++j) identity[j] = j;
      dids.Upload(identity.data(), identity.size() * 4);
    }
    DeviceBuffer single_q(heads * width * 4), single_mix(heads * width * 4);
    single_q.Upload(q.data() + std::size_t(b) * heads * width, heads * width * 4);
    Run(Op::kAttentionScore, {single_q.ptr, dcache.ptr, dids.ptr, dattn.ptr},
        {width, selected_count, stride, heads});
    Run(Op::kSoftmax, {dattn.ptr}, {selected_count, heads});
    Run(Op::kAttentionValue, {dattn.ptr, dcache.ptr, dids.ptr, single_mix.ptr},
        {width, selected_count, stride, heads});
    single_mix.Download(&ref[std::size_t(b) * heads * width], heads * width * 4);
  }
  const std::string label = std::string("attention_batch base=") + std::to_string(base) +
      " B=" + std::to_string(B) + (use_topk_ids ? " topk" : " identity");
  RequireClose(got, ref, 5e-4f, label.c_str());
}
}  // namespace

int main() {
  try {
    CheckRuntime(RuntimeSetDevice(0), "set device");
    TestGemvBatch();
    TestExpert();
    TestConvBatch();
    TestGdpChunk();
    TestGatedRmsBatch();
    TestCacheWriteBatch();
    TestIndexScoreBatch();
    TestTopKBatch();
    TestAttentionBatch(100, 3, false);
    TestAttentionBatch(2048, 2, true);
    CheckRuntime(RuntimeSynchronize(), "device synchronize");
    std::cout << "ALL T10 KERNEL TESTS PASS\n";
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << "\n";
    return 1;
  }
  return 0;
}
