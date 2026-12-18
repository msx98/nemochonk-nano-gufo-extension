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
#define VERIFY_BACKEND "cuda"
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
#define VERIFY_BACKEND "hip"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using nemochonk::gpu::Call;
using nemochonk::gpu::Op;
extern "C" int nc_launch(int ordinal, int opcode, const Call* call);

namespace {
void Check(RuntimeError status, const char* what) {
  if (status != kRuntimeSuccess)
    throw std::runtime_error(std::string(what) + ": " + RuntimeErrorString(status));
}
void Launch(Op op, std::initializer_list<void*> pointers,
            std::initializer_list<std::int64_t> dims) {
  Call call{};
  std::ranges::copy(pointers, call.p);
  std::ranges::copy(dims, call.n);
  const int status = nc_launch(0, int(op), &call);
  if (status != 0) throw std::runtime_error("launch failed status=" + std::to_string(status));
}
struct DeviceBuffer {
  void* ptr{};
  std::size_t bytes{};
  explicit DeviceBuffer(std::size_t n) : bytes(n) { Check(RuntimeMalloc(&ptr, n), "malloc"); }
  ~DeviceBuffer() { if (ptr != nullptr) Check(RuntimeFree(ptr), "free"); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  void Upload(const void* src, std::size_t n) { Check(RuntimeUpload(ptr, src, n), "upload"); }
  void Download(void* dst, std::size_t n) { Check(RuntimeDownload(dst, ptr, n), "download"); }
};
float E4m3(std::uint8_t x) {
  const int e = (x >> 3) & 15, m = x & 7;
  float v = e == 0 ? float(m) * 0.001953125f : std::ldexp(1.f + float(m) / 8.f, e - 7);
  if (e == 15 && m == 7) v = std::nanf("");
  return (x & 128) ? -v : v;
}
std::vector<std::uint8_t> MakeKvCache(int rows, int width, int stride, std::mt19937& rng) {
  std::vector<std::uint8_t> cache(std::size_t(rows) * stride, 0);
  std::uniform_int_distribution<int> byte_dist(0, 254);
  const float scales[4] = {0.125f, 0.25f, 0.5f, 1.f};
  for (int r = 0; r < rows; ++r) {
    auto* row = cache.data() + std::size_t(r) * stride;
    for (int i = 0; i < 2 * width; ++i) {
      int b = byte_dist(rng);
      if (b == 0x7f) b = 0x7e;
      row[i] = static_cast<std::uint8_t>(b);
    }
    for (int s = 0; s < 4; ++s) {
      const float scale = scales[rng() % 4];
      std::memcpy(row + 2 * width + std::size_t(s) * 4, &scale, 4);
    }
  }
  return cache;
}
float MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
  float best = 0.f;
  for (std::size_t i = 0; i < a.size(); ++i) best = std::max(best, std::fabs(a[i] - b[i]));
  return best;
}
float MaxAbs(const std::vector<float>& a) {
  float best = 0.f;
  for (float v : a) best = std::max(best, std::fabs(v));
  return best;
}
void RequireClose(const std::vector<float>& got, const std::vector<float>& ref,
                  float tol, const char* what) {
  bool finite = true;
  for (float v : got) finite = finite && std::isfinite(v);
  const float diff = MaxAbsDiff(got, ref);
  const float limit = tol * (1.f + std::max(MaxAbs(got), MaxAbs(ref)));
  if (!finite || !(diff <= limit)) {
    std::fprintf(stderr, "FAIL backend=%s %s max_abs_diff=%g limit=%g\n",
                 VERIFY_BACKEND, what, diff, limit);
    throw std::runtime_error(what);
  }
  std::printf("PASS backend=%s %s max_abs_diff=%g limit=%g\n",
              VERIFY_BACKEND, what, diff, limit);
}
void VerifyAttentionBatch(int base, int B, bool use_topk_ids) {
  constexpr int kWidth = 256, kStride = 528, kHeads = 16, kTopk = 2048;
  const int rows = base + B;
  std::mt19937 rng(1707 + base + (use_topk_ids ? 5 : 0));
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  auto cache = MakeKvCache(rows, kWidth, kStride, rng);
  std::vector<float> q(std::size_t(B) * kHeads * kWidth);
  for (auto& v : q) v = dist(rng);
  std::vector<int> selected(std::size_t(B) * kTopk, 0);
  for (int b = 0; b < B; ++b) {
    const int len = base + b + 1;
    for (int j = 0; j < kTopk; ++j) {
      if (!use_topk_ids) selected[std::size_t(b) * kTopk + j] = j < len ? j : 0;
      else selected[std::size_t(b) * kTopk + j] = (b % 2 == 0) ? j : (len - 1 - j) % len;
    }
  }
  DeviceBuffer dcache(cache.size()), dq(q.size() * 4), dsid(selected.size() * 4);
  DeviceBuffer dmix(std::size_t(B) * kHeads * kWidth * 4);
  dcache.Upload(cache.data(), cache.size());
  dq.Upload(q.data(), q.size() * 4);
  dsid.Upload(selected.data(), selected.size() * 4);
  Launch(Op::kAttentionBatch, {dq.ptr, dcache.ptr, dsid.ptr, dmix.ptr},
         {kWidth, kStride, kHeads, B, base, kTopk});
  std::vector<float> got(std::size_t(B) * kHeads * kWidth);
  dmix.Download(got.data(), got.size() * 4);
  std::vector<float> ref(got.size(), 0.f);
  for (int b = 0; b < B; ++b) {
    const int len = base + b + 1;
    const int sel = std::min(len, kTopk);
    const bool identity = len <= kTopk;
    std::vector<float> scores(std::size_t(kHeads) * sel);
    for (int h = 0; h < kHeads; ++h) {
      const float* qh = q.data() + (std::size_t(b) * kHeads + h) * kWidth;
      for (int j = 0; j < sel; ++j) {
        const int id = identity ? j : selected[std::size_t(b) * kTopk + j];
        const std::uint8_t* row = cache.data() + std::size_t(id) * kStride;
        const float* scales = reinterpret_cast<const float*>(row + 2 * kWidth);
        float dot = 0.f;
        for (int d = 0; d < kWidth; ++d)
          dot += qh[d] * E4m3(row[d]) * scales[d / 128];
        scores[std::size_t(h) * sel + j] = dot / 16.f;
      }
    }
    for (int h = 0; h < kHeads; ++h) {
      float* sh = scores.data() + std::size_t(h) * sel;
      float mx = *std::max_element(sh, sh + sel);
      float sum = 0.f;
      for (int j = 0; j < sel; ++j) { sh[j] = std::exp(sh[j] - mx); sum += sh[j]; }
      for (int j = 0; j < sel; ++j) sh[j] /= sum;
      float* out = ref.data() + (std::size_t(b) * kHeads + h) * kWidth;
      for (int j = 0; j < sel; ++j) {
        const int id = identity ? j : selected[std::size_t(b) * kTopk + j];
        const std::uint8_t* row = cache.data() + std::size_t(id) * kStride;
        const float* scales = reinterpret_cast<const float*>(row + 2 * kWidth);
        for (int d = 0; d < kWidth; ++d)
          out[d] += sh[j] * E4m3(row[kWidth + d]) * scales[2 + d / 128];
      }
    }
  }
  const std::string label = std::string("attention_mqa16 base=") + std::to_string(base) +
      " B=" + std::to_string(B) + (use_topk_ids ? " topk" : " identity");
  RequireClose(got, ref, 5e-4f, label.c_str());
}
void VerifyDecode(int selected) {
  constexpr int kWidth = 256, kStride = 528, kHeads = 16;
  std::mt19937 rng(1907 + selected);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  auto cache = MakeKvCache(selected, kWidth, kStride, rng);
  std::vector<float> q(kHeads * kWidth);
  for (auto& v : q) v = dist(rng);
  std::vector<int> ids(selected);
  for (int j = 0; j < selected; ++j) ids[j] = (j * 13) % selected;
  std::vector<float> scores(std::size_t(kHeads) * selected, 0.f);
  std::vector<float> weights(scores.size(), 0.f);
  std::vector<float> out(kHeads * kWidth, 0.f);
  DeviceBuffer dcache(cache.size()), dq(q.size() * 4), dids(ids.size() * 4);
  DeviceBuffer dscores(scores.size() * 4), dmix(out.size() * 4);
  dcache.Upload(cache.data(), cache.size());
  dq.Upload(q.data(), q.size() * 4);
  dids.Upload(ids.data(), ids.size() * 4);
  Launch(Op::kAttentionScore, {dq.ptr, dcache.ptr, dids.ptr, dscores.ptr},
         {kWidth, selected, kStride, kHeads});
  Launch(Op::kSoftmax, {dscores.ptr}, {selected, kHeads});
  Launch(Op::kAttentionValue, {dscores.ptr, dcache.ptr, dids.ptr, dmix.ptr},
         {kWidth, selected, kStride, kHeads});
  dscores.Download(scores.data(), scores.size() * 4);
  dmix.Download(out.data(), out.size() * 4);
  std::vector<float> ref_scores(scores.size());
  for (int h = 0; h < kHeads; ++h) {
    float mx = -INFINITY;
    for (int j = 0; j < selected; ++j) {
      const std::uint8_t* row = cache.data() + std::size_t(ids[j]) * kStride;
      const float* scales = reinterpret_cast<const float*>(row + 2 * kWidth);
      float dot = 0.f;
      for (int d = 0; d < kWidth; ++d)
        dot += q[h * kWidth + d] * E4m3(row[d]) * scales[d / 128];
      ref_scores[std::size_t(h) * selected + j] = dot / 16.f;
      mx = std::fmax(mx, ref_scores[std::size_t(h) * selected + j]);
    }
    float sum = 0.f;
    for (int j = 0; j < selected; ++j) {
      float v = std::exp(ref_scores[std::size_t(h) * selected + j] - mx);
      ref_scores[std::size_t(h) * selected + j] = v;
      sum += v;
    }
    for (int j = 0; j < selected; ++j) ref_scores[std::size_t(h) * selected + j] /= sum;
  }
  RequireClose(scores, ref_scores, 5e-4f,
               ("decode_attention_score selected=" + std::to_string(selected)).c_str());
  std::vector<float> ref_out(out.size(), 0.f);
  for (int h = 0; h < kHeads; ++h) {
    for (int j = 0; j < selected; ++j) {
      const std::uint8_t* row = cache.data() + std::size_t(ids[j]) * kStride;
      const float* scales = reinterpret_cast<const float*>(row + 2 * kWidth);
      const float w = ref_scores[std::size_t(h) * selected + j];
      for (int d = 0; d < kWidth; ++d)
        ref_out[h * kWidth + d] += w * E4m3(row[kWidth + d]) * scales[2 + d / 128];
    }
  }
  RequireClose(out, ref_out, 5e-4f,
               ("decode_attention_value selected=" + std::to_string(selected)).c_str());
}

std::vector<std::uint8_t> MakeIndexCache(int rows, int width, int stride, std::mt19937& rng) {
  std::vector<std::uint8_t> cache(std::size_t(rows) * stride, 0);
  std::uniform_int_distribution<int> byte_dist(0, 254);
  const float scales[4] = {0.25f, 0.5f, 1.f, 2.f};
  for (int r = 0; r < rows; ++r) {
    auto* row = cache.data() + std::size_t(r) * stride;
    for (int i = 0; i < width; ++i) {
      int b = byte_dist(rng);
      if (b == 0x7f) b = 0x7e;
      row[i] = static_cast<std::uint8_t>(b);
    }
    const float scale = scales[rng() % 4];
    std::memcpy(row + width, &scale, 4);
  }
  return cache;
}
void IndexRef(const std::uint8_t* cache, int rows, int stride, const float* q,
              const float* w, std::vector<float>& ref) {
  constexpr int kHeads = 4, kWidth = 128;
  ref.assign(rows, 0.f);
  for (int r = 0; r < rows; ++r) {
    const std::uint8_t* row = cache + std::size_t(r) * stride;
    const float scale = *reinterpret_cast<const float*>(row + kWidth);
    float total = 0.f;
    for (int h = 0; h < kHeads; ++h) {
      float dot = 0.f;
      for (int d = 0; d < kWidth; ++d)
        dot += q[h * kWidth + d] * E4m3(row[d]) * scale;
      total += w[h] * std::fmax(dot, 0.f);
    }
    ref[r] = total * std::sqrt(1.f / 512.f);
  }
}
void VerifyIndexSingle(int len) {
  constexpr int kHeads = 4, kWidth = 128, kStride = 132;
  std::mt19937 rng(2111 + len);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  auto cache = MakeIndexCache(len, kWidth, kStride, rng);
  std::vector<float> q(std::size_t(kHeads) * kWidth), w(kHeads);
  for (auto& v : q) v = dist(rng);
  for (auto& v : w) v = dist(rng);
  DeviceBuffer dcache(cache.size()), dq(q.size() * 4), dw(w.size() * 4);
  DeviceBuffer dscores(std::size_t(len) * 4), dids(std::size_t(len) * 4);
  dcache.Upload(cache.data(), cache.size());
  dq.Upload(q.data(), q.size() * 4);
  dw.Upload(w.data(), w.size() * 4);
  Launch(Op::kIndexScore, {dq.ptr, dw.ptr, dcache.ptr, dscores.ptr, dids.ptr},
         {kHeads, kWidth, kStride, len});
  std::vector<float> got(len), ref;
  std::vector<int> ids(len);
  dscores.Download(got.data(), got.size() * 4);
  dids.Download(ids.data(), ids.size() * 4);
  IndexRef(cache.data(), len, kStride, q.data(), w.data(), ref);
  for (int r = 0; r < len; ++r)
    if (ids[r] != r) throw std::runtime_error("index_score id mismatch");
  RequireClose(got, ref, 2e-5f, ("index_score128 len=" + std::to_string(len)).c_str());
}
void VerifyIndexBatch(int base, int B, int score_stride) {
  constexpr int kHeads = 4, kWidth = 128, kStride = 132;
  const int rows = base + B;
  std::mt19937 rng(2221 + base * 3 + B);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  auto cache = MakeIndexCache(rows, kWidth, kStride, rng);
  std::vector<float> q(std::size_t(B) * kHeads * kWidth), w(std::size_t(B) * kHeads);
  for (auto& v : q) v = dist(rng);
  for (auto& v : w) v = dist(rng);
  DeviceBuffer dcache(cache.size()), dq(q.size() * 4), dw(w.size() * 4);
  DeviceBuffer dscores(std::size_t(B) * score_stride * 4);
  dcache.Upload(cache.data(), cache.size());
  dq.Upload(q.data(), q.size() * 4);
  dw.Upload(w.data(), w.size() * 4);
  Launch(Op::kIndexScoreBatch, {dq.ptr, dw.ptr, dcache.ptr, dscores.ptr},
         {kHeads, kWidth, kStride, score_stride, B, base});
  std::vector<float> got(std::size_t(B) * score_stride);
  dscores.Download(got.data(), got.size() * 4);
  for (int b = 0; b < B; ++b) {
    const int len = base + b + 1;
    std::vector<float> ref;
    IndexRef(cache.data(), len, kStride,
             q.data() + std::size_t(b) * kHeads * kWidth,
             w.data() + std::size_t(b) * kHeads, ref);
    std::vector<float> row(got.begin() + std::size_t(b) * score_stride,
                           got.begin() + std::size_t(b) * score_stride + len);
    RequireClose(row, ref, 2e-5f,
                 ("index_score_batch128 base=" + std::to_string(base) + " b=" +
                  std::to_string(b)).c_str());
  }
}
std::uint32_t OrderKey(float value) {
  std::uint32_t bits = 0;
  if (value != 0.f) std::memcpy(&bits, &value, 4);
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}
void VerifyTopK(const char* label, const std::vector<float>& scores, int topk) {
  const int len = int(scores.size());
  std::vector<int> expected(len);
  std::iota(expected.begin(), expected.end(), 0);
  std::sort(expected.begin(), expected.end(), [&](int a, int b) {
    const std::uint32_t ka = OrderKey(scores[a]), kb = OrderKey(scores[b]);
    return ka != kb ? ka > kb : a < b;
  });
  expected.resize(topk);
  const int stride = len, base = len - 1;
  DeviceBuffer dscores(scores.size() * 4), dids(std::size_t(topk) * 4);
  dscores.Upload(scores.data(), scores.size() * 4);
  Launch(Op::kTopKBatch, {dscores.ptr, dids.ptr}, {topk, stride, 1, base});
  std::vector<int> got(topk);
  dids.Download(got.data(), got.size() * 4);
  if (got != expected) {
    std::size_t bad = 0;
    while (bad < got.size() && got[bad] == expected[bad]) ++bad;
    std::fprintf(stderr, "FAIL backend=%s topk %s first_diff=%zu got=%d expected=%d\n",
                 VERIFY_BACKEND, label, bad, got[bad], expected[bad]);
    throw std::runtime_error(label);
  }
  std::printf("PASS backend=%s topk %s len=%d exact_order\n", VERIFY_BACKEND, label, len);
}
}
int main() {
  try {
    Check(RuntimeSetDevice(0), "set device");
    VerifyIndexSingle(1);
    VerifyIndexSingle(37);
    VerifyIndexSingle(8200);
    VerifyIndexBatch(0, 4, 16);
    VerifyIndexBatch(37, 3, 64);
    VerifyIndexBatch(2049, 2, 2060);
    {
      constexpr int kTopk = 2048;
      std::mt19937 rng(2301);
      std::uniform_int_distribution<int> pick(-4, 4);
      std::vector<float> scores(2051);
      for (auto& v : scores) v = float(pick(rng)) * 0.25f;
      scores[7] = -0.0f;
      scores[9] = 0.0f;
      VerifyTopK("quantized_ties", scores, kTopk);
      VerifyTopK("all_equal", std::vector<float>(3000, 0.5f), kTopk);
      std::vector<float> one_tie(2050);
      for (int i = 0; i < 2047; ++i) one_tie[i] = 10.f + float(i);
      for (int i = 2047; i < 2050; ++i) one_tie[i] = 0.5f;
      VerifyTopK("threshold_needed_one", one_tie, kTopk);
      std::vector<float> many_ties(2055);
      for (int i = 0; i < 2040; ++i) many_ties[i] = 100.f + float(i);
      for (int i = 2040; i < 2055; ++i) many_ties[i] = (i % 2 == 0) ? -0.0f : 0.0f;
      VerifyTopK("threshold_many_ties", many_ties, kTopk);
      std::vector<float> extremes(2100);
      const float palette[8] = {-1e30f, -1e-38f, -0.0f, 0.0f, 1e-38f, 1.f, 1e30f, 3.5f};
      for (int i = 0; i < int(extremes.size()); ++i) extremes[i] = palette[rng() % 8];
      VerifyTopK("extremes_ties", extremes, kTopk);
    }
    VerifyAttentionBatch(0, 1, false);
    VerifyAttentionBatch(37, 2, false);
    VerifyAttentionBatch(2046, 3, true);
    VerifyAttentionBatch(2048, 2, true);
    VerifyDecode(1);
    VerifyDecode(37);
    VerifyDecode(2048);
    Check(RuntimeSynchronize(), "sync");
    std::printf("VERIFY ALL PASS backend=%s\n", VERIFY_BACKEND);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "VERIFY FAIL backend=%s error=%s\n", VERIFY_BACKEND, error.what());
    return 1;
  }
  return 0;
}
