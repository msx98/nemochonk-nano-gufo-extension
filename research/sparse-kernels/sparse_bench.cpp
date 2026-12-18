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
inline RuntimeError RuntimeSetDevice(int ordinal) { return cudaSetDevice(ordinal); }
inline RuntimeError RuntimeSynchronize() { return cudaDeviceSynchronize(); }
inline const char* RuntimeErrorString(RuntimeError status) { return cudaGetErrorString(status); }
using Event = cudaEvent_t;
inline RuntimeError EventCreate(Event* e) { return cudaEventCreate(e); }
inline RuntimeError EventRecord(Event e) { return cudaEventRecord(e, nullptr); }
inline RuntimeError EventElapsed(float* ms, Event a, Event b) { return cudaEventElapsedTime(ms, a, b); }
inline RuntimeError EventDestroy(Event e) { return cudaEventDestroy(e); }
#define BENCH_BACKEND "cuda"
#else
#include <hip/hip_runtime.h>
using RuntimeError = hipError_t;
constexpr RuntimeError kRuntimeSuccess = hipSuccess;
inline RuntimeError RuntimeMalloc(void** ptr, std::size_t bytes) { return hipMalloc(ptr, bytes); }
inline RuntimeError RuntimeFree(void* ptr) { return hipFree(ptr); }
inline RuntimeError RuntimeUpload(void* dst, const void* src, std::size_t bytes) {
  return hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice);
}
inline RuntimeError RuntimeSetDevice(int ordinal) { return hipSetDevice(ordinal); }
inline RuntimeError RuntimeSynchronize() { return hipDeviceSynchronize(); }
inline const char* RuntimeErrorString(RuntimeError status) { return hipGetErrorString(status); }
using Event = hipEvent_t;
inline RuntimeError EventCreate(Event* e) { return hipEventCreate(e); }
inline RuntimeError EventRecord(Event e) { return hipEventRecord(e, nullptr); }
inline RuntimeError EventElapsed(float* ms, Event a, Event b) { return hipEventElapsedTime(ms, a, b); }
inline RuntimeError EventDestroy(Event e) { return hipEventDestroy(e); }
#define BENCH_BACKEND "hip"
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
            std::initializer_list<std::int64_t> dims,
            std::initializer_list<float> scalars = {}) {
  Call call{};
  std::ranges::copy(pointers, call.p);
  std::ranges::copy(dims, call.n);
  std::ranges::copy(scalars, call.f);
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
  void Upload(const void* src, std::size_t n) {
    if (n > bytes) throw std::runtime_error("upload too large");
    Check(RuntimeUpload(ptr, src, n), "upload");
  }
};
struct Measured { double ms{}; };
template<class Fn>
Measured Bench(const char* label, int warmup, int reps, Fn fn) {
  for (int i = 0; i < warmup; ++i) fn();
  Check(RuntimeSynchronize(), "sync warmup");
  Event start{}, stop{};
  Check(EventCreate(&start), "event create");
  Check(EventCreate(&stop), "event create");
  Check(EventRecord(start), "event record");
  for (int i = 0; i < reps; ++i) fn();
  Check(EventRecord(stop), "event record");
  Check(RuntimeSynchronize(), "sync measured");
  float elapsed = 0.f;
  Check(EventElapsed(&elapsed, start, stop), "event elapsed");
  Check(EventDestroy(start), "event destroy");
  Check(EventDestroy(stop), "event destroy");
  const double avg = double(elapsed) / double(reps);
  std::printf("BENCH backend=%s kernel=%s ms=%.4f\n", BENCH_BACKEND, label, avg);
  std::fflush(stdout);
  return {avg};
}
std::vector<std::uint8_t> MakeCache(int rows, int width_bytes, int stride, int data_bytes,
                                    std::uint32_t seed) {
  std::vector<std::uint8_t> cache(std::size_t(rows) * stride, 0);
  std::uint32_t state = seed;
  auto next = [&]() {
    state ^= state << 13; state ^= state >> 17; state ^= state << 5;
    return state;
  };
  const float scales[4] = {0.125f, 0.25f, 0.5f, 1.f};
  for (int r = 0; r < rows; ++r) {
    auto* row = cache.data() + std::size_t(r) * stride;
    for (int i = 0; i < data_bytes; ++i) {
      std::uint8_t b = static_cast<std::uint8_t>(next() % 255u);
      if (b == 0x7fu) b = 0x7eu;
      row[i] = b;
    }
    const int scale_count = stride == 132 ? 1 : width_bytes;
    for (int s = 0; s < scale_count; ++s) {
      const float scale = scales[next() % 4];
      std::memcpy(row + data_bytes + std::size_t(s) * sizeof(float), &scale, sizeof(scale));
    }
  }
  return cache;
}
}  // namespace

int main() {
  try {
    Check(RuntimeSetDevice(0), "set device");
    constexpr int kB = 1024, kTopk = 2048, kScoreStride = 131072;
    constexpr int kIndexHeads = 4, kIndexWidth = 128, kIndexStride = 132, kIndexRowBytes = 128;
    constexpr int kHeads = 16, kWidth = 256, kKvStride = 528, kKvDataBytes = 512;
    constexpr int kPositions[4] = {0, 1024, 4096, 8192};
    constexpr int kMaxPos = 8192, kMaxRows = kMaxPos + kB + 1;
    std::printf("CONFIG backend=%s B=%d topk=%d score_stride=%d index_heads=%d index_dim=%d "
                "heads=%d head_dim=%d kv_stride=%d\n",
                BENCH_BACKEND, kB, kTopk, kScoreStride, kIndexHeads, kIndexWidth,
                kHeads, kWidth, kKvStride);

    std::seed_seq seq{42};
    std::mt19937 rng(seq);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    auto index_cache = MakeCache(kMaxRows, kIndexWidth, kIndexStride, kIndexRowBytes, 0x1234567u);
    auto kv_cache = MakeCache(kMaxRows, kWidth, kKvStride, kKvDataBytes, 0x89abcdefu);
    DeviceBuffer d_index_cache(index_cache.size());
    DeviceBuffer d_kv_cache(kv_cache.size());
    d_index_cache.Upload(index_cache.data(), index_cache.size());
    d_kv_cache.Upload(kv_cache.data(), kv_cache.size());
    std::printf("SETUP backend=%s caches index=%zu kv=%zu bytes\n", BENCH_BACKEND,
                index_cache.size(), kv_cache.size());

    std::vector<float> iq(std::size_t(kB) * kIndexHeads * kIndexWidth);
    std::vector<float> iw(std::size_t(kB) * kIndexHeads);
    std::vector<float> q(std::size_t(kB) * kHeads * kWidth);
    for (auto& v : iq) v = dist(rng);
    for (auto& v : iw) v = dist(rng);
    for (auto& v : q) v = dist(rng);
    DeviceBuffer d_iq(iq.size() * 4), d_iw(iw.size() * 4), d_q(q.size() * 4);
    d_iq.Upload(iq.data(), iq.size() * 4);
    d_iw.Upload(iw.data(), iw.size() * 4);
    d_q.Upload(q.data(), q.size() * 4);
    DeviceBuffer d_scores(std::size_t(kB) * kScoreStride * 4);
    DeviceBuffer d_mix(std::size_t(kB) * kHeads * kWidth * 4);
    DeviceBuffer d_selected(std::size_t(kB) * kTopk * 4);
    DeviceBuffer d_topk_ids(std::size_t(kB) * kTopk * 4);

    std::vector<float> host_scores(std::size_t(kB) * kScoreStride, 0.f);
    {
      std::uint64_t state = 0x9e3779b97f4a7c15ull;
      for (std::size_t i = 0; i < host_scores.size(); ++i) {
        state ^= state << 13; state ^= state >> 7; state ^= state << 17;
        host_scores[i] = float(int(state & 0xffffu) - 32768) * (4.f / 32768.f);
      }
    }
    d_scores.Upload(host_scores.data(), host_scores.size() * 4);
    std::printf("SETUP backend=%s buffers scores=%zu bytes\n", BENCH_BACKEND,
                host_scores.size() * 4);

    for (const int pos : kPositions) {
      std::printf("POSITION backend=%s base=%d B=%d\n", BENCH_BACKEND, pos, kB);
      Bench("index_score_batch", 2, 5, [&]() {
        Launch(Op::kIndexScoreBatch, {d_iq.ptr, d_iw.ptr, d_index_cache.ptr, d_scores.ptr},
               {kIndexHeads, kIndexWidth, kIndexStride, kScoreStride, kB, pos});
      });
      std::vector<int> selected(std::size_t(kB) * kTopk, 0);
      for (int b = 0; b < kB; ++b) {
        const int len = pos + b + 1;
        int* row = selected.data() + std::size_t(b) * kTopk;
        if (len <= kTopk) {
          for (int j = 0; j < kTopk; ++j) row[j] = j < len ? j : 0;
          continue;
        }
        int step = 2047;
        while (std::gcd(step, len) != 1) ++step;
        const int offset = (b * 97) % len;
        for (int j = 0; j < kTopk; ++j) {
          row[j] = static_cast<int>((static_cast<long long>(j) * step + offset) % len);
        }
      }
      d_selected.Upload(selected.data(), selected.size() * 4);
      if (pos + kB > kTopk) {
        Bench("topk_batch", 2, 5, [&]() {
          Launch(Op::kTopKBatch, {d_scores.ptr, d_topk_ids.ptr},
                 {kTopk, kScoreStride, kB, pos});
        });
      } else {
        std::printf("BENCH backend=%s kernel=topk_batch ms=SKIP(pos+B<=topk)\n", BENCH_BACKEND);
        std::fflush(stdout);
      }
      Bench("attention_batch", 2, 5, [&]() {
        Launch(Op::kAttentionBatch, {d_q.ptr, d_kv_cache.ptr, d_selected.ptr, d_mix.ptr},
               {kWidth, kKvStride, kHeads, kB, pos, kTopk});
      });
      const int decode_len = pos + 1;
      const int decode_selected = std::min(decode_len, kTopk);
      Bench("decode_index_score", 2, 5, [&]() {
        Launch(Op::kIndexScore,
               {d_iq.ptr, d_iw.ptr, d_index_cache.ptr, d_scores.ptr, d_topk_ids.ptr},
               {kIndexHeads, kIndexWidth, kIndexStride, decode_len});
      });
      Bench("decode_attention_score", 2, 5, [&]() {
        Launch(Op::kAttentionScore,
               {d_q.ptr, d_kv_cache.ptr, d_selected.ptr, d_scores.ptr},
               {kWidth, decode_selected, kKvStride, kHeads});
      });
      Bench("decode_softmax", 2, 5, [&]() {
        Launch(Op::kSoftmax, {d_scores.ptr}, {decode_selected, kHeads});
      });
      Bench("decode_attention_value", 2, 5, [&]() {
        Launch(Op::kAttentionValue,
               {d_scores.ptr, d_kv_cache.ptr, d_selected.ptr, d_mix.ptr},
               {kWidth, decode_selected, kKvStride, kHeads});
      });
    }
    std::printf("DONE backend=%s\n", BENCH_BACKEND);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "BENCH FAILED backend=%s error=%s\n", BENCH_BACKEND, error.what());
    return 1;
  }
  return 0;
}
