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
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using nemochonk::gpu::Call;
using nemochonk::gpu::Op;
extern "C" int nc_launch(int ordinal, int opcode, const Call* call);

namespace {
constexpr int kThreads = 128;

void CheckHip(RuntimeError status, const char* what) {
  if (status != kRuntimeSuccess) throw std::runtime_error(std::string(what) + ": " + RuntimeErrorString(status));
}

void CheckLaunch(int status) {
  if (status != 0) throw std::runtime_error("kernel launch failed: " + std::to_string(status));
}

struct DeviceBuffer {
  void* ptr{};
  std::size_t bytes{};
  explicit DeviceBuffer(std::size_t n) : bytes(n) {
    CheckHip(RuntimeMalloc(&ptr, n), "device malloc");
  }
  ~DeviceBuffer() {
    if (ptr != nullptr) CheckHip(RuntimeFree(ptr), "device free");
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  void Upload(const void* src, std::size_t n) {
    if (n > bytes) throw std::runtime_error("upload too large");
    CheckHip(RuntimeUpload(ptr, src, n), "device upload");
  }
  void Download(void* dst, std::size_t n) {
    if (n > bytes) throw std::runtime_error("download too large");
    CheckHip(RuntimeDownload(dst, ptr, n), "device download");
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

float Bf16(float x) {
  std::uint32_t bits{};
  std::memcpy(&bits, &x, 4);
  bits += 0x8000u + ((bits >> 16) & 1u);
  bits &= 0xffff0000u;
  std::memcpy(&x, &bits, 4);
  return x;
}

std::uint16_t Bf16Bits(float x) {
  std::uint32_t bits{};
  std::memcpy(&bits, &x, 4);
  bits += 0x8000u + ((bits >> 16) & 1u);
  return static_cast<std::uint16_t>(bits >> 16);
}

float MaxDiff(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) throw std::runtime_error("size mismatch");
  float best = 0.f;
  for (std::size_t i = 0; i < a.size(); ++i) best = std::max(best, std::fabs(a[i] - b[i]));
  return best;
}

void TestGemm(int rows, int cols, int batch, bool scales) {
  std::mt19937 rng(1234 + rows * 31 + cols + batch * 7 + int(scales));
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  std::vector<std::uint16_t> weight(std::size_t(rows) * cols);
  for (auto& value : weight) value = Bf16Bits(dist(rng));
  std::vector<float> scale;
  if (scales) {
    scale.resize(std::size_t(rows) * (cols / 32));
    for (std::size_t i = 0; i < scale.size(); ++i)
      scale[i] = std::ldexp(1.f, int(i % 5) - 2);
  }
  std::vector<float> x(std::size_t(batch) * cols);
  for (auto& value : x) value = dist(rng);
  DeviceBuffer dw(weight.size() * 2), dwr(weight.size() * 2);
  DeviceBuffer dx(x.size() * 4), dq(x.size() * 4), dxb(x.size() * 2);
  DeviceBuffer dy(std::size_t(batch) * rows * 4);
  DeviceBuffer ds(scale.empty() ? 4 : scale.size() * 4);
  dw.Upload(weight.data(), weight.size() * 2);
  dwr.Upload(weight.data(), weight.size() * 2);
  dx.Upload(x.data(), x.size() * 4);
  if (!scale.empty()) {
    ds.Upload(scale.data(), scale.size() * 4);
    Run(Op::kQuantRound, {dx.ptr, dq.ptr}, {std::int64_t(batch) * cols, 32}, {0.f});
    Run(Op::kPrepackMxfp8, {dw.ptr, ds.ptr}, {rows, cols});
  }
  void* new_x = scales ? dq.ptr : dx.ptr;
  Run(Op::kCastBf16, {new_x, dxb.ptr}, {std::int64_t(batch) * cols});
  Run(Op::kGemm, {dw.ptr, dxb.ptr, dy.ptr, nullptr}, {rows, cols, batch});
  std::vector<float> got(std::size_t(batch) * rows);
  dy.Download(got.data(), got.size() * 4);
  std::vector<float> expected(std::size_t(batch) * rows);
  std::vector<float> xhost(std::size_t(batch) * cols);
  CheckHip(RuntimeDownload(xhost.data(), new_x, xhost.size() * 4), "download x");
  for (int t = 0; t < batch; ++t) {
    DeviceBuffer dt(rows * 4), tx(cols * 4);
    std::vector<float> y(rows);
    tx.Upload(&xhost[std::size_t(t) * cols], cols * 4);
    Run(Op::kGemvScalar, {dwr.ptr, tx.ptr, dt.ptr, scales ? ds.ptr : nullptr},
        {rows, cols, 0});
    dt.Download(y.data(), rows * 4);
    for (int r = 0; r < rows; ++r) expected[std::size_t(t) * rows + r] = y[r];
  }
  const float diff = MaxDiff(got, expected);
  float max_ref = 0.f, max_rel = 0.f;
  bool argmax_ok = true;
  for (int t = 0; t < batch; ++t) {
    int best_got = 0, best_ref = 0;
    for (int r = 0; r < rows; ++r) {
      const float g = got[std::size_t(t) * rows + r];
      const float e = expected[std::size_t(t) * rows + r];
      max_ref = std::max(max_ref, std::fabs(e));
      max_rel = std::max(max_rel, std::fabs(g - e) / std::max(1e-6f, std::fabs(e)));
      if (g > got[std::size_t(t) * rows + best_got]) best_got = r;
      if (e > expected[std::size_t(t) * rows + best_ref]) best_ref = r;
    }
    argmax_ok = argmax_ok && best_got == best_ref;
  }
  const float tolerance = scales ? 2e-3f * std::max(1.f, max_ref) : 3e-2f * std::max(1.f, max_ref);
  if (diff > tolerance || !argmax_ok) {
    std::cerr << "gemm mismatch rows=" << rows << " cols=" << cols << " batch=" << batch
              << " scales=" << scales << " max_abs=" << diff << " max_rel=" << max_rel
              << " max_ref=" << max_ref << " tol=" << tolerance
              << " argmax_ok=" << argmax_ok << "\n";
    std::exit(1);
  }
  std::cout << "PASS gemm rows=" << rows << " cols=" << cols << " batch=" << batch
            << " scales=" << scales << " max_abs=" << diff << " max_rel=" << max_rel
            << " tol=" << tolerance << " argmax_ok=" << argmax_ok << "\n";
}

void TestGemmTransposed(int rows, int cols, int batch, bool scales) {
  std::mt19937 rng(4321 + rows * 31 + cols + batch * 7 + int(scales));
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  std::vector<std::uint16_t> weight(std::size_t(rows) * cols);
  for (auto& value : weight) value = Bf16Bits(dist(rng));
  std::vector<float> scale;
  if (scales) {
    scale.resize(std::size_t(rows) * (cols / 32));
    for (std::size_t i = 0; i < scale.size(); ++i)
      scale[i] = std::ldexp(1.f, int(i % 5) - 2);
  }
  std::vector<float> x(std::size_t(batch) * cols);
  for (auto& value : x) value = dist(rng);
  std::vector<std::uint16_t> wt(weight.size());
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c) wt[std::size_t(c) * rows + r] = weight[std::size_t(r) * cols + c];
  std::vector<float> st;
  if (scales) {
    st.resize(scale.size());
    const int gc = cols / 32;
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < gc; ++c) st[std::size_t(c) * rows + r] = scale[std::size_t(r) * gc + c];
  }
  DeviceBuffer dw(weight.size() * 2), dwt(wt.size() * 2);
  DeviceBuffer ds(scales ? scale.size() * 4 : 4), dst(scales ? st.size() * 4 : 4);
  DeviceBuffer dx(x.size() * 4), dq(x.size() * 4), dxb(x.size() * 2);
  DeviceBuffer dxb_old(x.size() * 2);
  DeviceBuffer dy(std::size_t(batch) * rows * 4), dyref(std::size_t(batch) * rows * 4);
  dw.Upload(weight.data(), weight.size() * 2);
  dwt.Upload(wt.data(), wt.size() * 2);
  dx.Upload(x.data(), x.size() * 4);
  if (scales) {
    ds.Upload(scale.data(), scale.size() * 4);
    dst.Upload(st.data(), st.size() * 4);
    Run(Op::kQuantRound, {dx.ptr, dq.ptr}, {std::int64_t(batch) * cols, 32}, {0.f});
    Run(Op::kPrepackMxfp8, {dw.ptr, ds.ptr}, {rows, cols});
    Run(Op::kPrepackMxfp8Tn, {dwt.ptr, dst.ptr}, {rows, cols});
    Run(Op::kQuantCastBf16, {dx.ptr, dxb.ptr}, {std::int64_t(batch) * cols});
    Run(Op::kCastBf16, {dq.ptr, dxb_old.ptr}, {std::int64_t(batch) * cols});
    std::vector<std::uint16_t> a(std::size_t(batch) * cols), b(a.size());
    dxb.Download(a.data(), a.size() * 2);
    dxb_old.Download(b.data(), b.size() * 2);
    for (std::size_t i = 0; i < a.size(); ++i)
      if (a[i] != b[i]) throw std::runtime_error("quant_cast_bf16 mismatch");
    Run(Op::kGemm, {dw.ptr, dxb.ptr, dyref.ptr, nullptr}, {rows, cols, batch});
  } else {
    Run(Op::kCastBf16, {dx.ptr, dxb.ptr}, {std::int64_t(batch) * cols});
    Run(Op::kGemm, {dw.ptr, dxb.ptr, dyref.ptr, nullptr}, {rows, cols, batch});
  }
  Run(Op::kGemmTn, {dwt.ptr, dxb.ptr, dy.ptr, nullptr}, {rows, cols, batch});
  std::vector<float> got(std::size_t(batch) * rows), ref(got.size());
  dy.Download(got.data(), got.size() * 4);
  dyref.Download(ref.data(), ref.size() * 4);
  const float diff = MaxDiff(got, ref);
  float max_ref = 0.f;
  for (float v : ref) max_ref = std::max(max_ref, std::fabs(v));
  const float tol = 2e-3f * std::max(1.f, max_ref);
  if (diff > tol)
    throw std::runtime_error("gemm_tn mismatch rows=" + std::to_string(rows) +
                             " cols=" + std::to_string(cols) + " max_abs=" +
                             std::to_string(diff) + " tol=" + std::to_string(tol));
  std::cout << "PASS gemm_tn rows=" << rows << " cols=" << cols << " batch=" << batch
            << " scales=" << scales << " max_abs=" << diff << " tol=" << tol << "\n";
}

void TestGemvTransposed(int rows, int cols, bool scales) {
  std::mt19937 rng(9876 + rows * 13 + cols + int(scales));
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  std::vector<std::uint16_t> weight(std::size_t(rows) * cols);
  for (auto& value : weight) value = Bf16Bits(dist(rng) * 0.25f);
  std::vector<float> scale;
  if (scales) {
    scale.resize(std::size_t(rows) * (cols / 32));
    for (std::size_t i = 0; i < scale.size(); ++i)
      scale[i] = std::ldexp(1.f, int(i % 5) - 2);
  }
  std::vector<float> x(cols);
  for (auto& value : x) value = dist(rng);
  std::vector<std::uint16_t> wt(weight.size());
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c) wt[std::size_t(c) * rows + r] = weight[std::size_t(r) * cols + c];
  std::vector<float> st;
  if (scales) {
    st.resize(scale.size());
    const int gc = cols / 32;
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < gc; ++c) st[std::size_t(c) * rows + r] = scale[std::size_t(r) * gc + c];
  }
  DeviceBuffer dw(weight.size() * 2), dwt(wt.size() * 2);
  DeviceBuffer ds(scales ? scale.size() * 4 : 4), dst(scales ? st.size() * 4 : 4);
  DeviceBuffer dx(cols * 4), dq(cols * 4), dy(rows * 4), dyref(rows * 4);
  dw.Upload(weight.data(), weight.size() * 2);
  dwt.Upload(wt.data(), wt.size() * 2);
  dx.Upload(x.data(), x.size() * 4);
  void* input = dx.ptr;
  if (scales) {
    ds.Upload(scale.data(), scale.size() * 4);
    dst.Upload(st.data(), st.size() * 4);
    Run(Op::kQuantRound, {dx.ptr, dq.ptr}, {cols, 32}, {0.f});
    Run(Op::kPrepackMxfp8, {dw.ptr, ds.ptr}, {rows, cols});
    Run(Op::kPrepackMxfp8Tn, {dwt.ptr, dst.ptr}, {rows, cols});
    input = dq.ptr;
  }
  Run(Op::kGemv, {dw.ptr, input, dyref.ptr, nullptr}, {rows, cols});
  const std::size_t ws_bytes = nemochonk::gpu::GemvTransposedWorkspaceBytes(rows);
  DeviceBuffer dws(std::max<std::size_t>(4, ws_bytes));
  Run(Op::kGemvTn, {dwt.ptr, input, dy.ptr, dws.ptr}, {rows, cols});
  std::vector<float> got(rows), ref(rows);
  dy.Download(got.data(), got.size() * 4);
  dyref.Download(ref.data(), ref.size() * 4);
  const float diff = MaxDiff(got, ref);
  float max_ref = 0.f;
  for (float v : ref) max_ref = std::max(max_ref, std::fabs(v));
  const float tol = 2e-3f * std::max(1.f, max_ref);
  if (diff > tol)
    throw std::runtime_error("gemv_tn mismatch rows=" + std::to_string(rows) +
                             " cols=" + std::to_string(cols) + " max_abs=" +
                             std::to_string(diff) + " tol=" + std::to_string(tol));
  std::cout << "PASS gemv_tn rows=" << rows << " cols=" << cols << " scales=" << scales
            << " ws_bytes=" << ws_bytes << " max_abs=" << diff << " tol=" << tol << "\n";
}

void TestGemvTransposedBatch(int rows, int cols, int batch, bool scales) {
  std::mt19937 rng(5432 + rows * 7 + cols * 3 + batch + int(scales));
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  std::vector<std::uint16_t> weight(std::size_t(rows) * cols);
  for (auto& value : weight) value = Bf16Bits(dist(rng) * 0.25f);
  std::vector<float> scale;
  if (scales) {
    scale.resize(std::size_t(rows) * (cols / 32));
    for (std::size_t i = 0; i < scale.size(); ++i)
      scale[i] = std::ldexp(1.f, int(i % 5) - 2);
  }
  std::vector<float> x(std::size_t(batch) * cols);
  for (auto& value : x) value = dist(rng);
  std::vector<std::uint16_t> wt(weight.size());
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c) wt[std::size_t(c) * rows + r] = weight[std::size_t(r) * cols + c];
  std::vector<float> st;
  if (scales) {
    st.resize(scale.size());
    const int gc = cols / 32;
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < gc; ++c) st[std::size_t(c) * rows + r] = scale[std::size_t(r) * gc + c];
  }
  DeviceBuffer dw(weight.size() * 2), dwt(wt.size() * 2);
  DeviceBuffer ds(scales ? scale.size() * 4 : 4), dst(scales ? st.size() * 4 : 4);
  DeviceBuffer dx(x.size() * 4), dq(x.size() * 4);
  DeviceBuffer dyrm(std::size_t(batch) * rows * 4), dytn(std::size_t(batch) * rows * 4);
  DeviceBuffer dys(std::size_t(batch) * rows * 4);
  dw.Upload(weight.data(), weight.size() * 2);
  dwt.Upload(wt.data(), wt.size() * 2);
  dx.Upload(x.data(), x.size() * 4);
  void* input = dx.ptr;
  if (scales) {
    ds.Upload(scale.data(), scale.size() * 4);
    dst.Upload(st.data(), st.size() * 4);
    Run(Op::kQuantRound, {dx.ptr, dq.ptr}, {std::int64_t(batch) * cols, 32}, {0.f});
    Run(Op::kPrepackMxfp8, {dw.ptr, ds.ptr}, {rows, cols});
    Run(Op::kPrepackMxfp8Tn, {dwt.ptr, dst.ptr}, {rows, cols});
    input = dq.ptr;
  }
  Run(Op::kGemvBatch, {dw.ptr, input, dyrm.ptr, nullptr},
      {rows, cols, batch});
  const std::size_t ws_bytes =
      nemochonk::gpu::GemvTransposedBatchWorkspaceBytes(rows, batch);
  DeviceBuffer dws(std::max<std::size_t>(4, ws_bytes));
  Run(Op::kGemvTnBatch, {dwt.ptr, input, dytn.ptr, dws.ptr}, {rows, cols, batch});
  for (int b = 0; b < batch; ++b) {
    auto* xb = static_cast<float*>(input) + std::size_t(b) * cols;
    Run(Op::kGemv, {dw.ptr, xb, static_cast<float*>(dys.ptr) + std::size_t(b) * rows, nullptr},
        {rows, cols});
  }
  std::vector<float> rm(std::size_t(batch) * rows), tn(rm.size()), single(rm.size());
  dyrm.Download(rm.data(), rm.size() * 4);
  dytn.Download(tn.data(), tn.size() * 4);
  dys.Download(single.data(), single.size() * 4);
  float max_ref = 0.f;
  for (float v : single) max_ref = std::max(max_ref, std::fabs(v));
  const float tol = 2e-3f * std::max(1.f, max_ref);
  const float diff_rm = MaxDiff(rm, single);
  const float diff_tn = MaxDiff(tn, single);
  if (diff_rm > tol || diff_tn > tol)
    throw std::runtime_error("gemv_tn_batch mismatch rows=" + std::to_string(rows) +
                             " cols=" + std::to_string(cols) + " batch=" +
                             std::to_string(batch) + " rm=" + std::to_string(diff_rm) +
                             " tn=" + std::to_string(diff_tn) + " tol=" + std::to_string(tol));
  std::cout << "PASS gemv_tn_batch rows=" << rows << " cols=" << cols << " batch=" << batch
            << " scales=" << scales << " rm_abs=" << diff_rm << " tn_abs=" << diff_tn
            << " tol=" << tol << "\n";
}

void TestWide() {
  constexpr int B = 3, S = 3, W = 40;
  std::mt19937 rng(99);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  std::vector<std::uint16_t> reader(S), writer(S), retention(S);
  for (int s = 0; s < S; ++s) {
    reader[s] = Bf16Bits(dist(rng));
    writer[s] = Bf16Bits(dist(rng));
    retention[s] = Bf16Bits(dist(rng));
  }
  std::vector<float> residual(B * S * W), update(B * W);
  for (auto& value : residual) value = dist(rng);
  for (auto& value : update) value = dist(rng);
  for (auto& value : residual) value = Bf16(value);
  DeviceBuffer dr(residual.size() * 4), du(update.size() * 4), dw(reader.size() * 2), dout(B * W * 4);
  DeviceBuffer dww(writer.size() * 2), dret(retention.size() * 2);
  dr.Upload(residual.data(), residual.size() * 4);
  du.Upload(update.data(), update.size() * 4);
  dw.Upload(reader.data(), reader.size() * 2);
  dww.Upload(writer.data(), writer.size() * 2);
  dret.Upload(retention.data(), retention.size() * 2);
  Run(Op::kWideRead, {dr.ptr, dw.ptr, dout.ptr}, {W, S, B});
  Run(Op::kWideWrite, {dr.ptr, du.ptr, dww.ptr, dret.ptr}, {W, S, B}, {.1f});
  std::vector<float> got_read(B * W), got_res(residual.size());
  dout.Download(got_read.data(), got_read.size() * 4);
  dr.Download(got_res.data(), got_res.size() * 4);
  for (int t = 0; t < B; ++t) {
    DeviceBuffer single_in(S * W * 4), single_out(W * 4), single_update(W * 4);
    single_in.Upload(&residual[std::size_t(t) * S * W], S * W * 4);
    single_update.Upload(&update[std::size_t(t) * W], W * 4);
    Run(Op::kWideRead, {single_in.ptr, dw.ptr, single_out.ptr}, {W, S, 1});
    Run(Op::kWideWrite, {single_in.ptr, single_update.ptr, dww.ptr, dret.ptr}, {W, S, 1}, {.1f});
    std::vector<float> read(W), res(S * W);
    single_out.Download(read.data(), W * 4);
    single_in.Download(res.data(), S * W * 4);
    for (int i = 0; i < W; ++i)
      if (read[i] != got_read[std::size_t(t) * W + i]) throw std::runtime_error("wide_read mismatch");
    for (int i = 0; i < S * W; ++i)
      if (res[i] != got_res[(std::size_t(t) * S * W) + i]) throw std::runtime_error("wide_write mismatch");
  }
  std::cout << "PASS wide_read/wide_write batch exact\n";
}

void TestReadNorm() {
  for (int W : {40, 3072}) {
    constexpr int S = 3, B = 3;
    std::mt19937 rng(199 + W);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<std::uint16_t> reader(S), weight(W);
    for (auto& v : reader) v = Bf16Bits(dist(rng));
    for (auto& v : weight) v = Bf16Bits(0.5f + 0.5f * dist(rng));
    std::vector<float> res(std::size_t(B) * S * W);
    for (auto& v : res) v = dist(rng);
    DeviceBuffer dres(res.size() * 4), dread(S * 2), dw(W * 2), dout(std::size_t(B) * W * 4);
    dres.Upload(res.data(), res.size() * 4);
    dread.Upload(reader.data(), reader.size() * 2);
    dw.Upload(weight.data(), weight.size() * 2);
    Run(Op::kReadNorm, {dres.ptr, dread.ptr, dw.ptr, dout.ptr}, {W, S, B}, {1e-5f});
    std::vector<float> got(std::size_t(B) * W), expected(got.size());
    dout.Download(got.data(), got.size() * 4);
    auto bf = [](std::uint16_t bits) {
      std::uint32_t u = std::uint32_t(bits) << 16;
      float f{};
      std::memcpy(&f, &u, 4);
      return f;
    };
    std::vector<float> rw(S);
    for (int s = 0; s < S; ++s) rw[s] = 1.f / (1.f + std::exp(-bf(reader[s])));
    for (int t = 0; t < B; ++t) {
      std::vector<float> x(W);
      double ss = 0.0;
      for (int i = 0; i < W; ++i) {
        float acc = 0.f;
        for (int s_id = 0; s_id < S; ++s_id)
          acc += res[(std::size_t(t) * S + s_id) * W + i] * rw[s_id];
        x[i] = acc;
        ss += double(acc) * double(acc);
      }
      const float inv = 1.f / std::sqrt(float(ss / W) + 1e-5f);
      for (int i = 0; i < W; ++i)
        expected[std::size_t(t) * W + i] = x[i] * inv * bf(weight[i]);
    }
    if (MaxDiff(got, expected) > 1e-4f)
      throw std::runtime_error("read_norm mismatch width=" + std::to_string(W));
  }
  std::cout << "PASS read_norm vector and scalar paths\n";
}

void TestRoute() {
  constexpr int B = 4, E = 512, A = 10;
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  std::vector<float> logits(B * E), bias(E);
  for (auto& value : logits) value = dist(rng);
  for (auto& value : bias) value = dist(rng);
  // The first 20 experts tie above the rest on row 0; the other
  // rows exercise random logits and nonuniform expert bias.
  std::fill_n(bias.begin(),20,1.f);
  std::fill_n(logits.begin(),E,-20.f);
  std::fill_n(logits.begin(),20,1.f);
  DeviceBuffer dl(logits.size() * 4), db(E * 4), dids(B * A * 4), dweights(B * A * 4);
  dl.Upload(logits.data(), logits.size() * 4);
  db.Upload(bias.data(), bias.size() * 4);
  Run(Op::kRoute, {dl.ptr, db.ptr, dids.ptr, dweights.ptr}, {E, A, B}, {2.f});
  std::vector<int> ids(B * A), expected_ids(A);
  std::vector<float> weights(B * A), expected_weights(A);
  dids.Download(ids.data(), ids.size() * 4);
  dweights.Download(weights.data(), weights.size() * 4);
  for (int t = 0; t < B; ++t) {
    DeviceBuffer sl(E * 4), sid(A * 4), sw(A * 4);
    sl.Upload(&logits[std::size_t(t) * E], E * 4);
    Run(Op::kRouteScalar, {sl.ptr, db.ptr, sid.ptr, sw.ptr}, {E, A, 1}, {2.f});
    sid.Download(expected_ids.data(), A * 4);
    sw.Download(expected_weights.data(), A * 4);
    for (int k = 0; k < A; ++k) {
      if (ids[std::size_t(t) * A + k] != expected_ids[k]) throw std::runtime_error("route id mismatch");
      if (weights[std::size_t(t) * A + k] != expected_weights[k]) throw std::runtime_error("route weight mismatch");
    }
  }
  std::cout << "PASS route batch exact\n";
}

void TestArgmax() {
  constexpr int N=262144;
  std::vector<float> logits(N,-std::numeric_limits<float>::infinity());
  DeviceBuffer dl(N*4), ds(nemochonk::gpu::kArgmaxMaxBlocks*4),
               di(nemochonk::gpu::kArgmaxMaxBlocks*4), dr(4);
  auto test=[&](std::uint32_t expected) {
    dl.Upload(logits.data(),logits.size()*4);
    Run(Op::kArgmax,{dl.ptr,ds.ptr,di.ptr,dr.ptr},{N});
    std::uint32_t actual{};
    dr.Download(&actual,4);
    if(actual!=expected)throw std::runtime_error("argmax mismatch");
  };
  test(0);
  logits[0]=std::numeric_limits<float>::quiet_NaN();
  logits[937]=2.f;logits[N-2]=2.f;
  test(937);
  logits[N-1]=3.f;
  test(N-1);
  std::cout<<"PASS argmax full-vocab, ties, NaN, infinity\n";
}

void TestNorm() {
  for (int W : {128, 3072}) {
    const int B = W == 128 ? 5 : 2;
    std::mt19937 rng(55 + W);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<float> x(B * W), weight(W), bias(W);
    for (auto& value : x) value = dist(rng);
    for (auto& value : weight) value = Bf16(dist(rng));
    for (auto& value : bias) value = Bf16(dist(rng));
    std::vector<std::uint16_t> wb(W), bb(W);
    for (int i = 0; i < W; ++i) {
      wb[i] = Bf16Bits(weight[i]);
      bb[i] = Bf16Bits(bias[i]);
    }
    DeviceBuffer dx(x.size() * 4), dy(x.size() * 4), dw(W * 2), db(W * 2);
    dx.Upload(x.data(), x.size() * 4);
    dw.Upload(wb.data(), wb.size() * 2);
    db.Upload(bb.data(), bb.size() * 2);
    for (int kind : {0, 1, 2}) {
      std::vector<float> batch(B * W), single(B * W), expected(B * W);
      Run(Op::kNorm, {dx.ptr, dy.ptr, dw.ptr, kind == 1 ? db.ptr : nullptr},
          {W, B, kind, 1}, {1e-5f});
      dy.Download(batch.data(), batch.size() * 4);
      for (int t = 0; t < B; ++t) {
        DeviceBuffer sx(W * 4), sy(W * 4);
        sx.Upload(&x[std::size_t(t) * W], W * 4);
        Run(Op::kNorm, {sx.ptr, sy.ptr, dw.ptr, kind == 1 ? db.ptr : nullptr},
            {W, 1, kind}, {1e-5f});
        sy.Download(&single[std::size_t(t) * W], W * 4);
        double sum = 0.0, ss = 0.0;
        for (int i = 0; i < W; ++i) {
          const double v = x[std::size_t(t) * W + i];
          sum += v;
          ss += v * v;
        }
        const float mean = kind == 1 ? float(sum / W) : 0.f;
        const float inv = kind == 2
            ? 1.f / std::sqrt(float(ss) + 1e-5f)
            : 1.f / std::sqrt(std::max(0.f, float(ss / W) -
                (kind == 1 ? mean * mean : 0.f)) + 1e-5f);
        for (int i = 0; i < W; ++i) {
          float v = (x[std::size_t(t) * W + i] - (kind == 1 ? mean : 0.f)) * inv;
          v *= weight[i];
          if (kind == 1) v += bias[i];
          expected[std::size_t(t) * W + i] = v;
        }
      }
      if (MaxDiff(batch, single) != 0.f) throw std::runtime_error("norm mismatch");
      if (MaxDiff(batch, expected) > 5e-5f)
        throw std::runtime_error("norm reference mismatch width=" + std::to_string(W) +
                                 " kind=" + std::to_string(kind));
    }
  }
  std::cout << "PASS norm batch shared affine and reference (rms/layernorm/l2)\n";
}

void TestQuant() {
  constexpr int B = 4, G = 32, GPR = 96;
  constexpr int W = GPR;
  std::mt19937 rng(21);
  std::uniform_real_distribution<float> dist(-3.f, 3.f);
  std::vector<float> x(std::size_t(B) * W);
  for (auto& value : x) value = dist(rng);
  DeviceBuffer dx(x.size() * 4), dy(x.size() * 4);
  dx.Upload(x.data(), x.size() * 4);
  Run(Op::kQuantRound, {dx.ptr, dy.ptr}, {B * W, G}, {0.f});
  std::vector<float> batch(B * W), single(B * W);
  dy.Download(batch.data(), batch.size() * 4);
  for (int t = 0; t < B; ++t) {
    DeviceBuffer sx(W * 4), sy(W * 4);
    sx.Upload(&x[std::size_t(t) * W], W * 4);
    Run(Op::kQuantRound, {sx.ptr, sy.ptr}, {W, G}, {0.f});
    sy.Download(&single[std::size_t(t) * W], W * 4);
  }
  if (MaxDiff(batch, single) != 0.f) throw std::runtime_error("quant mismatch");
  DeviceBuffer dbf(batch.size() * 2), dbf2(batch.size() * 2);
  Run(Op::kCastBf16, {dy.ptr, dbf2.ptr}, {B * W});
  Run(Op::kQuantCastBf16, {dx.ptr, dbf.ptr}, {B * W});
  std::vector<std::uint16_t> fused(batch.size()), split(batch.size());
  dbf.Download(fused.data(), fused.size() * 2);
  dbf2.Download(split.data(), split.size() * 2);
  if (fused != split) throw std::runtime_error("quant_cast mismatch");
  std::cout << "PASS quant_round contiguous batch groups exact, quant_cast fused exact\n";
}
}  // namespace

int main() {
  try {
    CheckHip(RuntimeSetDevice(0), "set device");
    TestGemm(16, 256, 7, false);
    TestGemm(16, 256, 7, true);
    TestGemm(8, 4096, 64, true);
    TestGemm(4, 12288, 8, true);
    TestGemmTransposed(16, 256, 7, false);
    TestGemmTransposed(16, 256, 7, true);
    TestGemmTransposed(8, 4096, 64, true);
    TestGemmTransposed(4, 12288, 8, true);
    TestGemvTransposed(128, 3072, false);
    TestGemvTransposed(128, 3072, true);
    TestGemvTransposed(3072, 768, true);
    TestGemvTransposed(4096, 3072, true);
    TestGemvTransposed(16384, 256, true);
    TestGemvTransposed(131072, 32, false);
    TestGemvTransposedBatch(128, 3072, 4, false);
    TestGemvTransposedBatch(128, 3072, 4, true);
    TestGemvTransposedBatch(768, 3072, 3, true);
    TestGemvTransposedBatch(16384, 256, 2, true);
    TestGemvTransposedBatch(131072, 32, 5, false);
    TestWide();
    TestReadNorm();
    TestRoute();
    TestArgmax();
    TestNorm();
    TestQuant();
    CheckHip(RuntimeSynchronize(), "device synchronize");
    std::cout << "ALL PREFILL KERNEL TESTS PASS\n";
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << "\n";
    return 1;
  }
  return 0;
}
