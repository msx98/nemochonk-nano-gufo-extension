#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
void Check(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAIL %s\n", what);
    std::exit(1);
  }
}
void CheckHip(hipError_t st, const char* what) {
  if (st != hipSuccess) {
    std::printf("HIP FAIL %s: %s\n", what, hipGetErrorString(st));
    std::exit(1);
  }
}
void CheckRoc(rocblas_status st, const char* what) {
  if (st != rocblas_status_success) {
    std::printf("ROCBLAS FAIL %s: %d\n", what, int(st));
    std::exit(1);
  }
}
void CheckLt(hipblasStatus_t st, const char* what) {
  if (st != HIPBLAS_STATUS_SUCCESS) {
    std::printf("HIPBLASLT FAIL %s: %d\n", what, int(st));
    std::exit(1);
  }
}

struct Buf {
  void* p{};
  explicit Buf(std::size_t bytes) { CheckHip(hipMalloc(&p, bytes), "hipMalloc"); }
  ~Buf() { if (p) (void)hipFree(p); }
  Buf(const Buf&) = delete;
  Buf& operator=(const Buf&) = delete;
};

uint16_t Bf16(float x) {
  uint32_t u{};
  std::memcpy(&u, &x, 4);
  u += 0x8000u + ((u >> 16) & 1u);
  return uint16_t(u >> 16);
}
float FromBf16(uint16_t x) {
  const uint32_t u = uint32_t(x) << 16;
  float f{};
  std::memcpy(&f, &u, 4);
  return f;
}
float MaxAbs(const std::vector<float>& a, const std::vector<float>& b) {
  float m = 0.f;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

uint64_t g_rng = 1234567;
float RandF() {
  g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
  return (float(int64_t(g_rng >> 40)) / float(1ll << 23)) - 0.5f;
}

void BenchRocblas(rocblas_handle h, const void* w, const void* x, void* y,
                  int N, int K, int B, bool transW, int iters, float* ms) {
  const rocblas_operation op = transW ? rocblas_operation_transpose : rocblas_operation_none;
  const int lda = transW ? K : N;
  const float alpha = 1.f, beta = 0.f;
  auto run = [&]() {
    return rocblas_gemm_ex(h, op, rocblas_operation_none, N, B, K, &alpha,
                           w, rocblas_datatype_bf16_r, lda,
                           x, rocblas_datatype_bf16_r, K,
                           &beta,
                           y, rocblas_datatype_f32_r, N,
                           y, rocblas_datatype_f32_r, N,
                           rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
  };
  CheckRoc(run(), "rocblas warmup");
  CheckHip(hipDeviceSynchronize(), "sync warmup");
  hipEvent_t s{}, e{};
  CheckHip(hipEventCreate(&s), "event");
  CheckHip(hipEventCreate(&e), "event");
  CheckHip(hipEventRecord(s), "record");
  for (int i = 0; i < iters; ++i) CheckRoc(run(), "rocblas run");
  CheckHip(hipEventRecord(e), "record");
  CheckHip(hipDeviceSynchronize(), "sync");
  float total = 0.f;
  CheckHip(hipEventElapsedTime(&total, s, e), "elapsed");
  *ms = total / float(iters);
  (void)hipEventDestroy(s);
  (void)hipEventDestroy(e);
}

struct LtAlgo {
  hipblasLtMatmulDesc_t desc{};
  hipblasLtMatrixLayout_t a{}, b{}, c{};
  hipblasLtMatmulAlgo_t algo{};
  size_t workspace = 0;
  bool ok = false;
};

LtAlgo MakeLtAlgo(hipblasLtHandle_t h, int N, int K, int B, bool transW) {
  LtAlgo r{};
  hipblasOperation_t op = transW ? HIPBLAS_OP_N : HIPBLAS_OP_T;
  CheckLt(hipblasLtMatmulDescCreate(&r.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F), "desc");
  CheckLt(hipblasLtMatmulDescSetAttribute(r.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &op, sizeof(op)), "transA");
  op = HIPBLAS_OP_N;
  CheckLt(hipblasLtMatmulDescSetAttribute(r.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &op, sizeof(op)), "transB");
  const uint64_t arows = transW ? N : K;
  const uint64_t acols = transW ? K : N;
  const int lda = transW ? N : K;
  CheckLt(hipblasLtMatrixLayoutCreate(&r.a, HIP_R_16BF, arows, acols, lda), "layout A");
  CheckLt(hipblasLtMatrixLayoutCreate(&r.b, HIP_R_16BF, K, B, K), "layout B");
  CheckLt(hipblasLtMatrixLayoutCreate(&r.c, HIP_R_32F, N, B, N), "layout C");
  hipblasLtMatmulPreference_t pref{};
  CheckLt(hipblasLtMatmulPreferenceCreate(&pref), "pref");
  const uint64_t max_ws = 32u << 20;
  CheckLt(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)), "pref ws");
  hipblasLtMatmulHeuristicResult_t results[4]{};
  int count = 0;
  hipblasStatus_t hs = hipblasLtMatmulAlgoGetHeuristic(h, r.desc, r.a, r.b, r.c, r.c, pref, 4, results, &count);
  if (hs == HIPBLAS_STATUS_SUCCESS && count > 0 && results[0].state == HIPBLAS_STATUS_SUCCESS) {
    r.algo = results[0].algo;
    r.workspace = results[0].workspaceSize;
    r.ok = true;
  }
  (void)hipblasLtMatmulPreferenceDestroy(pref);
  return r;
}
void DestroyLtAlgo(LtAlgo& r) {
  if (r.desc) (void)hipblasLtMatmulDescDestroy(r.desc);
  if (r.a) (void)hipblasLtMatrixLayoutDestroy(r.a);
  if (r.b) (void)hipblasLtMatrixLayoutDestroy(r.b);
  if (r.c) (void)hipblasLtMatrixLayoutDestroy(r.c);
  r = {};
}
void BenchLt(hipblasLtHandle_t h, LtAlgo& a, const void* w, const void* x, void* y,
             int N, int K, int B, int iters, float* ms) {
  const float alpha = 1.f, beta = 0.f;
  Buf ws(a.workspace ? a.workspace : 4);
  auto run = [&]() {
    return hipblasLtMatmul(h, a.desc, &alpha, w, a.a, x, a.b, &beta, y, a.c, y, a.c,
                           &a.algo, ws.p, a.workspace, nullptr);
  };
  CheckLt(run(), "lt warmup");
  CheckHip(hipDeviceSynchronize(), "lt sync warmup");
  hipEvent_t s{}, e{};
  CheckHip(hipEventCreate(&s), "event");
  CheckHip(hipEventCreate(&e), "event");
  CheckHip(hipEventRecord(s), "record");
  for (int i = 0; i < iters; ++i) CheckLt(run(), "lt run");
  CheckHip(hipEventRecord(e), "record");
  CheckHip(hipDeviceSynchronize(), "lt sync");
  float total = 0.f;
  CheckHip(hipEventElapsedTime(&total, s, e), "elapsed");
  *ms = total / float(iters);
  (void)hipEventDestroy(s);
  (void)hipEventDestroy(e);
}

int Blocks(int64_t n) { return int((n + 127) / 128); }

__device__ float WarpMax(float v) {
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
  return v;
}
__device__ uint16_t Bf16Bits(float x) {
  uint32_t u = __float_as_uint(x);
  uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return uint16_t(u >> 16);
}
__device__ uint8_t PackE4m3(float v) {
  const unsigned sign = signbit(v) ? 128 : 0;
  const float x = fabsf(v);
  if (isnan(x)) return uint8_t(sign | 127);
  if (x >= 448.f) return uint8_t(sign | 126);
  if (x < 0.015625f) return uint8_t(sign | int(rintf(ldexpf(x, 9))));
  int e;
  frexpf(x, &e);
  --e;
  int s = int(rintf(ldexpf(x, 3 - e)));
  if (s == 16) { ++e; s = 8; }
  return uint8_t(sign | ((e + 7) * 8 + s - 8));
}
__device__ float E4m3(uint8_t x) {
  const uint32_t sign = uint32_t(x & 128u) << 24;
  const uint32_t e = (x >> 3) & 15u, m = x & 7u;
  if (e == 0) {
    if (m == 0) return __uint_as_float(sign);
    const float v = float(m) * 0.001953125f;
    return sign ? -v : v;
  }
  if (e == 15 && m == 7) return __uint_as_float(sign | 0x7fc00000u);
  return __uint_as_float(sign | ((e + 120u) << 23) | (m << 20));
}
__device__ float BlockScale(float amax) {
  const float x = amax / 448.f;
  if (x == 0.f) return 0.f;
  return __uint_as_float((__float_as_uint(x) + 0x7fffffu) & 0x7f800000u);
}

__global__ void kCast(const float* in, uint16_t* out, int64_t n) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = Bf16Bits(in[i]);
}
__global__ void kQuantRound(const float* in, float* out, int64_t groups) {
  const int g = blockIdx.x;
  if (g >= groups) return;
  const int i = threadIdx.x;
  const float v = in[int64_t(g) * 32 + i];
  __shared__ float tmp[32];
  const float s = BlockScale(WarpMax(fabsf(v)));
  out[int64_t(g) * 32 + i] = s == 0.f ? 0.f : E4m3(PackE4m3(v / s)) * s;
}
__global__ void kQuantCast(const float* in, uint16_t* out, int64_t groups) {
  const int g = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  if (g >= groups) return;
  const int64_t idx = int64_t(g) * 32 + lane;
  const float v = in[idx];
  const float s = BlockScale(WarpMax(fabsf(v)));
  const float q = s == 0.f ? 0.f : E4m3(PackE4m3(v / s)) * s;
  out[idx] = Bf16Bits(q);
}

__global__ void kGemvRow(const uint16_t* w, const float* x, float* y, int rows, int cols) {
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (row >= rows) return;
  const uint16_t* wr = w + int64_t(row) * cols;
  float acc = 0.f;
  if ((cols & 7) == 0) {
    const uint4* wv = reinterpret_cast<const uint4*>(wr);
    const int nvec = cols / 8;
    for (int i = lane; i < nvec; i += 32) {
      const uint4 raw = wv[i];
      const uint16_t* e = reinterpret_cast<const uint16_t*>(&raw);
      const int base = i * 8;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint32_t u = uint32_t(e[j]) << 16;
        acc = fmaf(__uint_as_float(u), x[base + j], acc);
      }
    }
  } else {
    for (int i = lane; i < cols; i += 32) {
      const uint32_t u = uint32_t(wr[i]) << 16;
      acc = fmaf(__uint_as_float(u), x[i], acc);
    }
  }
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(~0ull, acc, off, 32);
  if (lane == 0) y[row] = acc;
}
__global__ void kGemvTransposed(const uint16_t* wt, const float* x, float* y, int rows, int cols) {
  // wt is [cols, rows]; block covers 256 consecutive output columns.
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= rows) return;
  float acc = 0.f;
  for (int k = 0; k < cols; ++k) {
    const uint16_t raw = wt[int64_t(k) * rows + c];
    const uint32_t u = uint32_t(raw) << 16;
    acc = fmaf(__uint_as_float(u), x[k], acc);
  }
  y[c] = acc;
}
__global__ void kGemvTransposedVec(const uint16_t* wt, const float* x, float* y, int rows, int cols) {
  // Each thread owns 8 columns; block covers 2048 contiguous columns.
  const int c = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
  if (c >= rows) return;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  __shared__ float xs[64];
  for (int k0 = 0; k0 < cols; k0 += 64) {
    const int rem = cols - k0;
    const int kn = rem < 64 ? rem : 64;
    if (threadIdx.x < kn) xs[threadIdx.x] = x[k0 + threadIdx.x];
    __syncthreads();
    for (int kk = 0; kk < kn; ++kk) {
      const int k = k0 + kk;
      const uint4 raw = *reinterpret_cast<const uint4*>(wt + int64_t(k) * rows + c);
      const uint16_t* e = reinterpret_cast<const uint16_t*>(&raw);
      const float xv = xs[kk];
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint32_t u = uint32_t(e[j]) << 16;
        acc[j] = fmaf(__uint_as_float(u), xv, acc[j]);
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int j = 0; j < 8; ++j) y[c + j] = acc[j];
}

__global__ void kGemvTransposedScalar(const uint16_t* wt, const float* x, float* y, int rows, int cols) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= rows) return;
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  int k = 0;
  for (; k + 3 < cols; k += 4) {
    const uint32_t u0 = uint32_t(wt[int64_t(k) * rows + c]) << 16;
    const uint32_t u1 = uint32_t(wt[int64_t(k + 1) * rows + c]) << 16;
    const uint32_t u2 = uint32_t(wt[int64_t(k + 2) * rows + c]) << 16;
    const uint32_t u3 = uint32_t(wt[int64_t(k + 3) * rows + c]) << 16;
    a0 = fmaf(__uint_as_float(u0), x[k], a0);
    a1 = fmaf(__uint_as_float(u1), x[k + 1], a1);
    a2 = fmaf(__uint_as_float(u2), x[k + 2], a2);
    a3 = fmaf(__uint_as_float(u3), x[k + 3], a3);
  }
  for (; k < cols; ++k) {
    const uint32_t u = uint32_t(wt[int64_t(k) * rows + c]) << 16;
    a0 = fmaf(__uint_as_float(u), x[k], a0);
  }
  y[c] = (a0 + a1) + (a2 + a3);
}
__global__ void kGemvTrSplit(const uint16_t* wt, const float* x, float* part, int rows, int cols, int splits) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int sp = blockIdx.y;
  if (c >= rows) return;
  const int k0 = int(int64_t(sp) * cols / splits);
  const int k1 = int(int64_t(sp + 1) * cols / splits);
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  int k = k0;
  for (; k + 3 < k1; k += 4) {
    const uint32_t u0 = uint32_t(wt[int64_t(k) * rows + c]) << 16;
    const uint32_t u1 = uint32_t(wt[int64_t(k + 1) * rows + c]) << 16;
    const uint32_t u2 = uint32_t(wt[int64_t(k + 2) * rows + c]) << 16;
    const uint32_t u3 = uint32_t(wt[int64_t(k + 3) * rows + c]) << 16;
    a0 = fmaf(__uint_as_float(u0), x[k], a0);
    a1 = fmaf(__uint_as_float(u1), x[k + 1], a1);
    a2 = fmaf(__uint_as_float(u2), x[k + 2], a2);
    a3 = fmaf(__uint_as_float(u3), x[k + 3], a3);
  }
  for (; k < k1; ++k) {
    const uint32_t u = uint32_t(wt[int64_t(k) * rows + c]) << 16;
    a0 = fmaf(__uint_as_float(u), x[k], a0);
  }
  part[int64_t(sp) * rows + c] = (a0 + a1) + (a2 + a3);
}
__global__ void kGemvTrSplitVec(const uint16_t* wt, const float* x, float* part, int rows, int cols, int splits) {
  const int c = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
  const int sp = blockIdx.y;
  if (c >= rows) return;
  const int k0 = int(int64_t(sp) * cols / splits);
  const int k1 = int(int64_t(sp + 1) * cols / splits);
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int k = k0; k < k1; ++k) {
    const uint4 raw = *reinterpret_cast<const uint4*>(wt + int64_t(k) * rows + c);
    const uint16_t* e = reinterpret_cast<const uint16_t*>(&raw);
    const float xv = x[k];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t u = uint32_t(e[j]) << 16;
      acc[j] = fmaf(__uint_as_float(u), xv, acc[j]);
    }
  }
  float* dst = splits == 1 ? nullptr : part + int64_t(sp) * rows + c;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    (void)dst;
  }
  if (splits == 1) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      // y is the fourth kernel pointer arithmetic below; handled by caller writing to part for all cases
    }
  }
  #pragma unroll
  for (int j = 0; j < 8; ++j) part[int64_t(sp) * rows + c + j] = acc[j];
}
__global__ void kGemvReduce(const float* part, float* y, int rows, int splits) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= rows) return;
  float v = 0.f;
  for (int s = 0; s < splits; ++s) v += part[int64_t(s) * rows + c];
  y[c] = v;
}

void RunGemmCase(int N, int K, int B, bool with_lt) {
  const int iters = (int64_t(N) * K * B > 8000000000ll) ? 3 : 8;
  Buf w_row(std::size_t(N) * K * 2), w_tr(std::size_t(N) * K * 2);
  Buf dx(std::size_t(B) * K * 2), dy_t(std::size_t(B) * N * 4), dy_n(std::size_t(B) * N * 4);
  Buf dy_lt_t(std::size_t(B) * N * 4), dy_lt_n(std::size_t(B) * N * 4);
  std::vector<uint16_t> w(std::size_t(N) * K), wt(std::size_t(N) * K);
  const float scale = 1.f / std::sqrt(float(K));
  for (int r = 0; r < N; ++r) {
    for (int c = 0; c < K; ++c) {
      const uint16_t v = Bf16(RandF() * 2.f * scale);
      w[std::size_t(r) * K + c] = v;
      wt[std::size_t(c) * N + r] = v;
    }
  }
  std::vector<uint16_t> x(std::size_t(B) * K);
  for (auto& v : x) v = Bf16(RandF() * 2.f);
  CheckHip(hipMemcpy(w_row.p, w.data(), w.size() * 2, hipMemcpyHostToDevice), "copy w");
  CheckHip(hipMemcpy(w_tr.p, wt.data(), wt.size() * 2, hipMemcpyHostToDevice), "copy wt");
  CheckHip(hipMemcpy(dx.p, x.data(), x.size() * 2, hipMemcpyHostToDevice), "copy x");
  rocblas_handle h{};
  CheckRoc(rocblas_create_handle(&h), "roc handle");
  float ms_t = 0.f, ms_n = 0.f;
  BenchRocblas(h, w_row.p, dx.p, dy_t.p, N, K, B, true, iters, &ms_t);
  BenchRocblas(h, w_tr.p, dx.p, dy_n.p, N, K, B, false, iters, &ms_n);
  std::vector<float> ref(std::size_t(B) * N), got(std::size_t(B) * N);
  CheckHip(hipMemcpy(ref.data(), dy_t.p, ref.size() * 4, hipMemcpyDeviceToHost), "dl t");
  CheckHip(hipMemcpy(got.data(), dy_n.p, got.size() * 4, hipMemcpyDeviceToHost), "dl n");
  const float max_n = MaxAbs(ref, got);
  std::printf("GEMM N=%d K=%d B=%d roc_T=%.4f ms roc_N=%.4f ms ratio=%.3f max_abs_N=%.4g",
              N, K, B, ms_t, ms_n, ms_t / ms_n, max_n);
  if (with_lt) {
    hipblasLtHandle_t lh{};
    CheckLt(hipblasLtCreate(&lh), "lt create");
    auto a_t = MakeLtAlgo(lh, N, K, B, true);
    auto a_n = MakeLtAlgo(lh, N, K, B, false);
    if (a_t.ok) {
      BenchLt(lh, a_t, w_row.p, dx.p, dy_lt_t.p, N, K, B, iters, &ms_t);
      CheckHip(hipMemcpy(got.data(), dy_lt_t.p, got.size() * 4, hipMemcpyDeviceToHost), "dl lt t");
      std::printf(" lt_T=%.4f ms(%zuB,err=%.4g)", ms_t, a_t.workspace, MaxAbs(ref, got));
    } else std::printf(" lt_T=NA");
    if (a_n.ok) {
      BenchLt(lh, a_n, w_tr.p, dx.p, dy_lt_n.p, N, K, B, iters, &ms_n);
      CheckHip(hipMemcpy(got.data(), dy_lt_n.p, got.size() * 4, hipMemcpyDeviceToHost), "dl lt n");
      std::printf(" lt_N=%.4f ms(%zuB,err=%.4g)", ms_n, a_n.workspace, MaxAbs(ref, got));
    } else std::printf(" lt_N=NA");
    DestroyLtAlgo(a_t);
    DestroyLtAlgo(a_n);
    (void)hipblasLtDestroy(lh);
  }
  std::printf("\n");
  (void)rocblas_destroy_handle(h);
  (void)hipDeviceSynchronize();
}

void RunCastCase(int B, int K) {
  const int64_t n = int64_t(B) * K;
  Buf in(n * 4), quant(n * 4), out(n * 2);
  std::vector<float> h(n);
  for (auto& v : h) v = RandF() * 4.f;
  CheckHip(hipMemcpy(in.p, h.data(), h.size() * 4, hipMemcpyHostToDevice), "cast copy");
  auto time_kernel = [&](auto launch) {
    launch();
    CheckHip(hipDeviceSynchronize(), "sync warmup");
    hipEvent_t s{}, e{};
    CheckHip(hipEventCreate(&s), "event");
    CheckHip(hipEventCreate(&e), "event");
    CheckHip(hipEventRecord(s), "record");
    for (int i = 0; i < 20; ++i) launch();
    CheckHip(hipEventRecord(e), "record");
    CheckHip(hipDeviceSynchronize(), "sync");
    float ms = 0.f;
    CheckHip(hipEventElapsedTime(&ms, s, e), "elapsed");
    (void)hipEventDestroy(s);
    (void)hipEventDestroy(e);
    return ms / 20.f;
  };
  const float cast_ms = time_kernel([&]() {
    kCast<<<Blocks(n), 128>>>(static_cast<const float*>(in.p), static_cast<uint16_t*>(out.p), n);
  });
  const float quant_ms = time_kernel([&]() {
    kQuantRound<<<int(n / 32), 32>>>(static_cast<const float*>(in.p), static_cast<float*>(quant.p), n / 32);
  });
  const float quant_cast_ms = time_kernel([&]() {
    kQuantCast<<<int((n / 32 + 3) / 4), 128>>>(static_cast<const float*>(in.p), static_cast<uint16_t*>(out.p), n / 32);
  });
  std::printf("CAST B=%d K=%d n=%lld cast=%.4f ms quant_round=%.4f ms quant+cast=%.4f ms fused_quant_cast=%.4f ms\n",
              B, K, (long long)n, cast_ms, quant_ms, quant_ms + cast_ms, quant_cast_ms);
  (void)hipDeviceSynchronize();
}

void RunGemvCase(int N, int K) {
  Buf w(std::size_t(N) * K * 2), wt(std::size_t(N) * K * 2), dx(K * 4), dy1(N * 4), dy2(N * 4), dy3(N * 4);
  std::vector<uint16_t> h(std::size_t(N) * K), ht(std::size_t(N) * K);
  const float scale = 1.f / std::sqrt(float(K));
  for (int r = 0; r < N; ++r) {
    for (int c = 0; c < K; ++c) {
      const uint16_t v = Bf16(RandF() * 2.f * scale);
      h[std::size_t(r) * K + c] = v;
      ht[std::size_t(c) * N + r] = v;
    }
  }
  std::vector<float> x(K);
  for (auto& v : x) v = RandF() * 2.f;
  CheckHip(hipMemcpy(w.p, h.data(), h.size() * 2, hipMemcpyHostToDevice), "gemv copy w");
  CheckHip(hipMemcpy(wt.p, ht.data(), ht.size() * 2, hipMemcpyHostToDevice), "gemv copy wt");
  CheckHip(hipMemcpy(dx.p, x.data(), x.size() * 4, hipMemcpyHostToDevice), "gemv copy x");
  // Rocblas BF16 GEMV is not available; run row-major vector gemm as a baseline reference.
  rocblas_handle hnd{};
  CheckRoc(rocblas_create_handle(&hnd), "roc handle");
  const float alpha = 1.f, beta = 0.f;
  CheckRoc(rocblas_gemm_ex(hnd, rocblas_operation_transpose, rocblas_operation_none, N, 1, K, &alpha,
                           w.p, rocblas_datatype_bf16_r, K, dx.p, rocblas_datatype_bf16_r, K,
                           &beta, dy1.p, rocblas_datatype_f32_r, N,
                           dy1.p, rocblas_datatype_f32_r, N,
                           rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0), "ref gemm");
  CheckHip(hipDeviceSynchronize(), "ref sync");
  (void)rocblas_destroy_handle(hnd);
  std::vector<float> ref(N), got(N), got2(N), got3(N);
  CheckHip(hipMemcpy(ref.data(), dy1.p, ref.size() * 4, hipMemcpyDeviceToHost), "dl ref");

  auto time_kernel = [&](auto launch) {
    launch();
    CheckHip(hipDeviceSynchronize(), "sync warmup");
    hipEvent_t s{}, e{};
    CheckHip(hipEventCreate(&s), "event");
    CheckHip(hipEventCreate(&e), "event");
    CheckHip(hipEventRecord(s), "record");
    const int iters = 10;
    for (int i = 0; i < iters; ++i) launch();
    CheckHip(hipEventRecord(e), "record");
    CheckHip(hipDeviceSynchronize(), "sync");
    float ms = 0.f;
    CheckHip(hipEventElapsedTime(&ms, s, e), "elapsed");
    (void)hipEventDestroy(s);
    (void)hipEventDestroy(e);
    return ms / float(iters);
  };
  // The hipcc build uses __HIPCC__; FromBf16 is device-only, so compute reference in kernel path.
  const float row_ms = time_kernel([&]() {
    kGemvRow<<<int((N + 3) / 4), 128>>>(static_cast<const uint16_t*>(w.p), static_cast<const float*>(dx.p), static_cast<float*>(dy1.p), N, K);
  });
  CheckHip(hipMemcpy(got.data(), dy1.p, got.size() * 4, hipMemcpyDeviceToHost), "dl row");
  const float tr_ms = time_kernel([&]() {
    kGemvTransposed<<<int((N + 127) / 128), 128>>>(static_cast<const uint16_t*>(wt.p), static_cast<const float*>(dx.p), static_cast<float*>(dy2.p), N, K);
  });
  CheckHip(hipMemcpy(got2.data(), dy2.p, got2.size() * 4, hipMemcpyDeviceToHost), "dl tr");
  const bool vec_ok = (N % 8) == 0;
  float trvec_ms = 0.f;
  if (vec_ok) {
    trvec_ms = time_kernel([&]() {
      kGemvTransposedVec<<<int((N / 8 + 127) / 128), 128>>>(static_cast<const uint16_t*>(wt.p), static_cast<const float*>(dx.p), static_cast<float*>(dy3.p), N, K);
    });
    CheckHip(hipMemcpy(got3.data(), dy3.p, got3.size() * 4, hipMemcpyDeviceToHost), "dl trvec");
  }
  float scalar_ms = 0.f;
  {
    scalar_ms = time_kernel([&]() {
      kGemvTransposedScalar<<<int((N + 127) / 128), 128>>>(static_cast<const uint16_t*>(wt.p), static_cast<const float*>(dx.p), static_cast<float*>(dy2.p), N, K);
    });
    CheckHip(hipMemcpy(got2.data(), dy2.p, got2.size() * 4, hipMemcpyDeviceToHost), "dl scalar");
  }
  int splits = 1;
  const int col_blocks = (N + 127) / 128;
  while (col_blocks * splits < 256 && splits < 32) splits *= 2;
  Buf part(std::size_t(splits) * N * 4);
  float split_ms = 0.f;
  if (splits > 1) {
    split_ms = time_kernel([&]() {
      kGemvTrSplit<<<dim3(col_blocks, splits), 128>>>(static_cast<const uint16_t*>(wt.p), static_cast<const float*>(dx.p), static_cast<float*>(part.p), N, K, splits);
      kGemvReduce<<<int((N + 127) / 128), 128>>>(static_cast<const float*>(part.p), static_cast<float*>(dy3.p), N, splits);
    });
    CheckHip(hipMemcpy(got3.data(), dy3.p, got3.size() * 4, hipMemcpyDeviceToHost), "dl split");
  }
  // Vectorized split kernel for larger N, or scalar split for small N.
  int splits_v = 1;
  if (N >= 16384 && (N % 8) == 0) {
    const int cb = (N / 8 + 127) / 128;
    while (cb * splits_v < 128 && splits_v < 16) splits_v *= 2;
    Buf partv(std::size_t(splits_v) * N * 4);
    float vs_ms = 0.f;
    auto launch_v = [&]() {
      kGemvTrSplitVec<<<dim3(cb, splits_v), 128>>>(static_cast<const uint16_t*>(wt.p), static_cast<const float*>(dx.p), static_cast<float*>(partv.p), N, K, splits_v);
      if (splits_v > 1) kGemvReduce<<<int((N + 127) / 128), 128>>>(static_cast<const float*>(partv.p), static_cast<float*>(dy3.p), N, splits_v);
      else {
        CheckHip(hipMemcpy(dy3.p, partv.p, std::size_t(N) * 4, hipMemcpyDeviceToDevice), "copy v");
      }
    };
    vs_ms = time_kernel(launch_v);
    CheckHip(hipMemcpy(got3.data(), dy3.p, got3.size() * 4, hipMemcpyDeviceToHost), "dl vecsplit");
    std::printf(" VECSPLIT splits=%d ms=%.4f err=%.4g", splits_v, vs_ms, MaxAbs(got, got3));
  }
  Buf flush(64u << 20);
  auto time_cold = [&](auto launch) {
    launch();
    CheckHip(hipDeviceSynchronize(), "cold warmup");
    hipEvent_t ev_s[8]{}, ev_e[8]{};
    const int it = 8;
    for (int i = 0; i < it; ++i) {
      CheckHip(hipEventCreate(&ev_s[i]), "ev");
      CheckHip(hipEventCreate(&ev_e[i]), "ev");
      CheckHip(hipMemset(flush.p, i, 64u << 20), "flush");
      CheckHip(hipEventRecord(ev_s[i]), "rec");
      launch();
      CheckHip(hipEventRecord(ev_e[i]), "rec");
      CheckHip(hipDeviceSynchronize(), "sync");
    }
    float sum = 0.f;
    for (int i = 0; i < it; ++i) {
      float ms = 0.f;
      CheckHip(hipEventElapsedTime(&ms, ev_s[i], ev_e[i]), "elapsed");
      sum += ms;
      (void)hipEventDestroy(ev_s[i]);
      (void)hipEventDestroy(ev_e[i]);
    }
    return sum / float(it);
  };
  const float row_cold = time_cold([&]() {
    kGemvRow<<<int((N + 3) / 4), 128>>>(static_cast<const uint16_t*>(w.p), static_cast<const float*>(dx.p), static_cast<float*>(dy1.p), N, K);
  });
  const float split_cold = time_cold([&]() {
    kGemvTrSplit<<<dim3(col_blocks, splits), 128>>>(static_cast<const uint16_t*>(wt.p), static_cast<const float*>(dx.p), static_cast<float*>(part.p), N, K, splits);
    if (splits > 1) kGemvReduce<<<int((N + 127) / 128), 128>>>(static_cast<const float*>(part.p), static_cast<float*>(dy2.p), N, splits);
    else CheckHip(hipMemcpy(dy2.p, part.p, std::size_t(N) * 4, hipMemcpyDeviceToDevice), "copy s");
  });
  std::printf("GEMV N=%d K=%d row=%.4f tr=%.4f trvec=%.4f scalar=%.4f(err=%.4g) split%d=%.4f(err=%.4g) scalar/row=%.3f split/row=%.3f COLD row=%.4f split=%.4f ratio=%.3f\n",
              N, K, row_ms, tr_ms, trvec_ms, scalar_ms, MaxAbs(got, got2),
              splits, split_ms, splits > 1 ? MaxAbs(got, got3) : 0.f,
              scalar_ms / row_ms, splits > 1 ? split_ms / row_ms : 0.f,
              row_cold, split_cold, split_cold / row_cold);
  (void)hipDeviceSynchronize();
}
}  // namespace

int main(int argc, char** argv) {
  CheckHip(hipSetDevice(0), "set device");
  const char* mode = argc > 1 ? argv[1] : "all";
  if (std::strcmp(mode, "lt") == 0) {
    std::printf("MODE lt\n");
    const int shapes[][2] = {
      {3072, 3072}, {9216, 3072}, {4608, 3072}, {4096, 3072},
      {3072, 4096}, {12288, 3072}, {3072, 12288}, {3072, 6144}
    };
    for (const auto& s : shapes) {
      for (int B : {4, 1024}) RunGemmCase(s[0], s[1], B, true);
    }
  }
  if (std::strcmp(mode, "all") == 0 || std::strcmp(mode, "gemm") == 0) {
    const bool with_lt = false;
    std::printf("MODE gemm\n");
    const int shapes[][2] = {
      {3072, 3072}, {9216, 3072}, {4608, 3072}, {1536, 3072}, {3072, 1536},
      {72, 3072}, {24, 3072}, {4, 3072}, {256, 3072}, {4096, 3072}, {3072, 4096},
      {512, 3072}, {128, 3072}, {768, 3072}, {3072, 768}, {12288, 3072},
      {3072, 12288}, {3072, 6144}
    };
    for (const auto& s : shapes) {
      for (int B : {4, 1024}) RunGemmCase(s[0], s[1], B, with_lt);
    }
  }
  if (std::strcmp(mode, "all") == 0 || std::strcmp(mode, "gemv") == 0) {
    std::printf("MODE gemv\n");
    const int shapes[][2] = {
      {3072, 3072}, {9216, 3072}, {4608, 3072}, {1536, 3072}, {3072, 1536},
      {72, 3072}, {24, 3072}, {4, 3072}, {256, 3072}, {4096, 3072}, {3072, 4096},
      {512, 3072}, {128, 3072}, {768, 3072}, {3072, 768}, {12288, 3072},
      {3072, 12288}, {3072, 6144},
      {262144, 3072}
    };
    for (const auto& s : shapes) RunGemvCase(s[0], s[1]);
  }
  if (std::strcmp(mode, "all") == 0 || std::strcmp(mode, "cast") == 0) {
    std::printf("MODE cast\n");
    RunCastCase(1024, 3072);
    RunCastCase(1024, 12288);
    RunCastCase(1024, 768);
    RunCastCase(4, 3072);
  }
  return 0;
}
