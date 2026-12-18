#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
void CheckCuda(cudaError_t st, const char* what) {
  if (st != cudaSuccess) {
    std::printf("CUDA FAIL %s: %s\n", what, cudaGetErrorString(st));
    std::exit(1);
  }
}
void CheckCublas(cublasStatus_t st, const char* what) {
  if (st != CUBLAS_STATUS_SUCCESS) {
    std::printf("CUBLAS FAIL %s: %d\n", what, int(st));
    std::exit(1);
  }
}
struct Buf {
  void* p{};
  explicit Buf(std::size_t bytes) { CheckCuda(cudaMalloc(&p, bytes), "cudaMalloc"); }
  ~Buf() { if (p) (void)cudaFree(p); }
  Buf(const Buf&) = delete;
  Buf& operator=(const Buf&) = delete;
};
uint16_t Bf16(float x) {
  uint32_t u{};
  std::memcpy(&u, &x, 4);
  u += 0x8000u + ((u >> 16) & 1u);
  return uint16_t(u >> 16);
}
void Bench(cublasHandle_t h, const void* w, const void* x, void* y,
           int N, int K, int B, bool transW, int iters, float* ms) {
  const cublasOperation_t op = transW ? CUBLAS_OP_T : CUBLAS_OP_N;
  const int lda = transW ? K : N;
  const float alpha = 1.f, beta = 0.f;
  auto run = [&]() {
    return cublasGemmEx(h, op, CUBLAS_OP_N, N, B, K, &alpha,
                        w, CUDA_R_16BF, lda, x, CUDA_R_16BF, K,
                        &beta, y, CUDA_R_32F, N,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  };
  CheckCublas(run(), "warmup");
  CheckCuda(cudaDeviceSynchronize(), "sync");
  cudaEvent_t s{}, e{};
  CheckCuda(cudaEventCreate(&s), "ev");
  CheckCuda(cudaEventCreate(&e), "ev");
  CheckCuda(cudaEventRecord(s), "rec");
  for (int i = 0; i < iters; ++i) CheckCublas(run(), "run");
  CheckCuda(cudaEventRecord(e), "rec");
  CheckCuda(cudaDeviceSynchronize(), "sync");
  float total = 0.f;
  CheckCuda(cudaEventElapsedTime(&total, s, e), "elapsed");
  *ms = total / float(iters);
  (void)cudaEventDestroy(s);
  (void)cudaEventDestroy(e);
}
void Run(int N, int K, int B) {
  Buf wr(std::size_t(N) * K * 2), wt(std::size_t(N) * K * 2);
  Buf dx(std::size_t(B) * K * 2), dy1(std::size_t(B) * N * 4), dy2(std::size_t(B) * N * 4);
  std::vector<uint16_t> w(std::size_t(N) * K), wtv(std::size_t(N) * K);
  uint64_t rng = 12345;
  auto rnd = [&]() {
    rng = rng * 6364136223846793005ull + 1442695040888963407ull;
    return float(int64_t(rng >> 40)) / float(1ll << 23) - 0.5f;
  };
  for (int r = 0; r < N; ++r) {
    for (int c = 0; c < K; ++c) {
      const uint16_t v = Bf16(rnd());
      w[std::size_t(r) * K + c] = v;
      wtv[std::size_t(c) * N + r] = v;
    }
  }
  std::vector<uint16_t> x(std::size_t(B) * K);
  for (auto& v : x) v = Bf16(rnd());
  CheckCuda(cudaMemcpy(wr.p, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "copy");
  CheckCuda(cudaMemcpy(wt.p, wtv.data(), wtv.size() * 2, cudaMemcpyHostToDevice), "copy");
  CheckCuda(cudaMemcpy(dx.p, x.data(), x.size() * 2, cudaMemcpyHostToDevice), "copy");
  cublasHandle_t h{};
  CheckCublas(cublasCreate(&h), "create");
  const int iters = (int64_t(N) * K * B > 8000000000ll) ? 3 : 8;
  float ms_t = 0.f, ms_n = 0.f;
  Bench(h, wr.p, dx.p, dy1.p, N, K, B, true, iters, &ms_t);
  Bench(h, wt.p, dx.p, dy2.p, N, K, B, false, iters, &ms_n);
  std::vector<float> a(std::size_t(B) * N), b(std::size_t(B) * N);
  CheckCuda(cudaMemcpy(a.data(), dy1.p, a.size() * 4, cudaMemcpyDeviceToHost), "dl");
  CheckCuda(cudaMemcpy(b.data(), dy2.p, b.size() * 4, cudaMemcpyDeviceToHost), "dl");
  float max_abs = 0.f;
  for (std::size_t i = 0; i < a.size(); ++i) max_abs = std::max(max_abs, std::fabs(a[i] - b[i]));
  std::printf("CUDA GEMM N=%d K=%d B=%d opT=%.4f ms opN=%.4f ms ratio=%.3f max_abs=%.4g\n",
              N, K, B, ms_t, ms_n, ms_t / ms_n, max_abs);
  (void)cublasDestroy(h);
  (void)cudaDeviceSynchronize();
}
}  // namespace

int main() {
  CheckCuda(cudaSetDevice(0), "set");
  const int shapes[][2] = {{3072, 3072}, {9216, 3072}, {4096, 3072},
                           {3072, 4096}, {12288, 3072}, {3072, 12288}, {3072, 6144}};
  for (const auto& s : shapes) {
    for (int B : {4, 1024}) Run(s[0], s[1], B);
  }
  return 0;
}
