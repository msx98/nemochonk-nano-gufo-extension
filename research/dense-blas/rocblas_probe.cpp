#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(rocblas_status s, const char* what) {
  if (s != rocblas_status_success) { std::printf("FAIL %s status=%d\n", what, int(s)); std::exit(1); }
}
static void bench(rocblas_handle h, int N, int K, int B, bool transW, int iters) {
  void* w=nullptr; void* x=nullptr; void* y=nullptr;
  hipMalloc(&w, size_t(N)*K*2); hipMalloc(&x, size_t(B)*K*2); hipMalloc(&y, size_t(B)*N*4);
  hipMemset(w, 0, size_t(N)*K*2); hipMemset(x, 0, size_t(B)*K*2);
  rocblas_operation op = transW ? rocblas_operation_transpose : rocblas_operation_none;
  int lda = transW ? K : N;
  const float alpha=1.f,beta=0.f;
  auto run=[&](){
    return rocblas_gemm_ex(h, op, rocblas_operation_none, N, B, K, &alpha,
        w, rocblas_datatype_bf16_r, lda,
        x, rocblas_datatype_bf16_r, K,
        &beta, y, rocblas_datatype_f32_r, N,
        y, rocblas_datatype_f32_r, N,
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
  };
  check(run(), "warmup");
  hipDeviceSynchronize();
  hipEvent_t s,e; hipEventCreate(&s); hipEventCreate(&e);
  hipEventRecord(s);
  for(int i=0;i<iters;++i) check(run(), "run");
  hipEventRecord(e); hipDeviceSynchronize();
  float ms=0; hipEventElapsedTime(&ms,s,e); ms/=iters;
  double gf=2.0*N*K*B/(ms*1e6);
  std::printf("N=%d K=%d B=%d layout=%s ms=%.4f GFLOPS=%.1f\n",N,K,B,transW?"W_T":"W_NK",ms,gf);
  hipEventDestroy(s); hipEventDestroy(e); hipFree(w); hipFree(x); hipFree(y);
}
int main(){
  rocblas_handle h; rocblas_create_handle(&h);
  for (auto shape : {std::pair{3072,3072}, {9216,3072}, {4608,3072}, {1536,3072}, {3072,1536}, {768,3072}, {3072,768}, {4096,3072}, {3072,4096}, {12288,3072}, {3072,12288}}) {
    bench(h, shape.first, shape.second, 1024, true, 20);
    bench(h, shape.first, shape.second, 1024, false, 20);
  }
  rocblas_destroy_handle(h);
  return 0;
}
