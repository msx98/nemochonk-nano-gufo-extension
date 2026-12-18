// Pixtral/Mistral3 vision tower kernels, compiled for both HIP and CUDA.
#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define RT(x) hip##x
#else
#include <cuda_runtime.h>
#define RT(x) cuda##x
#endif


#include <cstdlib>
#if defined(__HIPCC__)
#include <rocwmma/rocwmma.hpp>
namespace vwm = rocwmma;
using VBf16 = rocwmma::bfloat16_t;
#else
#include <cuda_bf16.h>
#include <mma.h>
namespace vwm = nvcuda::wmma;
using VBf16 = __nv_bfloat16;
#endif

namespace {
__device__ inline float Bf16ToFloat(std::uint16_t h) {
  union { std::uint32_t u; float f; } v;
  v.u = static_cast<std::uint32_t>(h) << 16;
  return v.f;
}

constexpr int kBm = 64;
constexpr int kBn = 64;
constexpr int kBk = 16;

__global__ void gemm_bf16_kernel(const float* a, const std::uint16_t* w, float* c,
                                 int m, int n, int k) {
  __shared__ float as[kBk][kBm];
  __shared__ float bs[kBk][kBn];
  const int tx = threadIdx.x & 15;
  const int ty = threadIdx.x >> 4;
  const int m0 = blockIdx.y * kBm;
  const int n0 = blockIdx.x * kBn;
  float acc[4][4] = {};
  for (int k0 = 0; k0 < k; k0 += kBk) {
    for (int i = threadIdx.x; i < kBm * kBk; i += 256) {
      const int r = i / kBk;
      const int q = i % kBk;
      const int row = m0 + r;
      const int col = k0 + q;
      as[q][r] = (row < m && col < k) ? a[static_cast<std::size_t>(row) * k + col] : 0.f;
    }
    for (int i = threadIdx.x; i < kBn * kBk; i += 256) {
      const int r = i / kBk;
      const int q = i % kBk;
      const int row = n0 + r;
      const int col = k0 + q;
      bs[q][r] = (row < n && col < k)
                     ? Bf16ToFloat(w[static_cast<std::size_t>(row) * k + col])
                     : 0.f;
    }
    __syncthreads();
    for (int q = 0; q < kBk; ++q) {
      float av[4];
      float bv[4];
      for (int t = 0; t < 4; ++t) {
        av[t] = as[q][ty + 16 * t];
        bv[t] = bs[q][tx + 16 * t];
      }
      for (int r = 0; r < 4; ++r) {
        for (int s = 0; s < 4; ++s) acc[r][s] = fmaf(av[r], bv[s], acc[r][s]);
      }
    }
    __syncthreads();
  }
  for (int r = 0; r < 4; ++r) {
    const int row = m0 + ty + 16 * r;
    if (row >= m) continue;
    for (int s = 0; s < 4; ++s) {
      const int col = n0 + tx + 16 * s;
      if (col < n) c[static_cast<std::size_t>(row) * n + col] = acc[r][s];
    }
  }
}


__device__ __forceinline__ float VisionShuffleDown(float x,int delta) {
#if defined(__HIPCC__)
  return __shfl_down(x,delta,32);
#else
  return __shfl_down_sync(0xffffffffu,x,delta,32);
#endif
}
__device__ __forceinline__ float VisionShuffle(float x) {
#if defined(__HIPCC__)
  return __shfl(x,0,32);
#else
  return __shfl_sync(0xffffffffu,x,0,32);
#endif
}

__device__ __forceinline__ std::uint16_t ToBf16(float x) {
  std::uint32_t u = __float_as_uint(x);
  u += 0x7fffu + ((u >> 16) & 1u);
  return std::uint16_t(u >> 16);
}

// Matrix cores with FP32 accumulation. Pack activations into shared BF16
// tiles rather than allocating another full-image activation buffer.
__global__ void gemm_wmma_kernel(const float* a, const std::uint16_t* w, float* c,
                                 int m, int n, int k) {
  constexpr int T = 64, KB = 64, KS = 72;
  __shared__ alignas(16) std::uint16_t sa[T][KS], sb[T][KS];
  __shared__ alignas(16) float sc[T][T];
  const int tid = threadIdx.x, wave = tid / 32;
  const int mr = (wave / 4) * 16, nc = (wave % 4) * 16;
  const int m0 = blockIdx.y * T, n0 = blockIdx.x * T;
  vwm::fragment<vwm::accumulator,16,16,16,float> acc0, acc1;
  vwm::fill_fragment(acc0, 0.f);
  vwm::fill_fragment(acc1, 0.f);
  for (int k0=0; k0<k; k0+=KB) {
    for (int i=tid;i<T*KB;i+=blockDim.x) {
      const int row=i/KB, col=i%KB;
      sa[row][col] = m0+row<m && k0+col<k ?
          ToBf16(a[std::size_t(m0+row)*k+k0+col]) : 0;
      sb[row][col] = n0+row<n && k0+col<k ?
          w[std::size_t(n0+row)*k+k0+col] : 0;
    }
    __syncthreads();
    #pragma unroll
    for (int kk=0; kk<KB; kk+=16) {
      vwm::fragment<vwm::matrix_a,16,16,16,VBf16,vwm::row_major> fa0,fa1;
      vwm::fragment<vwm::matrix_b,16,16,16,VBf16,vwm::col_major> fb;
      vwm::load_matrix_sync(fa0,reinterpret_cast<VBf16*>(&sa[mr][kk]),KS);
      vwm::load_matrix_sync(fa1,reinterpret_cast<VBf16*>(&sa[mr+32][kk]),KS);
      vwm::load_matrix_sync(fb,reinterpret_cast<VBf16*>(&sb[nc][kk]),KS);
      vwm::mma_sync(acc0,fa0,fb,acc0);
      vwm::mma_sync(acc1,fa1,fb,acc1);
    }
    __syncthreads();
  }
  vwm::store_matrix_sync(&sc[mr][nc],acc0,T,vwm::mem_row_major);
  vwm::store_matrix_sync(&sc[mr+32][nc],acc1,T,vwm::mem_row_major);
  __syncthreads();
  for (int i=tid;i<T*T;i+=blockDim.x) {
    int row=i/T,col=i%T;
    if(m0+row<m && n0+col<n) c[std::size_t(m0+row)*n+n0+col]=sc[row][col];
  }
}

// Flash-style noncausal attention: a 32-query x 64-key tile (ROCm), with
// matrix-core QK and PV, stable FP32 online softmax, and no N^2 allocation.
#if defined(__HIPCC__)
template <bool PackedKv>
__global__ void attention_wmma_kernel(const float* q, const void* k, const void* v,
                                      float* out, int tokens, int heads) {
  constexpr int Q=32, K=64, D=128;
  __shared__ alignas(16) std::uint16_t sq[Q][D], skv[K*D], sp[Q][K];
  // The QK score tile and PV result tile have disjoint lifetimes.
  __shared__ alignas(16) float scratch[Q*D], so[Q][D];
  __shared__ float mx[Q], sum[Q], alpha[Q];
  const int tid=threadIdx.x, wave=tid/32, lane=tid%32;
  const int qb=blockIdx.x*Q, head=blockIdx.y, hidden=heads*D;
  for(int i=tid;i<Q*D;i+=blockDim.x) {
    int row=i/D,col=i%D;
    sq[row][col]=qb+row<tokens ?
        ToBf16(q[std::size_t(qb+row)*hidden+head*D+col]) : 0;
    so[row][col]=0.f;
  }
  if(tid<Q){mx[tid]=-INFINITY;sum[tid]=0.f;}
  __syncthreads();
  for(int kb=0;kb<tokens;kb+=K) {
    if constexpr (!PackedKv) {
      for(int i=tid;i<K*D;i+=blockDim.x) {
        int row=i/D,col=i%D;
        skv[i]=kb+row<tokens ? ToBf16(static_cast<const float*>(k)[std::size_t(kb+row)*hidden+head*D+col]) : 0;
      }
      __syncthreads();
    }
    {
      const int qr=(wave/4)*16, kc=(wave%4)*16;
      vwm::fragment<vwm::accumulator,16,16,16,float> s;
      vwm::fill_fragment(s,0.f);
      #pragma unroll
      for(int d=0;d<D;d+=16) {
        vwm::fragment<vwm::matrix_a,16,16,16,VBf16,vwm::row_major> fq;
        vwm::fragment<vwm::matrix_b,16,16,16,VBf16,vwm::col_major> fk;
        vwm::load_matrix_sync(fq,reinterpret_cast<VBf16*>(&sq[qr][d]),D);
        if constexpr (PackedKv) {
          const auto* pk = static_cast<const VBf16*>(k) +
              std::size_t(kb+kc)*hidden + head*D + d;
          vwm::load_matrix_sync(fk, pk, hidden);
        } else {
          vwm::load_matrix_sync(fk,reinterpret_cast<VBf16*>(&skv[kc*D+d]),D);
        }
        vwm::mma_sync(s,fq,fk,s);
      }
      vwm::store_matrix_sync(&scratch[qr*K+kc],s,K,vwm::mem_row_major);
    }
    __syncthreads();
    // Each wave handles four rows. All lanes participate in reduction.
    #pragma unroll
    for(int t=0;t<4;++t) {
      const int row=wave*4+t;
      const float scale=0.08838834764831845f;
      float s0=kb+lane<tokens ? scratch[row*K+lane]*scale : -INFINITY;
      float s1=kb+lane+32<tokens ? scratch[row*K+lane+32]*scale : -INFINITY;
      float maximum=fmaxf(s0,s1);
      #pragma unroll
      for(int delta=16;delta>0;delta/=2)
        maximum=fmaxf(maximum,VisionShuffleDown(maximum,delta));
      maximum=VisionShuffle(maximum);
      const float next=fmaxf(mx[row],maximum);
      const float rescale=expf(mx[row]-next);
      const float p0=expf(s0-next), p1=expf(s1-next);
      sp[row][lane]=ToBf16(p0);sp[row][lane+32]=ToBf16(p1);
      float total=p0+p1;
      #pragma unroll
      for(int delta=16;delta>0;delta/=2) total+=VisionShuffleDown(total,delta);
      if(lane==0){alpha[row]=rescale;sum[row]=sum[row]*rescale+total;mx[row]=next;}
    }
    // Reuse K's storage as column-major V; QK is finished.
    if constexpr (!PackedKv) {
      for(int i=tid;i<K*D;i+=blockDim.x) {
        int row=i/D,col=i%D;
        skv[col*K+row]=kb+row<tokens ? ToBf16(static_cast<const float*>(v)[std::size_t(kb+row)*hidden+head*D+col]) : 0;
      }
    }
    __syncthreads();
    vwm::fragment<vwm::accumulator,16,16,16,float> pv0,pv1;
    vwm::fill_fragment(pv0,0.f);
    vwm::fill_fragment(pv1,0.f);
    #pragma unroll
    for(int kk=0;kk<K;kk+=16) {
      vwm::fragment<vwm::matrix_a,16,16,16,VBf16,vwm::row_major> fp0,fp1;
      vwm::load_matrix_sync(fp0,reinterpret_cast<VBf16*>(&sp[0][kk]),K);
      vwm::load_matrix_sync(fp1,reinterpret_cast<VBf16*>(&sp[16][kk]),K);
      if constexpr (PackedKv) {
        vwm::fragment<vwm::matrix_b,16,16,16,VBf16,vwm::row_major> fv;
        const auto* pv = static_cast<const VBf16*>(v) +
            std::size_t(kb+kk)*hidden + head*D + wave*16;
        vwm::load_matrix_sync(fv, pv, hidden);
        vwm::mma_sync(pv0,fp0,fv,pv0);
        vwm::mma_sync(pv1,fp1,fv,pv1);
      } else {
        vwm::fragment<vwm::matrix_b,16,16,16,VBf16,vwm::col_major> fv;
        vwm::load_matrix_sync(fv,reinterpret_cast<VBf16*>(&skv[wave*16*K+kk]),K);
        vwm::mma_sync(pv0,fp0,fv,pv0);
        vwm::mma_sync(pv1,fp1,fv,pv1);
      }
    }
    vwm::store_matrix_sync(&scratch[wave*16],pv0,D,vwm::mem_row_major);
    vwm::store_matrix_sync(&scratch[16*D+wave*16],pv1,D,vwm::mem_row_major);
    __syncthreads();
    for(int i=tid;i<Q*D;i+=blockDim.x) {
      int row=i/D,col=i%D;
      so[row][col]=fmaf(alpha[row],so[row][col],scratch[row*D+col]);
    }
    __syncthreads();
  }
  for(int i=tid;i<Q*D;i+=blockDim.x) {
    int row=i/D,col=i%D;
    if(qb+row<tokens) out[std::size_t(qb+row)*hidden+head*D+col]=so[row][col]/sum[row];
  }
}

#else
template <bool PackedKv>
__global__ void attention_wmma_kernel(const float* q, const void* k, const void* v,
                                      float* out, int tokens, int heads) {
  constexpr int Q=16, K=64, D=128;
  __shared__ alignas(16) std::uint16_t sq[Q][D], skv[K*D], sp[Q][K];
  __shared__ alignas(16) float scores[Q][K], partial[Q][D], so[Q][D];
  __shared__ float mx[Q], sum[Q], alpha[Q];
  const int tid=threadIdx.x, wave=tid/32, lane=tid%32;
  const int qb=blockIdx.x*Q, head=blockIdx.y, hidden=heads*D;
  for(int i=tid;i<Q*D;i+=blockDim.x) {
    int row=i/D,col=i%D;
    sq[row][col]=qb+row<tokens ?
        ToBf16(q[std::size_t(qb+row)*hidden+head*D+col]) : 0;
    so[row][col]=0.f;
  }
  if(tid<Q){mx[tid]=-INFINITY;sum[tid]=0.f;}
  __syncthreads();
  for(int kb=0;kb<tokens;kb+=K) {
    if constexpr (!PackedKv) {
      for(int i=tid;i<K*D;i+=blockDim.x) {
        int row=i/D,col=i%D;
        skv[i]=kb+row<tokens ? ToBf16(static_cast<const float*>(k)[std::size_t(kb+row)*hidden+head*D+col]) : 0;
      }
      __syncthreads();
    }
    if(wave<4) {
      vwm::fragment<vwm::accumulator,16,16,16,float> s;
      vwm::fill_fragment(s,0.f);
      #pragma unroll
      for(int d=0;d<D;d+=16) {
        vwm::fragment<vwm::matrix_a,16,16,16,VBf16,vwm::row_major> fq;
        vwm::fragment<vwm::matrix_b,16,16,16,VBf16,vwm::col_major> fk;
        vwm::load_matrix_sync(fq,reinterpret_cast<VBf16*>(&sq[0][d]),D);
        if constexpr (PackedKv) {
          const auto* pk = static_cast<const VBf16*>(k) +
              std::size_t(kb+wave*16)*hidden + head*D + d;
          vwm::load_matrix_sync(fk, pk, hidden);
        } else {
          vwm::load_matrix_sync(fk,reinterpret_cast<VBf16*>(&skv[wave*16*D+d]),D);
        }
        vwm::mma_sync(s,fq,fk,s);
      }
      vwm::store_matrix_sync(&scores[0][wave*16],s,K,vwm::mem_row_major);
    }
    __syncthreads();
    // Each wave handles two rows. All lanes participate in reduction.
    #pragma unroll
    for(int t=0;t<2;++t) {
      const int row=wave*2+t;
      const float scale=0.08838834764831845f;
      float s0=kb+lane<tokens ? scores[row][lane]*scale : -INFINITY;
      float s1=kb+lane+32<tokens ? scores[row][lane+32]*scale : -INFINITY;
      float maximum=fmaxf(s0,s1);
      #pragma unroll
      for(int delta=16;delta>0;delta/=2)
        maximum=fmaxf(maximum,VisionShuffleDown(maximum,delta));
      maximum=VisionShuffle(maximum);
      const float next=fmaxf(mx[row],maximum);
      const float rescale=expf(mx[row]-next);
      const float p0=expf(s0-next), p1=expf(s1-next);
      sp[row][lane]=ToBf16(p0);sp[row][lane+32]=ToBf16(p1);
      float total=p0+p1;
      #pragma unroll
      for(int delta=16;delta>0;delta/=2) total+=VisionShuffleDown(total,delta);
      if(lane==0){alpha[row]=rescale;sum[row]=sum[row]*rescale+total;mx[row]=next;}
    }
    // Reuse K's storage as column-major V; QK is finished.
    if constexpr (!PackedKv) {
      for(int i=tid;i<K*D;i+=blockDim.x) {
        int row=i/D,col=i%D;
        skv[col*K+row]=kb+row<tokens ? ToBf16(static_cast<const float*>(v)[std::size_t(kb+row)*hidden+head*D+col]) : 0;
      }
    }
    __syncthreads();
    vwm::fragment<vwm::accumulator,16,16,16,float> pv;
    vwm::fill_fragment(pv,0.f);
    #pragma unroll
    for(int kk=0;kk<K;kk+=16) {
      vwm::fragment<vwm::matrix_a,16,16,16,VBf16,vwm::row_major> fp;
      vwm::load_matrix_sync(fp,reinterpret_cast<VBf16*>(&sp[0][kk]),K);
      if constexpr (PackedKv) {
        vwm::fragment<vwm::matrix_b,16,16,16,VBf16,vwm::row_major> fv;
        const auto* vp = static_cast<const VBf16*>(v) +
            std::size_t(kb+kk)*hidden + head*D + wave*16;
        vwm::load_matrix_sync(fv, vp, hidden);
        vwm::mma_sync(pv,fp,fv,pv);
      } else {
        vwm::fragment<vwm::matrix_b,16,16,16,VBf16,vwm::col_major> fv;
        vwm::load_matrix_sync(fv,reinterpret_cast<VBf16*>(&skv[wave*16*K+kk]),K);
        vwm::mma_sync(pv,fp,fv,pv);
      }
    }
    vwm::store_matrix_sync(&partial[0][wave*16],pv,D,vwm::mem_row_major);
    __syncthreads();
    for(int i=tid;i<Q*D;i+=blockDim.x) {
      int row=i/D,col=i%D;
      so[row][col]=fmaf(alpha[row],so[row][col],partial[row][col]);
    }
    __syncthreads();
  }
  for(int i=tid;i<Q*D;i+=blockDim.x) {
    int row=i/D,col=i%D;
    if(qb+row<tokens) out[std::size_t(qb+row)*hidden+head*D+col]=so[row][col]/sum[row];
  }
}

#endif

__global__ void convert_kv_bf16_kernel(const float* k, const float* v, std::uint16_t* k_out,
                                       std::uint16_t* v_out, int count, int padded_count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < padded_count) {
    k_out[i] = i < count ? ToBf16(k[i]) : 0;
    v_out[i] = i < count ? ToBf16(v[i]) : 0;
  }
}

bool ReferenceVision() {
  static const bool enabled = [] { const char* v=std::getenv("NEMOCHONK_VISION_REFERENCE"); return v && *v=='1'; }();
  return enabled;
}

__global__ void rmsnorm_kernel(const float* x, float* y, const std::uint16_t* weight,
                               int rows, int cols, float eps) {
  __shared__ float red[256];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const float* src = x + static_cast<std::size_t>(row) * cols;
  float* dst = y + static_cast<std::size_t>(row) * cols;
  float sum = 0.f;
  for (int i = tid; i < cols; i += 256) sum = fmaf(src[i], src[i], sum);
  red[tid] = sum;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) red[tid] += red[tid + s];
    __syncthreads();
  }
  const float inv = rsqrtf(red[0] / static_cast<float>(cols) + eps);
  for (int i = tid; i < cols; i += 256) {
    dst[i] = src[i] * inv * Bf16ToFloat(weight[i]);
  }
}

__global__ void add_kernel(float* x, const float* y, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) x[i] += y[i];
}

__global__ void rope_kernel(float* q, float* k, int tokens, int heads, int head_dim,
                            int grid_w, float theta) {
  const std::int64_t total = static_cast<std::int64_t>(tokens) * heads * (head_dim / 2);
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int pair = static_cast<int>(idx % (head_dim / 2));
  const int head = static_cast<int>((idx / (head_dim / 2)) % heads);
  const int token = static_cast<int>(idx / (static_cast<std::int64_t>(head_dim / 2) * heads));
  const int row = token / grid_w;
  const int col = token % grid_w;
  const int half = head_dim / 4;
  const float log_theta = logf(theta);
  float angle;
  if (pair < half) {
    const float exponent = -static_cast<float>(4 * pair) / static_cast<float>(head_dim);
    angle = static_cast<float>(row) * expf(exponent * log_theta);
  } else {
    const float exponent = -static_cast<float>(4 * (pair - half) + 2) / static_cast<float>(head_dim);
    angle = static_cast<float>(col) * expf(exponent * log_theta);
  }
  const float cs = cosf(angle);
  const float sn = sinf(angle);
  const std::size_t base = static_cast<std::size_t>(token) * heads * head_dim + head * head_dim;
  const std::size_t p = base + 2 * pair;
  {
    const float x0 = q[p];
    const float x1 = q[p + 1];
    q[p] = x0 * cs - x1 * sn;
    q[p + 1] = x0 * sn + x1 * cs;
  }
  {
    const float x0 = k[p];
    const float x1 = k[p + 1];
    k[p] = x0 * cs - x1 * sn;
    k[p + 1] = x0 * sn + x1 * cs;
  }
}

__global__ void attention_kernel(const float* q, const float* k, const float* v, float* out,
                                 int tokens, int heads, int head_dim) {
  __shared__ float qs[16][128];
  __shared__ float ks[16][128];
  __shared__ float vs[16][128];
  __shared__ float scores[16][16];
  __shared__ float os[16][128];
  __shared__ float mx[16];
  __shared__ float sum[16];
  const int tid = threadIdx.x;
  const int qbase = blockIdx.x * 16;
  const int head = blockIdx.y;
  const int hidden = heads * head_dim;
  for (int idx = tid; idx < 16 * 128; idx += 256) {
    const int i = idx / 128;
    const int d = idx % 128;
    const int row = qbase + i;
    qs[i][d] = (row < tokens) ? q[static_cast<std::size_t>(row) * hidden + head * head_dim + d] : 0.f;
    os[i][d] = 0.f;
  }
  if (tid < 16) {
    mx[tid] = -1e30f;
    sum[tid] = 0.f;
  }
  __syncthreads();
  const float scale = rsqrtf(static_cast<float>(head_dim));
  for (int kbase = 0; kbase < tokens; kbase += 16) {
    for (int idx = tid; idx < 16 * 128; idx += 256) {
      const int i = idx / 128;
      const int d = idx % 128;
      const int row = kbase + i;
      const bool ok = row < tokens;
      ks[i][d] = ok ? k[static_cast<std::size_t>(row) * hidden + head * head_dim + d] : 0.f;
      vs[i][d] = ok ? v[static_cast<std::size_t>(row) * hidden + head * head_dim + d] : 0.f;
    }
    __syncthreads();
    const int si = tid / 16;
    const int sj = tid % 16;
    const int qrow = qbase + si;
    const int krow = kbase + sj;
    float dot = 0.f;
    if (qrow < tokens && krow < tokens) {
      for (int d = 0; d < head_dim; ++d) dot = fmaf(qs[si][d], ks[sj][d], dot);
      dot *= scale;
    } else {
      dot = -1e30f;
    }
    scores[si][sj] = dot;
    __syncthreads();
    if (tid < 16) {
      const int i = tid;
      float new_max = mx[i];
      for (int j = 0; j < 16; ++j) {
        if (kbase + j < tokens && scores[i][j] > new_max) new_max = scores[i][j];
      }
      const float alpha = expf(mx[i] - new_max);
      sum[i] *= alpha;
      for (int d = 0; d < head_dim; ++d) os[i][d] *= alpha;
      for (int j = 0; j < 16; ++j) {
        float p = 0.f;
        if (kbase + j < tokens) {
          p = expf(scores[i][j] - new_max);
          sum[i] += p;
        }
        scores[i][j] = p;
      }
      mx[i] = new_max;
    }
    __syncthreads();
    for (int idx = tid; idx < 16 * 128; idx += 256) {
      const int i = idx / 128;
      const int d = idx % 128;
      float acc = 0.f;
      for (int j = 0; j < 16; ++j) acc = fmaf(scores[i][j], vs[j][d], acc);
      os[i][d] += acc;
    }
    __syncthreads();
  }
  for (int idx = tid; idx < 16 * 128; idx += 256) {
    const int i = idx / 128;
    const int d = idx % 128;
    const int row = qbase + i;
    if (row < tokens) {
      out[static_cast<std::size_t>(row) * hidden + head * head_dim + d] = os[i][d] / sum[i];
    }
  }
}

__global__ void silu_mul_kernel(const float* gate, const float* up, float* out, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) out[i] = (gate[i] / (1.f + expf(-gate[i]))) * up[i];
}

__global__ void gelu_tanh_kernel(float* x, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float v = x[i];
  const float c = 0.7978845608028654f * (v + 0.044715f * v * v * v);
  x[i] = 0.5f * v * (1.f + tanhf(c));
}

__global__ void patchify_kernel(const float* chw, float* patches, int channels, int height,
                                int width, int ph, int pw) {
  const int cols = width / pw;
  const int pel = channels * ph * pw;
  const int total = (height / ph) * cols * pel;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int p = idx / pel;
  const int e = idx % pel;
  const int ch = e / (ph * pw);
  const int rem = e % (ph * pw);
  const int y = rem / pw;
  const int x = rem % pw;
  const int pr = p / cols;
  const int pc = p % cols;
  patches[idx] = chw[(static_cast<std::size_t>(ch) * height + pr * ph + y) * width + pc * pw + x];
}

__global__ void merge_pack_kernel(const float* feat, float* packed, int grid_h, int grid_w,
                                  int dim) {
  const int merge_cols = grid_w / 2;
  const int blocks = (grid_h / 2) * merge_cols;
  const int total = blocks * dim * 4;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int b = idx / (dim * 4);
  const int rem = idx % (dim * 4);
  const int d = rem / 4;
  const int k = rem % 4;
  const int br = b / merge_cols;
  const int bc = b % merge_cols;
  const int r = br * 2 + k / 2;
  const int c = bc * 2 + k % 2;
  packed[idx] = feat[(static_cast<std::size_t>(r) * grid_w + c) * dim + d];
}

int Blocks(int n) { return (n + 255) / 256; }
}  // namespace

extern "C" int nv_gemm(int ordinal, const void* a, const void* w, void* c,
                       int m, int n, int k) {
  auto rc = RT(SetDevice)(ordinal);
  if (rc != RT(Success)) return static_cast<int>(rc);
  if (!ReferenceVision()) {
    dim3 grid((n+63)/64,(m+63)/64);
    gemm_wmma_kernel<<<grid,256>>>(static_cast<const float*>(a),static_cast<const std::uint16_t*>(w),static_cast<float*>(c),m,n,k);
    return static_cast<int>(RT(GetLastError)());
  }
  dim3 grid((n + kBn - 1) / kBn, (m + kBm - 1) / kBm);
  gemm_bf16_kernel<<<grid, 256>>>(static_cast<const float*>(a),
                                  static_cast<const std::uint16_t*>(w),
                                  static_cast<float*>(c), m, n, k);
  return static_cast<int>(RT(GetLastError)());
}

extern "C" int nv_rmsnorm(int ordinal, const void* x, void* y, const void* weight,
                          int rows, int cols, float eps) {
  auto rc = RT(SetDevice)(ordinal);
  if (rc != RT(Success)) return static_cast<int>(rc);
  rmsnorm_kernel<<<rows, 256>>>(static_cast<const float*>(x), static_cast<float*>(y),
                                static_cast<const std::uint16_t*>(weight), rows, cols, eps);
  return static_cast<int>(RT(GetLastError)());
}

extern "C" int nv_add(int ordinal, void* x, const void* y, int count) {
  auto rc = RT(SetDevice)(ordinal);
  if (rc != RT(Success)) return static_cast<int>(rc);
  add_kernel<<<Blocks(count), 256>>>(static_cast<float*>(x), static_cast<const float*>(y), count);
  return static_cast<int>(RT(GetLastError)());
}

extern "C" int nv_rope(int ordinal, void* q, void* k, int tokens, int heads, int head_dim,
                       int grid_w, float theta) {
  auto rc = RT(SetDevice)(ordinal);
  if (rc != RT(Success)) return static_cast<int>(rc);
  const std::int64_t total = static_cast<std::int64_t>(tokens) * heads * (head_dim / 2);
  const int blocks = static_cast<int>((total + 127) / 128);
  rope_kernel<<<blocks, 128>>>(static_cast<float*>(q), static_cast<float*>(k), tokens,
                               heads, head_dim, grid_w, theta);
  return static_cast<int>(RT(GetLastError)());
}

extern "C" int nv_convert_kv_bf16(int ordinal, const void* k, const void* v, void* k_out,
                                  void* v_out, int count, int padded_count) {
  auto rc = RT(SetDevice)(ordinal);
  if (rc != RT(Success)) return static_cast<int>(rc);
  convert_kv_bf16_kernel<<<Blocks(padded_count), 256>>>(static_cast<const float*>(k),
                                                         static_cast<const float*>(v),
                                                         static_cast<std::uint16_t*>(k_out),
                                                         static_cast<std::uint16_t*>(v_out),
                                                         count, padded_count);
  return static_cast<int>(RT(GetLastError)());
}

extern "C" int nv_attention_bf16_kv(int ordinal, const void* q, const void* k, const void* v,
                                    const void* k_bf16, const void* v_bf16, void* out,
                                    int tokens, int heads, int head_dim) {
  auto rc = RT(SetDevice)(ordinal);
  if (rc != RT(Success)) return static_cast<int>(rc);
  dim3 grid((tokens + 15) / 16, heads);
  if (!ReferenceVision() && head_dim == 128) {
#if defined(__HIPCC__)
    grid.x = (tokens + 31) / 32;
#endif
    attention_wmma_kernel<true><<<grid, 256>>>(static_cast<const float*>(q), k_bf16, v_bf16,
                                               static_cast<float*>(out), tokens, heads);
    return static_cast<int>(RT(GetLastError)());
  }
  attention_kernel<<<grid, 256>>>(static_cast<const float*>(q), static_cast<const float*>(k),
                                  static_cast<const float*>(v), static_cast<float*>(out),
                                  tokens, heads, head_dim);
  return static_cast<int>(RT(GetLastError)());
}

extern "C" int nv_attention(int ordinal, const void* q, const void* k, const void* v, void* out,
                            int tokens, int heads, int head_dim) {
  auto rc = RT(SetDevice)(ordinal);
  if (rc != RT(Success)) return static_cast<int>(rc);
  dim3 grid((tokens + 15) / 16, heads);
  if (!ReferenceVision() && head_dim == 128) {
#if defined(__HIPCC__)
    grid.x = (tokens + 31) / 32;
#endif
    attention_wmma_kernel<false><<<grid, 256>>>(static_cast<const float*>(q), k, v,
                                                static_cast<float*>(out), tokens, heads);
    return static_cast<int>(RT(GetLastError)());
  }
  attention_kernel<<<grid, 256>>>(static_cast<const float*>(q), static_cast<const float*>(k),
                                  static_cast<const float*>(v), static_cast<float*>(out),
                                  tokens, heads, head_dim);
  return static_cast<int>(RT(GetLastError)());
}

extern "C" int nv_silu_mul(int ordinal, const void* gate, const void* up, void* out, int count) {
  auto rc = RT(SetDevice)(ordinal);
  if (rc != RT(Success)) return static_cast<int>(rc);
  silu_mul_kernel<<<Blocks(count), 256>>>(static_cast<const float*>(gate),
                                          static_cast<const float*>(up),
                                          static_cast<float*>(out), count);
  return static_cast<int>(RT(GetLastError)());
}

extern "C" int nv_gelu_tanh(int ordinal, void* x, int count) {
  auto rc = RT(SetDevice)(ordinal);
  if (rc != RT(Success)) return static_cast<int>(rc);
  gelu_tanh_kernel<<<Blocks(count), 256>>>(static_cast<float*>(x), count);
  return static_cast<int>(RT(GetLastError)());
}

extern "C" int nv_patchify(int ordinal, const void* chw, void* patches, int channels,
                           int height, int width, int ph, int pw) {
  auto rc = RT(SetDevice)(ordinal);
  if (rc != RT(Success)) return static_cast<int>(rc);
  const int total = (height / ph) * (width / pw) * channels * ph * pw;
  patchify_kernel<<<Blocks(total), 256>>>(static_cast<const float*>(chw),
                                          static_cast<float*>(patches),
                                          channels, height, width, ph, pw);
  return static_cast<int>(RT(GetLastError)());
}

extern "C" int nv_merge_pack(int ordinal, const void* feat, void* packed, int grid_h,
                             int grid_w, int dim) {
  auto rc = RT(SetDevice)(ordinal);
  if (rc != RT(Success)) return static_cast<int>(rc);
  const int total = (grid_h / 2) * (grid_w / 2) * dim * 4;
  merge_pack_kernel<<<Blocks(total), 256>>>(static_cast<const float*>(feat),
                                            static_cast<float*>(packed), grid_h, grid_w, dim);
  return static_cast<int>(RT(GetLastError)());
}

extern "C" int nv_sync(int ordinal) {
  auto r = RT(SetDevice)(ordinal);
  return static_cast<int>(r == RT(Success) ? RT(DeviceSynchronize)() : r);
}

extern "C" int nv_download(int ordinal, void* dst, const void* src, std::size_t bytes) {
  auto r = RT(SetDevice)(ordinal);
  return static_cast<int>(r == RT(Success) ? RT(Memcpy)(dst, src, bytes, RT(MemcpyDeviceToHost)) : r);
}

extern "C" const char* nv_error(int status) {
  return status < 0 ? "invalid operation"
                    : RT(GetErrorString)(static_cast<RT(Error_t)>(status));
}
