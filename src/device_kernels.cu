// The same kernels are compiled with hipcc and nvcc. Baseline decode, no
// architecture-specific WMMA assumptions. All tensors in p[] are device pointers.
#include "device_kernels.hpp"

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hipcub/hipcub.hpp>
#include <rocblas/rocblas.h>
namespace radix = hipcub;
#define RT(x) hip##x
#define RT_FUNC_ATTR hipFuncSetAttribute
#define RT_FUNC_MAX_DYN hipFuncAttributeMaxDynamicSharedMemorySize
#define DENSE_BACKEND_NAME "rocm:rocblas:bf16"
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cub/cub.cuh>
#include <cublas_v2.h>
namespace radix = cub;
#define RT(x) cuda##x
#define RT_FUNC_ATTR cudaFuncSetAttribute
#define RT_FUNC_MAX_DYN cudaFuncAttributeMaxDynamicSharedMemorySize
#define DENSE_BACKEND_NAME "cuda:cublas:bf16"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <array>
#include <cstdio>
#include <mutex>
#include <vector>
using nemochonk::gpu::Call;
using nemochonk::gpu::ExpertPtrs;
using nemochonk::gpu::Op;
namespace {
constexpr int T = 128;
template<class V> __device__ V* P(const Call& a, int i) {
  return static_cast<V*>(a.p[i]);
}
__device__ float bf16(const uint16_t x) { return __uint_as_float(uint32_t(x) << 16); }
__device__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ float silu(float x) { return x * sigmoid(x); }
__device__ float relu2(float x, float clamp) {
  const auto v = fmaxf(0.f, clamp * tanhf(x / clamp));
  return v * v;
}
__device__ uint16_t bf16_bits(float x) {
  uint32_t u = __float_as_uint(x);
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return uint16_t(u >> 16);
}
__device__ __forceinline__ float e4m3(uint8_t x) {
  const std::uint32_t u = x;
  const std::uint32_t sign = (u & 128u) << 24;
  const std::uint32_t mag = u & 127u;
  const float normal = __uint_as_float(sign | ((mag + 960u) << 20));
  const float sub = __uint_as_float(sign | __float_as_uint(float(mag) * 0.001953125f));
  const float finite = mag < 8u ? sub : normal;
  return mag == 127u ? __uint_as_float(sign | 0x7fc00000u) : finite;
}
__device__ __forceinline__ float2 e4m3x2(uint16_t x) {
#if defined(__HIPCC__)
  return make_float2(e4m3(uint8_t(x)), e4m3(uint8_t(x >> 8)));
#else
  const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(x, __NV_E4M3);
  const __half2 hh = *reinterpret_cast<const __half2*>(&h);
  return __half22float2(hh);
#endif
}
__device__ uint8_t pack_e4m3(float v) {
  const unsigned sign = signbit(v) ? 128 : 0;
  float x = fabsf(v);
  if (isnan(x)) return uint8_t(sign | 127);
  if (x >= 448.f) return uint8_t(sign | 126);
  if (x < 0.015625f) return uint8_t(sign | int(rintf(ldexpf(x, 9))));
  int e;
  frexpf(x, &e);
  --e;
  int s = int(rintf(ldexpf(x, 3-e)));
  if (s == 16) { ++e; s = 8; }
  return uint8_t(sign | ((e+7)*8+s-8));
}
__device__ float block_scale(float amax) {
  const float x = amax / 448.f;
  if (x == 0.f) return 0.f;
  return __uint_as_float((__float_as_uint(x) + 0x7fffffu) & 0x7f800000u);
}
__device__ float e2m1(int n) {
  const int m = n & 7;
  float x = m < 4 ? .5f * m : (m == 7 ? 6.f : float(m - 2));
  return n & 8 ? -x : x;
}
__device__ float sum(float x, float* tmp) {
  const int t = threadIdx.x;
  tmp[t] = x;
  __syncthreads();
  for (int stride = blockDim.x/2; stride > 0; stride /= 2) {
    if (t < stride) tmp[t] += tmp[t+stride];
    __syncthreads();
  }
  const float r = tmp[0];
  __syncthreads();
  return r;
}
__device__ float maximum(float x, float* tmp) {
  const int t = threadIdx.x;
  tmp[t] = x;
  __syncthreads();
  for (int stride = blockDim.x/2; stride > 0; stride /= 2) {
    if (t < stride) tmp[t] = fmaxf(tmp[t], tmp[t+stride]);
    __syncthreads();
  }
  const float r = tmp[0];
  __syncthreads();
  return r;
}
__global__ void embed(Call a) {
  const int i = blockIdx.x*blockDim.x+threadIdx.x;
  const int width=a.n[0], streams=a.n[1], token=a.n[2];
  if (i<width*streams) P<float>(a,1)[i] = bf16(P<uint16_t>(a,0)[size_t(token)*width+i%width]);
}
__global__ void wide_read(Call a) {
  const int width=a.n[0], streams=a.n[1], batch=a.n[2]>0?a.n[2]:1;
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=width*batch)return;
  const int b=i/width, col=i-b*width;
  float x=0;
  for(int s=0;s<streams;++s)
    x+=P<float>(a,0)[(size_t(b)*streams+s)*width+col]*sigmoid(bf16(P<uint16_t>(a,1)[s]));
  P<float>(a,2)[i]=x;
}
__global__ void wide_write(Call a) {
  const int width=a.n[0], streams=a.n[1], batch=a.n[2]>0?a.n[2]:1;
  if((width&3)==0) {
    __shared__ float coeff[2];
    const int b=blockIdx.z,s=blockIdx.y;
    if(b>=batch||s>=streams)return;
    if(threadIdx.x==0) {
      coeff[0]=2.f*sigmoid(bf16(P<uint16_t>(a,2)[s]));
      coeff[1]=1.f-a.f[0]*sigmoid(-bf16(P<uint16_t>(a,3)[s]));
    }
    __syncthreads();
    const float w=coeff[0],r=coeff[1];
    const int vectors=width/4;
    const int stride=gridDim.x*blockDim.x;
    for(int v=blockIdx.x*blockDim.x+threadIdx.x;v<vectors;v+=stride) {
      auto* out=reinterpret_cast<float4*>(P<float>(a,0)+((size_t(b)*streams+s)*width+v*4));
      const auto* upd=reinterpret_cast<const float4*>(P<float>(a,1)+size_t(b)*width+v*4);
      const float4 o=*out,u=*upd;
      *out=float4{r*o.x+w*u.x,r*o.y+w*u.y,r*o.z+w*u.z,r*o.w+w*u.w};
    }
    return;
  }
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=width*streams*batch)return;
  const int b=i/(width*streams), rem=i-b*width*streams;
  const int s=rem/width, col=rem-s*width;
  const float w=2.f*sigmoid(bf16(P<uint16_t>(a,2)[s]));
  const float r=1.f-a.f[0]*sigmoid(-bf16(P<uint16_t>(a,3)[s]));
  P<float>(a,0)[i]=r*P<float>(a,0)[i]+w*P<float>(a,1)[b*width+col];
}
__device__ float warp_sum_all(float v) {
#if defined(__HIPCC__)
  constexpr unsigned long long shfl_mask=~0ull;
#else
  constexpr unsigned shfl_mask=0xffffffffu;
#endif
  #pragma unroll
  for(int off=16;off>0;off>>=1)v+=__shfl_down_sync(shfl_mask,v,off,32);
  return __shfl_sync(shfl_mask,v,0,32);
}
__device__ float warp_sum_fast(float v) {
#if defined(__HIPCC__)
  constexpr unsigned long long shfl_mask=~0ull;
#else
  constexpr unsigned shfl_mask=0xffffffffu;
#endif
  #pragma unroll
  for(int off=16;off>0;off>>=1)v+=__shfl_down_sync(shfl_mask,v,off,32);
  return v;
}
__device__ float block_sum_fast(float v,float* shared) {
  const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
  v=warp_sum_fast(v);
  if(lane==0)shared[warp]=v;
  __syncthreads();
  float total=0.f;
  const int warps=blockDim.x>>5;
  for(int w=0;w<warps;++w)total+=shared[w];
  return total;
}
__device__ void block_sum2_fast(float& x,float& y,float* sx,float* sy) {
  const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
  x=warp_sum_fast(x);
  y=warp_sum_fast(y);
  if(lane==0) {sx[warp]=x;sy[warp]=y;}
  __syncthreads();
  float tx=0.f,ty=0.f;
  const int warps=blockDim.x>>5;
  for(int w=0;w<warps;++w) {tx+=sx[w];ty+=sy[w];}
  x=tx;y=ty;
}
__global__ void read_norm(Call a) {
  const int width=a.n[0],streams=a.n[1],batch=a.n[2]>0?a.n[2]:1;
  const int b=blockIdx.x;
  if(b>=batch)return;
  extern __shared__ float sx[];
  const auto* res=P<float>(a,0);
  const auto* reader=P<uint16_t>(a,1);
  const auto* weight=P<uint16_t>(a,2);
  auto* out=P<float>(a,3);
  __shared__ float s_rw[8];
  __shared__ float s_red[8];
  const bool fast=streams<=8;
  if(fast&&threadIdx.x<streams)s_rw[threadIdx.x]=sigmoid(bf16(reader[threadIdx.x]));
  __syncthreads();
  const bool vec=fast&&(width&3)==0&&
      ((reinterpret_cast<std::uintptr_t>(res)|reinterpret_cast<std::uintptr_t>(out))&15u)==0;
  const int bd=blockDim.x;
  float ss=0.f;
  if(vec) {
    const int vectors=width/4;
    auto* sxv=reinterpret_cast<float4*>(sx);
    for(int v=threadIdx.x;v<vectors;v+=bd) {
      float4 acc={0.f,0.f,0.f,0.f};
      for(int s=0;s<streams;++s) {
        const float rw=s_rw[s];
        const auto* src=reinterpret_cast<const float4*>(res+(size_t(b)*streams+s)*width+v*4);
        const float4 x=*src;
        acc.x=fmaf(x.x,rw,acc.x);acc.y=fmaf(x.y,rw,acc.y);
        acc.z=fmaf(x.z,rw,acc.z);acc.w=fmaf(x.w,rw,acc.w);
      }
      sxv[v]=acc;
      ss=fmaf(acc.x,acc.x,ss);ss=fmaf(acc.y,acc.y,ss);
      ss=fmaf(acc.z,acc.z,ss);ss=fmaf(acc.w,acc.w,ss);
    }
    const float inv=rsqrtf(block_sum_fast(ss,s_red)/width+a.f[0]);
    for(int v=threadIdx.x;v<vectors;v+=bd) {
      const float4 x=sxv[v];
      const int col=v*4;
      auto* dst=reinterpret_cast<float4*>(out+size_t(b)*width+col);
      *dst=float4{x.x*inv*bf16(weight[col]),x.y*inv*bf16(weight[col+1]),
                  x.z*inv*bf16(weight[col+2]),x.w*inv*bf16(weight[col+3])};
    }
    return;
  }
  for(int i=threadIdx.x;i<width;i+=bd) {
    float x=0.f;
    if(fast) {
      for(int s=0;s<streams;++s)
        x=fmaf(res[(size_t(b)*streams+s)*width+i],s_rw[s],x);
    } else {
      for(int s=0;s<streams;++s)
        x+=res[(size_t(b)*streams+s)*width+i]*sigmoid(bf16(reader[s]));
    }
    sx[i]=x;
    ss=fmaf(x,x,ss);
  }
  const float inv=rsqrtf(block_sum_fast(ss,s_red)/width+a.f[0]);
  for(int i=threadIdx.x;i<width;i+=bd)
    out[size_t(b)*width+i]=sx[i]*inv*bf16(weight[i]);
}
__global__ void norm_warp(Call a) {
  const int size=a.n[0], kind=a.n[2], groups=a.n[1];
  const int warp=(threadIdx.x>>5)+(blockIdx.x*(blockDim.x>>5));
  if(warp>=groups)return;
  const int lane=threadIdx.x&31;
  const bool shared=a.n[3]!=0;
  const auto* in=P<float>(a,0)+size_t(warp)*size;
  auto* out=P<float>(a,1)+size_t(warp)*size;
  const int vectors=size/4;
  const auto* inv4=reinterpret_cast<const float4*>(in);
  auto* out4=reinterpret_cast<float4*>(out);
  float4 vals[8];
  const int iters=(vectors+31)>>5;
  const bool cached=iters<=8;
  float m=0.f,ss=0.f;
  if(cached) {
    #pragma unroll
    for(int k=0;k<8;++k) {
      if(k<iters) {
        const int v=lane+k*32;
        if(v<vectors) {
          const float4 x=inv4[v];
          vals[k]=x;
          m+=x.x+x.y+x.z+x.w;
          ss=fmaf(x.x,x.x,ss);ss=fmaf(x.y,x.y,ss);
          ss=fmaf(x.z,x.z,ss);ss=fmaf(x.w,x.w,ss);
        }
      }
    }
  } else {
    for(int v=lane;v<vectors;v+=32) {
      const float4 x=inv4[v];
      m+=x.x+x.y+x.z+x.w;
      ss=fmaf(x.x,x.x,ss);ss=fmaf(x.y,x.y,ss);
      ss=fmaf(x.z,x.z,ss);ss=fmaf(x.w,x.w,ss);
    }
  }
  m=warp_sum_all(m);
  ss=warp_sum_all(ss);
  const float mean=kind==1?m/size:0.f;
  const float inv=kind==2 ? rsqrtf(ss+a.f[0]) :
      rsqrtf(fmaxf(0.f,ss/size-(kind==1?mean*mean:0.f))+a.f[0]);
  const auto* wp=P<uint16_t>(a,2);
  const auto* bp=P<uint16_t>(a,3);
  const size_t aw=shared?0u:size_t(warp)*size;
  if(cached) {
    #pragma unroll
    for(int k=0;k<8;++k) {
      if(k<iters) {
        const int v=lane+k*32;
        if(v<vectors) {
          const float4 s0=vals[k];
          const int col=v*4;
          float4 r;
          r.x=(s0.x-(kind==1?mean:0.f))*inv;
          r.y=(s0.y-(kind==1?mean:0.f))*inv;
          r.z=(s0.z-(kind==1?mean:0.f))*inv;
          r.w=(s0.w-(kind==1?mean:0.f))*inv;
          if(wp) {
            const uint16_t* wq=wp+aw+col;
            r.x*=bf16(wq[0]);r.y*=bf16(wq[1]);r.z*=bf16(wq[2]);r.w*=bf16(wq[3]);
          }
          if(bp) {
            const uint16_t* bq=bp+aw+col;
            r.x+=bf16(bq[0]);r.y+=bf16(bq[1]);r.z+=bf16(bq[2]);r.w+=bf16(bq[3]);
          }
          out4[v]=r;
        }
      }
    }
  } else {
    for(int v=lane;v<vectors;v+=32) {
      const float4 s0=inv4[v];
      const int col=v*4;
      float4 r;
      r.x=(s0.x-(kind==1?mean:0.f))*inv;
      r.y=(s0.y-(kind==1?mean:0.f))*inv;
      r.z=(s0.z-(kind==1?mean:0.f))*inv;
      r.w=(s0.w-(kind==1?mean:0.f))*inv;
      if(wp) {
        const uint16_t* wq=wp+aw+col;
        r.x*=bf16(wq[0]);r.y*=bf16(wq[1]);r.z*=bf16(wq[2]);r.w*=bf16(wq[3]);
      }
      if(bp) {
        const uint16_t* bq=bp+aw+col;
        r.x+=bf16(bq[0]);r.y+=bf16(bq[1]);r.z+=bf16(bq[2]);r.w+=bf16(bq[3]);
      }
      out4[v]=r;
    }
  }
}
__global__ void norm(Call a) {
  const int size=a.n[0], kind=a.n[2], g=blockIdx.x;
  const bool shared=a.n[3]!=0;
  const auto* in=P<float>(a,0)+size_t(g)*size;
  auto* out=P<float>(a,1)+size_t(g)*size;
  __shared__ float s_x[8],s_y[8];
  const int tid=threadIdx.x, bd=blockDim.x;
  const int iters=(size+bd-1)/bd;
  const bool cached=iters<=16;
  float vals[16];
  float m=0.f,ss=0.f;
  if(cached) {
    #pragma unroll
    for(int k=0;k<16;++k) {
      if(k<iters) {
        const int i=tid+k*bd;
        if(i<size) {const float v=in[i];vals[k]=v;m+=v;ss=fmaf(v,v,ss);}
      }
    }
  } else {
    for(int i=tid;i<size;i+=bd) {const float v=in[i];m+=v;ss=fmaf(v,v,ss);}
  }
  if(kind==1) block_sum2_fast(m,ss,s_x,s_y);
  else ss=block_sum_fast(ss,s_y);
  const float mean=kind==1?m/size:0.f;
  const float inv=kind==2 ? rsqrtf(ss+a.f[0]) :
      rsqrtf(fmaxf(0.f,ss/size-(kind==1?mean*mean:0.f))+a.f[0]);
  const auto* wp=P<uint16_t>(a,2);
  const auto* bp=P<uint16_t>(a,3);
  const size_t aw=shared?0u:size_t(g)*size;
  if(cached) {
    #pragma unroll
    for(int k=0;k<16;++k) {
      if(k<iters) {
        const int i=tid+k*bd;
        if(i<size) {
          float x=(vals[k]-(kind==1?mean:0.f))*inv;
          if(wp)x*=bf16(wp[aw+i]);
          if(bp)x+=bf16(bp[aw+i]);
          out[i]=x;
        }
      }
    }
  } else {
    for(int i=tid;i<size;i+=bd) {
      float x=(in[i]-(kind==1?mean:0.f))*inv;
      if(wp)x*=bf16(wp[aw+i]);
      if(bp)x+=bf16(bp[aw+i]);
      out[i]=x;
    }
  }
}
__global__ void gemv_scalar(Call a) {
  int row=blockIdx.x, cols=a.n[1];
  const auto* w=P<uint16_t>(a,0)+size_t(row)*cols;
  const auto* x=P<float>(a,1);
  const auto* scales=P<float>(a,3);
  float z=0;
  for(int i=threadIdx.x;i<cols;i+=T) {
    float v=bf16(w[i]);
    // BF16 checkpoint weights plus FP32 per-32 scales: round once to
    // their reference MXFP8 value when a scale tensor is supplied.
    if(scales) {
      float s=scales[size_t(row)*(cols/32)+i/32];
      v=s==0.f?0.f:e4m3(pack_e4m3(v/s))*s;
    }
    z=fmaf(v,x[i],z);
  }
  __shared__ float tmp[T];
  z=sum(z,tmp);
  if(threadIdx.x==0) P<float>(a,2)[row]=z;
}
__device__ float block_sum(float x, float* tmp) {
  const int t=threadIdx.x;
  tmp[t]=x;
  __syncthreads();
  for(int stride=blockDim.x/2;stride>0;stride/=2) {
    if(t<stride)tmp[t]+=tmp[t+stride];
    __syncthreads();
  }
  const float r=tmp[0];
  __syncthreads();
  return r;
}
__global__ void gemm_scalar(Call a) {
  // Scalar correctness reference: one block per output row, cached FP32 weight row.
  extern __shared__ float smem[];
  const int row=blockIdx.x, rows=a.n[0], cols=a.n[1], batch=a.n[2];
  const auto* w=P<uint16_t>(a,0)+size_t(row)*cols;
  const auto* x=P<float>(a,1);
  const auto* scales=P<float>(a,3);
  auto* out=P<float>(a,2);
  auto* wrow=smem;
  auto* tmp=smem+cols;
  for(int i=threadIdx.x;i<cols;i+=T) {
    float v=bf16(w[i]);
    if(scales) {
      float s=scales[size_t(row)*(cols/32)+i/32];
      v=s==0.f?0.f:e4m3(pack_e4m3(v/s))*s;
    }
    wrow[i]=v;
  }
  __syncthreads();
  for(int b=0;b<batch;++b) {
    const auto* xb=x+size_t(b)*cols;
    float z=0;
    for(int i=threadIdx.x;i<cols;i+=T)z=fmaf(wrow[i],xb[i],z);
    z=block_sum(z,tmp);
    if(threadIdx.x==0)out[size_t(b)*rows+row]=z;
  }
}
__global__ void prepack_mxfp8(Call a) {
  const int64_t total = a.n[0] * a.n[1];
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int cols = int(a.n[1]);
  auto* w = P<uint16_t>(a, 0);
  const auto* scales = P<float>(a, 1);
  const int row = int(i / cols);
  const int col = int(i - int64_t(row) * cols);
  const float s = scales[int64_t(row) * (cols / 32) + col / 32];
  const float v = bf16(w[i]);
  const float q = s == 0.f ? 0.f : e4m3(pack_e4m3(v / s)) * s;
  w[i] = bf16_bits(q);
}
__global__ void prepack_mxfp8_tn(Call a) {
  const int64_t total = a.n[0] * a.n[1];
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int rows = int(a.n[0]);
  const int k = int(i / rows);
  const int n = int(i - int64_t(k) * rows);
  auto* w = P<uint16_t>(a, 0);
  const auto* scales = P<float>(a, 1);
  const float s = scales[int64_t(k / 32) * rows + n];
  const float v = bf16(w[i]);
  const float q = s == 0.f ? 0.f : e4m3(pack_e4m3(v / s)) * s;
  w[i] = bf16_bits(q);
}
__global__ void cast_bf16(Call a) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= a.n[0]) return;
  P<uint16_t>(a, 1)[i] = bf16_bits(P<float>(a, 0)[i]);
}
__device__ float warp_max_value(float v) {
#if defined(__HIPCC__)
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
#else
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off, 32));
#endif
  return v;
}
__global__ void quant_cast_bf16(Call a) {
  const int g = int(blockIdx.x) * (blockDim.x / 32) + int(threadIdx.x) / 32;
  const int lane = int(threadIdx.x) & 31;
  const int64_t idx = int64_t(g) * 32 + lane;
  const int64_t count = a.n[0];
  const bool active = idx < count;
  const float v = active ? P<float>(a, 0)[idx] : 0.f;
  const float s = block_scale(warp_max_value(fabsf(v)));
  if (!active) return;
  const float q = s == 0.f ? 0.f : e4m3(pack_e4m3(v / s)) * s;
  P<uint16_t>(a, 1)[idx] = bf16_bits(q);
}
__global__ void gemv_opt(Call a) {
  const int rows = int(a.n[0]), cols = int(a.n[1]);
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (row >= rows) return;
  const auto* w = P<uint16_t>(a, 0) + int64_t(row) * cols;
  const auto* x = P<float>(a, 1);
  float acc = 0.f;
  if ((cols & 7) == 0) {
    const auto* wv = reinterpret_cast<const uint4*>(w);
    const int nvec = cols / 8;
    for (int i = lane; i < nvec; i += 32) {
      const uint4 raw = wv[i];
      const uint16_t* e = reinterpret_cast<const uint16_t*>(&raw);
      const int base = i * 8;
      #pragma unroll
      for (int j = 0; j < 8; ++j) acc = fmaf(bf16(e[j]), x[base + j], acc);
    }
  } else {
    for (int i = lane; i < cols; i += 32) acc = fmaf(bf16(w[i]), x[i], acc);
  }
#if defined(__HIPCC__)
  constexpr unsigned long long shfl_mask = ~0ull;
#else
  constexpr unsigned shfl_mask = 0xffffffffu;
#endif
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(shfl_mask, acc, off, 32);
  if (lane == 0) P<float>(a, 2)[row] = acc;
}
template<bool Split>
__global__ void gemv_tn_scalar(Call a, int splits) {
  const int rows = int(a.n[0]), cols = int(a.n[1]);
  const int c = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
  if (c >= rows) return;
  const int sp = Split ? int(blockIdx.y) : 0;
  const int k0 = Split ? int(int64_t(sp) * cols / splits) : 0;
  const int k1 = Split ? int(int64_t(sp + 1) * cols / splits) : cols;
  const auto* wt = P<uint16_t>(a, 0);
  const auto* x = P<float>(a, 1);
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
  const float v = (a0 + a1) + (a2 + a3);
  if (Split) P<float>(a, 3)[int64_t(sp) * rows + c] = v;
  else P<float>(a, 2)[c] = v;
}
template<bool Split>
__global__ void gemv_tn_vec(Call a, int splits) {
  const int rows = int(a.n[0]), cols = int(a.n[1]);
  const int c = (int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x)) * 8;
  if (c >= rows) return;
  const int sp = Split ? int(blockIdx.y) : 0;
  const int k0 = Split ? int(int64_t(sp) * cols / splits) : 0;
  const int k1 = Split ? int(int64_t(sp + 1) * cols / splits) : cols;
  const auto* wt = P<uint16_t>(a, 0);
  const auto* x = P<float>(a, 1);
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
  if (Split) {
    float* dst = P<float>(a, 3) + int64_t(sp) * rows + c;
    #pragma unroll
    for (int j = 0; j < 8; ++j) dst[j] = acc[j];
  } else {
    float* dst = P<float>(a, 2) + c;
    #pragma unroll
    for (int j = 0; j < 8; ++j) dst[j] = acc[j];
  }
}
__global__ void gemv_tn_reduce(Call a, int splits) {
  const int rows = int(a.n[0]);
  const int c = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
  if (c >= rows) return;
  const auto* part = P<float>(a, 3);
  float v = 0.f;
  for (int s = 0; s < splits; ++s) v += part[int64_t(s) * rows + c];
  P<float>(a, 2)[c] = v;
}
int launch_gemv_tn(const Call& a) {
  if (a.n[0] <= 0 || a.n[1] <= 0) return -1;
  const int rows = int(a.n[0]);
  const int splits = nemochonk::gpu::GemvTransposedSplits(a.n[0]);
  const bool vec = rows >= 16384 && (rows & 7) == 0 &&
      (reinterpret_cast<std::uintptr_t>(a.p[0]) & 15u) == 0;
  if (splits <= 1) {
    if (vec) gemv_tn_vec<false><<<(rows / 8 + 127) / 128, 128>>>(a, splits);
    else gemv_tn_scalar<false><<<(rows + 127) / 128, 128>>>(a, splits);
  } else {
    if (a.p[3] == nullptr) return -1;
    if (vec) {
      const int cb = (rows / 8 + 127) / 128;
      gemv_tn_vec<true><<<dim3(cb, splits), 128>>>(a, splits);
    } else {
      const int cb = (rows + 127) / 128;
      gemv_tn_scalar<true><<<dim3(cb, splits), 128>>>(a, splits);
    }
    gemv_tn_reduce<<<(rows + 127) / 128, 128>>>(a, splits);
  }
  return int(RT(GetLastError)());
}
template<int B>
__global__ void gemv_batch_opt(Call a) {
  const int rows = int(a.n[0]), cols = int(a.n[1]);
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (row >= rows) return;
  const auto* w = P<uint16_t>(a, 0) + int64_t(row) * cols;
  const auto* x = P<float>(a, 1);
  auto* out = P<float>(a, 2);
  float acc[B];
  #pragma unroll
  for (int b = 0; b < B; ++b) acc[b] = 0.f;
  if ((cols & 7) == 0 && (reinterpret_cast<std::uintptr_t>(w) & 15u) == 0) {
    const auto* wv = reinterpret_cast<const uint4*>(w);
    const int nvec = cols / 8;
    for (int i = lane; i < nvec; i += 32) {
      const uint4 raw = wv[i];
      const uint16_t* e = reinterpret_cast<const uint16_t*>(&raw);
      const int base = i * 8;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float wf = bf16(e[j]);
        #pragma unroll
        for (int b = 0; b < B; ++b)
          acc[b] = fmaf(wf, x[size_t(b) * cols + base + j], acc[b]);
      }
    }
  } else {
    for (int i = lane; i < cols; i += 32) {
      const float wf = bf16(w[i]);
      #pragma unroll
      for (int b = 0; b < B; ++b)
        acc[b] = fmaf(wf, x[size_t(b) * cols + i], acc[b]);
    }
  }
#if defined(__HIPCC__)
  constexpr unsigned long long shfl_mask = ~0ull;
#else
  constexpr unsigned shfl_mask = 0xffffffffu;
#endif
  #pragma unroll
  for (int b = 0; b < B; ++b) {
    for (int off = 16; off > 0; off >>= 1)
      acc[b] += __shfl_down_sync(shfl_mask, acc[b], off, 32);
    if (lane == 0) out[size_t(b) * rows + row] = acc[b];
  }
}
template<int B>
__global__ void gemv_tn_batch_scalar(Call a, int splits) {
  const int rows = int(a.n[0]), cols = int(a.n[1]);
  const int c = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
  if (c >= rows) return;
  const int sp = splits > 1 ? int(blockIdx.y) : 0;
  const int k0 = splits > 1 ? int(int64_t(sp) * cols / splits) : 0;
  const int k1 = splits > 1 ? int(int64_t(sp + 1) * cols / splits) : cols;
  const auto* wt = P<uint16_t>(a, 0);
  const auto* x = P<float>(a, 1);
  float acc[B];
  #pragma unroll
  for (int b = 0; b < B; ++b) acc[b] = 0.f;
  for (int k = k0; k < k1; ++k) {
    const uint32_t u = uint32_t(wt[int64_t(k) * rows + c]) << 16;
    const float wf = __uint_as_float(u);
    #pragma unroll
    for (int b = 0; b < B; ++b)
      acc[b] = fmaf(wf, x[size_t(b) * cols + k], acc[b]);
  }
  if (splits > 1) {
    float* part = P<float>(a, 3);
    #pragma unroll
    for (int b = 0; b < B; ++b)
      part[(size_t(sp) * B + b) * rows + c] = acc[b];
  } else {
    float* out = P<float>(a, 2);
    #pragma unroll
    for (int b = 0; b < B; ++b) out[size_t(b) * rows + c] = acc[b];
  }
}
template<int B>
__global__ void gemv_tn_batch_vec(Call a, int splits) {
  const int rows = int(a.n[0]), cols = int(a.n[1]);
  const int c = (int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x)) * 8;
  if (c >= rows) return;
  const int sp = splits > 1 ? int(blockIdx.y) : 0;
  const int k0 = splits > 1 ? int(int64_t(sp) * cols / splits) : 0;
  const int k1 = splits > 1 ? int(int64_t(sp + 1) * cols / splits) : cols;
  const auto* wt = P<uint16_t>(a, 0);
  const auto* x = P<float>(a, 1);
  float acc[B][8];
  #pragma unroll
  for (int b = 0; b < B; ++b)
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[b][j] = 0.f;
  for (int k = k0; k < k1; ++k) {
    const uint4 raw = *reinterpret_cast<const uint4*>(wt + int64_t(k) * rows + c);
    const uint16_t* e = reinterpret_cast<const uint16_t*>(&raw);
    float xb[B];
    #pragma unroll
    for (int b = 0; b < B; ++b) xb[b] = x[size_t(b) * cols + k];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float wf = __uint_as_float(uint32_t(e[j]) << 16);
      #pragma unroll
      for (int b = 0; b < B; ++b) acc[b][j] = fmaf(wf, xb[b], acc[b][j]);
    }
  }
  if (splits > 1) {
    float* part = P<float>(a, 3);
    #pragma unroll
    for (int b = 0; b < B; ++b) {
      float* dst = part + (size_t(sp) * B + b) * rows + c;
      #pragma unroll
      for (int j = 0; j < 8; ++j) dst[j] = acc[b][j];
    }
  } else {
    float* out = P<float>(a, 2);
    #pragma unroll
    for (int b = 0; b < B; ++b) {
      float* dst = out + size_t(b) * rows + c;
      #pragma unroll
      for (int j = 0; j < 8; ++j) dst[j] = acc[b][j];
    }
  }
}
__global__ void gemv_tn_batch_reduce(Call a, int splits) {
  const int rows = int(a.n[0]), batch = int(a.n[2]);
  const int64_t total = int64_t(rows) * batch;
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int b = int(i / rows);
  const int c = int(i - int64_t(b) * rows);
  const auto* part = P<float>(a, 3);
  float v = 0.f;
  for (int s = 0; s < splits; ++s) v += part[(size_t(s) * batch + b) * rows + c];
  P<float>(a, 2)[i] = v;
}
template<int B>
int launch_gemv_tn_batch_b(const Call& a, int splits) {
  const int rows = int(a.n[0]);
  const bool vec = rows >= 16384 && (rows & 7) == 0 &&
      (reinterpret_cast<std::uintptr_t>(a.p[0]) & 15u) == 0;
  const int cb = vec ? (rows / 8 + 127) / 128 : (rows + 127) / 128;
  if (splits <= 1) {
    if (vec) gemv_tn_batch_vec<B><<<cb, 128>>>(a, splits);
    else gemv_tn_batch_scalar<B><<<cb, 128>>>(a, splits);
  } else {
    if (a.p[3] == nullptr) return -1;
    if (vec) gemv_tn_batch_vec<B><<<dim3(cb, splits), 128>>>(a, splits);
    else gemv_tn_batch_scalar<B><<<dim3(cb, splits), 128>>>(a, splits);
    const int64_t total = int64_t(rows) * B;
    gemv_tn_batch_reduce<<<int((total + 255) / 256), 256>>>(a, splits);
  }
  return int(RT(GetLastError)());
}
int launch_gemv_tn_batch(const Call& a) {
  if (a.n[0] <= 0 || a.n[1] <= 0 || a.n[2] <= 0 || a.n[2] > 8) return -1;
  const int splits = nemochonk::gpu::GemvTransposedSplits(a.n[0]);
  switch (int(a.n[2])) {
    case 1: return launch_gemv_tn_batch_b<1>(a, splits);
    case 2: return launch_gemv_tn_batch_b<2>(a, splits);
    case 3: return launch_gemv_tn_batch_b<3>(a, splits);
    case 4: return launch_gemv_tn_batch_b<4>(a, splits);
    case 5: return launch_gemv_tn_batch_b<5>(a, splits);
    case 6: return launch_gemv_tn_batch_b<6>(a, splits);
    case 7: return launch_gemv_tn_batch_b<7>(a, splits);
    case 8: return launch_gemv_tn_batch_b<8>(a, splits);
    default: return -1;
  }
}
__global__ void relu(Call a) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<a.n[0]) P<float>(a,0)[i]=relu2(P<float>(a,0)[i],a.f[0]);
}
__global__ void add(Call a) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<a.n[0])P<float>(a,0)[i]+=P<float>(a,1)[i];
}
__global__ void conv(Call a) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  const int width=a.n[0], taps=a.n[1];
  if(i>=width)return;
  auto* hist=P<float>(a,2)+size_t(i)*(taps-1);
  auto* w=P<uint16_t>(a,1)+size_t(i)*taps;
  const float x=P<float>(a,0)[i];
  float y=x*bf16(w[taps-1]);
  for(int j=0;j<taps-1;++j)y=fmaf(hist[j],bf16(w[j]),y);
  for(int j=0;j<taps-2;++j)hist[j]=hist[j+1];
  hist[taps-2]=x;
  P<float>(a,0)[i]=silu(y);
}
__global__ void conv_batch_fallback(Call a) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  const int width=a.n[0], taps=a.n[1], batch=a.n[2];
  if(i>=width)return;
  auto* x=P<float>(a,0);
  auto* hist=P<float>(a,2)+size_t(i)*(taps-1);
  auto* w=P<uint16_t>(a,1)+size_t(i)*taps;
  float h[16];
  for(int j=0;j<taps-1;++j) h[j]=hist[j];
  for(int b=0;b<batch;++b) {
    const float raw=x[size_t(b)*width+i];
    float y=raw*bf16(w[taps-1]);
    for(int j=0;j<taps-1;++j) y=fmaf(h[j],bf16(w[j]),y);
    x[size_t(b)*width+i]=silu(y);
    for(int j=0;j<taps-2;++j) h[j]=h[j+1];
    h[taps-2]=raw;
  }
  for(int j=0;j<taps-1;++j) hist[j]=h[j];
}
constexpr int kConvTileCols = 32;
constexpr int kConvTileBatch = 64;
__global__ void conv_batch(Call a) {
  const int width=a.n[0], batch=a.n[2];
  const int cx=threadIdx.x&(kConvTileCols-1), ty=threadIdx.x>>5;
  const int col=blockIdx.x*kConvTileCols+cx;
  const int lane_rows=blockDim.x>>5;
  auto* x=P<float>(a,0);
  auto* w=P<uint16_t>(a,1);
  auto* hist=P<float>(a,2);
  __shared__ float s_raw[kConvTileCols][kConvTileBatch+3];
  __shared__ float s_halo[kConvTileCols][3];
  float w0=0.f,w1=0.f,w2=0.f,w3=0.f;
  if(col<width) {
    const uint16_t* wc=w+size_t(col)*4;
    w0=bf16(wc[0]);w1=bf16(wc[1]);w2=bf16(wc[2]);w3=bf16(wc[3]);
    if(ty==0) {
      const float* hc=hist+size_t(col)*3;
      s_halo[cx][0]=hc[0];s_halo[cx][1]=hc[1];s_halo[cx][2]=hc[2];
    }
  }
  __syncthreads();
  for(int b0=0;b0<batch;b0+=kConvTileBatch) {
    const int bt=batch-b0<kConvTileBatch?batch-b0:kConvTileBatch;
    if(col<width) {
      if(ty==0) {
        s_raw[cx][0]=s_halo[cx][0];
        s_raw[cx][1]=s_halo[cx][1];
        s_raw[cx][2]=s_halo[cx][2];
      }
      for(int t=ty;t<bt;t+=lane_rows)
        s_raw[cx][3+t]=x[size_t(b0+t)*width+col];
    }
    __syncthreads();
    if(col<width) {
      for(int t=ty;t<bt;t+=lane_rows) {
        const int base=3+t;
        float y=s_raw[cx][base]*w3;
        y=fmaf(s_raw[cx][base-3],w0,y);
        y=fmaf(s_raw[cx][base-2],w1,y);
        y=fmaf(s_raw[cx][base-1],w2,y);
        x[size_t(b0+t)*width+col]=silu(y);
      }
      if(ty==0) {
        const int shift=bt-3;
        const int r0=shift,r1=shift+1,r2=shift+2;
        const float h0=r0>=0?s_raw[cx][3+r0]:s_halo[cx][3+r0];
        const float h1=r1>=0?s_raw[cx][3+r1]:s_halo[cx][3+r1];
        const float h2=r2>=0?s_raw[cx][3+r2]:s_halo[cx][3+r2];
        s_halo[cx][0]=h0;s_halo[cx][1]=h1;s_halo[cx][2]=h2;
      }
    }
    __syncthreads();
  }
  if(col<width&&ty==0) {
    float* hc=hist+size_t(col)*3;
    hc[0]=s_halo[cx][0];hc[1]=s_halo[cx][1];hc[2]=s_halo[cx][2];
  }
}
constexpr int kGdpVPerWarp=4;
constexpr int kGdpKeepTile=1024;
__global__ void gdp_chunk(Call a) {
  const int h=blockIdx.y;
  const int kd=a.n[0],vd=a.n[1],steps=a.n[2],heads=a.n[3],batch=a.n[4];
  const int tid=threadIdx.x;
  const int warp=tid>>5,lane=tid&31;
  const int warps=blockDim.x>>5;
  const int vbase=(int(blockIdx.x)*warps+warp)*kGdpVPerWarp;
  const auto* q=P<float>(a,0);
  const auto* k=P<float>(a,1);
  const auto* value=P<float>(a,2);
  const auto* beta=P<float>(a,3);
  const auto* decay=P<float>(a,4);
  auto* mix=P<float>(a,5);
  auto* state=P<float>(a,6);
  const float log_a=-expf(bf16(P<uint16_t>(a,7)[h]));
  const float dt_bias=bf16(P<uint16_t>(a,8)[h]);
  __shared__ float s_keep[kGdpKeepTile];
  float s[kGdpVPerWarp][4];
  #pragma unroll
  for(int vi=0;vi<kGdpVPerWarp;++vi) {
    const int v=vbase+vi<vd?vbase+vi:vd-1;
    const float* st=state+(size_t(h)*vd+v)*kd;
    #pragma unroll
    for(int c=0;c<4;++c) {
      const int d=lane+c*32;
      s[vi][c]=d<kd?st[d]:0.f;
    }
  }
  for(int b0=0;b0<batch;b0+=kGdpKeepTile) {
    const int tile=batch-b0<kGdpKeepTile?batch-b0:kGdpKeepTile;
    for(int idx=tid;idx<tile;idx+=blockDim.x) {
      const int b=b0+idx;
      const float z=decay[size_t(b)*heads+h]+dt_bias;
      s_keep[idx]=expf(log_a*(z>20.f?z:log1pf(expf(z))));
    }
    __syncthreads();
    for(int bi=0;bi<tile;++bi) {
      const int b=b0+bi;
      const float keep=s_keep[bi];
      #pragma unroll
      for(int vi=0;vi<kGdpVPerWarp;++vi) {
        #pragma unroll
        for(int c=0;c<4;++c) s[vi][c]*=keep;
      }
      const size_t kb=(size_t(b)*heads+h)*steps*kd;
      const size_t vb=(size_t(b)*heads+h)*steps*vd;
      const size_t bb=size_t(b)*heads*steps+size_t(h)*steps;
      for(int j=0;j<steps;++j) {
        float key[4]={0.f,0.f,0.f,0.f};
        #pragma unroll
        for(int c=0;c<4;++c) {
          const int d=lane+c*32;
          if(d<kd) key[c]=k[kb+size_t(j)*kd+d];
        }
        float prior[kGdpVPerWarp];
        #pragma unroll
        for(int vi=0;vi<kGdpVPerWarp;++vi) {
          float dot=0.f;
          #pragma unroll
          for(int c=0;c<4;++c) dot=fmaf(s[vi][c],key[c],dot);
          prior[vi]=warp_sum_all(dot);
        }
        float vv[kGdpVPerWarp];
        const float* vrow=value+vb+size_t(j)*vd;
#if defined(__HIPCC__)
        if(vbase+kGdpVPerWarp<=vd&&(reinterpret_cast<std::uintptr_t>(vrow)&15u)==0) {
          const float4 v4=*reinterpret_cast<const float4*>(vrow+vbase);
          vv[0]=v4.x;vv[1]=v4.y;vv[2]=v4.z;vv[3]=v4.w;
        } else {
          #pragma unroll
          for(int vi=0;vi<kGdpVPerWarp;++vi) {
            const int v=vbase+vi<vd?vbase+vi:vd-1;
            vv[vi]=vrow[v];
          }
        }
#else
        #pragma unroll
        for(int vi=0;vi<kGdpVPerWarp;++vi) {
          const int v=vbase+vi<vd?vbase+vi:vd-1;
          vv[vi]=vrow[v];
        }
#endif
        float bs=0.f;
        if(lane==0) bs=sigmoid(beta[bb+j]);
#if defined(__HIPCC__)
        bs=__shfl_sync(~0ull,bs,0,32);
#else
        bs=__shfl_sync(0xffffffffu,bs,0,32);
#endif
        #pragma unroll
        for(int vi=0;vi<kGdpVPerWarp;++vi) {
          const float delta=bs*(vv[vi]-prior[vi]);
          #pragma unroll
          for(int c=0;c<4;++c) s[vi][c]=fmaf(delta,key[c],s[vi][c]);
        }
      }
      const size_t qb=(size_t(b)*heads+h)*kd;
      float qv[4]={0.f,0.f,0.f,0.f};
      #pragma unroll
      for(int c=0;c<4;++c) {
        const int d=lane+c*32;
        if(d<kd) qv[c]=q[qb+d];
      }
      float dq[kGdpVPerWarp];
      #pragma unroll
      for(int vi=0;vi<kGdpVPerWarp;++vi) {
        float acc=0.f;
        #pragma unroll
        for(int c=0;c<4;++c) acc=fmaf(qv[c],s[vi][c],acc);
        dq[vi]=warp_sum_all(acc)*rsqrtf(float(kd));
      }
      if(lane==0) {
        #pragma unroll
        for(int vi=0;vi<kGdpVPerWarp;++vi) {
          const int v=vbase+vi;
          if(v<vd) mix[(size_t(b)*heads+h)*vd+v]=dq[vi];
        }
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for(int vi=0;vi<kGdpVPerWarp;++vi) {
    const int v=vbase+vi;
    if(v<vd) {
      float* st=state+(size_t(h)*vd+v)*kd;
      #pragma unroll
      for(int c=0;c<4;++c) {
        const int d=lane+c*32;
        if(d<kd) st[d]=s[vi][c];
      }
    }
  }
}
__global__ void gated_rms(Call a) {
  const int width=a.n[0], h=blockIdx.x;
  auto* x=P<float>(a,0)+h*width;
  const auto* gate=P<float>(a,1)+h*width;
  const auto* w=P<uint16_t>(a,2)+h*width;
  __shared__ float tmp[T];
  float ss=0;
  for(int i=threadIdx.x;i<width;i+=T) {
    x[i]*=silu(gate[i]); ss+=x[i]*x[i];
  }
  const float inv=rsqrtf(sum(ss,tmp)/width+a.f[0]);
  for(int i=threadIdx.x;i<width;i+=T)x[i]*=inv*bf16(w[i]);
}
__global__ void gated_rms_batch(Call a) {
  const int width=a.n[0], heads=a.n[1], h=blockIdx.x, b=blockIdx.y;
  const size_t off=(size_t(b)*heads+h)*width;
  auto* x=P<float>(a,0)+off;
  const auto* gate=P<float>(a,1)+off;
  const auto* w=P<uint16_t>(a,2)+size_t(h)*width;
  __shared__ float tmp[8];
  const int tid=threadIdx.x,bd=blockDim.x;
  const int iters=(width+bd-1)/bd;
  float ss=0.f;
  if(iters<=4) {
    float vals[4];
    #pragma unroll
    for(int k=0;k<4;++k) {
      if(k<iters) {
        const int i=tid+k*bd;
        if(i<width) {
          const float v=x[i]*silu(gate[i]);
          vals[k]=v;
          ss=fmaf(v,v,ss);
        }
      }
    }
    const float inv=rsqrtf(block_sum_fast(ss,tmp)/width+a.f[0]);
    #pragma unroll
    for(int k=0;k<4;++k) {
      if(k<iters) {
        const int i=tid+k*bd;
        if(i<width) x[i]=vals[k]*inv*bf16(w[i]);
      }
    }
  } else {
    for(int i=tid;i<width;i+=bd) { x[i]*=silu(gate[i]); ss=fmaf(x[i],x[i],ss); }
    const float inv=rsqrtf(block_sum_fast(ss,tmp)/width+a.f[0]);
    for(int i=tid;i<width;i+=bd) x[i]*=inv*bf16(w[i]);
  }
}
__device__ void route_scalar_row(Call a) {
  const int experts=a.n[0], active=a.n[1], t=blockIdx.x;
  const auto* logits=P<float>(a,0)+size_t(t)*experts;
  auto* ids=P<int>(a,2)+size_t(t)*active;
  auto* weights=P<float>(a,3)+size_t(t)*active;
  float total=0.f;
  for(int k=0;k<active;++k) {
    int best=-1; float score=-INFINITY;
    for(int j=0;j<experts;++j) {
      bool used=false;
      for(int i=0;i<k;++i) used|=ids[i]==j;
      if(used) continue;
      const float s=sigmoid(logits[j])+P<float>(a,1)[j];
      if(best<0||s>score) {best=j;score=s;}
    }
    ids[k]=best;
    weights[k]=sigmoid(logits[best]);total+=weights[k];
  }
  for(int k=0;k<active;++k)weights[k]*=a.f[0]/total;
}
__global__ void route_scalar(Call a) { route_scalar_row(a); }
struct Best { float score; int id; };
__device__ Best better(Best a, Best b) {
  return b.score>a.score||(b.score==a.score&&b.id<a.id)?b:a;
}
__device__ Best warp_best(Best v) {
  for(int off=16;off>0;off>>=1) {
#if defined(__HIPCC__)
    Best other{__shfl_down(v.score,off,32),__shfl_down(v.id,off,32)};
#else
    Best other{__shfl_down_sync(0xffffffffu,v.score,off,32),
               __shfl_down_sync(0xffffffffu,v.id,off,32)};
#endif
    v=better(v,other);
  }
  return v;
}
__device__ Best block_best(Best v, Best* partial) {
  const int tid=threadIdx.x,lane=tid&31,warp=tid/32;
  v=warp_best(v);
  if(lane==0)partial[warp]=v;
  __syncthreads();
  if(warp==0) {
    v=lane<T/32?partial[lane]:Best{-INFINITY,0x7fffffff};
    v=warp_best(v);
    if(lane==0)partial[0]=v;
  }
  __syncthreads();
  return partial[0];
}
__global__ void route_parallel(Call a) {
  const int experts=a.n[0],active=a.n[1],row=blockIdx.x,tid=threadIdx.x;
  if(experts>512) {if(tid==0)route_scalar_row(a);return;}
  const auto* logits=P<float>(a,0)+size_t(row)*experts;
  const auto* bias=P<float>(a,1);
  auto* ids=P<int>(a,2)+size_t(row)*active;
  auto* weights=P<float>(a,3)+size_t(row)*active;
  __shared__ float scores[512],probs[512];
  __shared__ Best partial[T/32];
  __shared__ int nonfinite;
  if(tid==0)nonfinite=0;
  __syncthreads();
  for(int i=tid;i<experts;i+=T) {
    probs[i]=sigmoid(logits[i]);
    scores[i]=probs[i]+bias[i];
    if(!isfinite(scores[i]))atomicExch(&nonfinite,1);
  }
  __syncthreads();
  if(nonfinite) {if(tid==0)route_scalar_row(a);return;}
  for(int k=0;k<active;++k) {
    Best best{-INFINITY,0x7fffffff};
    for(int i=tid;i<experts;i+=T) {
      if(scores[i]!=-INFINITY)best=better(best,Best{scores[i],i});
    }
    best=block_best(best,partial);
    if(tid==0) {
      ids[k]=best.id;
      weights[k]=probs[best.id];
      scores[best.id]=-INFINITY;
    }
    __syncthreads();
  }
  if(tid==0) {
    float total=0.f;
    for(int k=0;k<active;++k)total+=weights[k];
    const float scale=a.f[0]/total;
    for(int k=0;k<active;++k)weights[k]*=scale;
  }
}
__global__ void argmax_partial(Call a) {
  const int tid=threadIdx.x;
  const auto* logits=P<float>(a,0);
  Best best{-INFINITY,0x7fffffff};
  for(int64_t i=int64_t(blockIdx.x)*T+tid;i<a.n[0];i+=int64_t(gridDim.x)*T) {
    const float score=logits[i];
    if(score>-INFINITY)best=better(best,Best{score,int(i)});
  }
  __shared__ Best partial[T/32];
  best=block_best(best,partial);
  if(tid==0) {
    P<float>(a,1)[blockIdx.x]=best.score;
    P<int>(a,2)[blockIdx.x]=best.id;
  }
}
__global__ void argmax_final(Call a,int count) {
  Best best{-INFINITY,0x7fffffff};
  for(int i=threadIdx.x;i<count;i+=T)
    best=better(best,Best{P<float>(a,1)[i],P<int>(a,2)[i]});
  __shared__ Best partial[T/32];
  best=block_best(best,partial);
  if(threadIdx.x==0)P<uint32_t>(a,3)[0]=best.id==0x7fffffff?0u:uint32_t(best.id);
}
template<bool Down> __global__ void expert(Call a) {
  const int rows=a.n[0], cols=a.n[1], slot=blockIdx.y;
  const int warp=threadIdx.x/32, lane=threadIdx.x&31;
  const int row=blockIdx.x*8+warp;
  if(row>=rows)return;
  auto p=P<ExpertPtrs>(a,0)[P<int>(a,1)[slot]];
  const auto* w=(Down?p.down:p.up)+size_t(row)*(cols/2);
  const auto* scales=(Down?p.down_scale:p.up_scale)+size_t(row)*(cols/32);
  const auto* x=P<float>(a,2)+(Down?size_t(slot)*cols:0);
  float z=0;
  if((cols&31)==0&&(reinterpret_cast<std::uintptr_t>(w)&15u)==0) {
    const int groups=cols/32;
    for(int g=lane;g<groups;g+=32) {
      const uint4 raw=*reinterpret_cast<const uint4*>(w+size_t(g)*16);
      const float scale=__uint_as_float(uint32_t(scales[g])<<23);
      const std::uint32_t words[4]={raw.x,raw.y,raw.z,raw.w};
      const float* xg=x+size_t(g)*32;
      #pragma unroll
      for(int wi=0;wi<4;++wi) {
        const std::uint32_t word=words[wi];
        #pragma unroll
        for(int b=0;b<4;++b) {
          const std::uint8_t byte=std::uint8_t((word>>(b*8))&255u);
          const int k=wi*8+b*2;
          z=fmaf(e2m1(byte&15)*scale,xg[k],z);
          z=fmaf(e2m1(byte>>4)*scale,xg[k+1],z);
        }
      }
    }
  } else {
    for(int i=lane;i<cols/2;i+=32) {
      const uint8_t wb=w[i];
      const float scale=__uint_as_float(uint32_t(scales[i>>4])<<23);
      z=fmaf(e2m1(wb&15)*scale,x[2*i],z);
      z=fmaf(e2m1(wb>>4)*scale,x[2*i+1],z);
    }
  }
#if defined(__HIPCC__)
  constexpr unsigned long long shfl_mask = ~0ull;
#else
  constexpr unsigned shfl_mask = 0xffffffffu;
#endif
  for(int off=16;off>0;off>>=1) z+=__shfl_down_sync(shfl_mask,z,off,32);
  if(lane==0)P<float>(a,3)[size_t(slot)*rows+row]=Down?z:relu2(z,a.f[0]);
}
__global__ void expert_reduce(Call a) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=a.n[0])return;
  float v=0;
  for(int s=0;s<a.n[1];++s)v=fmaf(P<float>(a,1)[s],P<float>(a,0)[size_t(s)*a.n[0]+i],v);
  P<float>(a,2)[i]=v;
}
__global__ void quant_round(Call a) {
  // One 32-element MXFP8 block; output may alias input.
  const int g=blockIdx.x,i=threadIdx.x, width=a.n[1];
  auto* in=P<float>(a,0)+width*g;
  auto* out=P<float>(a,1)+width*g;
  const float v=in[i];
  __shared__ float tmp[T];
  const float s=block_scale(fmaxf(maximum(fabsf(v),tmp),a.f[0]));
  out[i]=s==0.f?0.f:e4m3(pack_e4m3(v/s))*s;
}
__global__ void cache_write(Call a) {
  // Row of contiguous E4M3 bytes, with FP32 power-of-two scales appended.
  // Each input segment is 128 elements. K and V are separate buffers.
  const int g=blockIdx.x,t=threadIdx.x;
  const int part_width=a.n[0], parts=a.n[1], row_bytes=a.n[2];
  const bool batched=a.n[4]>0;
  const int token=batched?int(blockIdx.y):0;
  const int position=batched?int(a.n[5]+blockIdx.y):int(a.n[3]);
  const auto* source=P<float>(a,g/(part_width/T))+size_t(token)*part_width+
      (g%(part_width/T))*T;
  auto* row=P<uint8_t>(a,2)+size_t(position)*row_bytes;
  auto* scales=reinterpret_cast<float*>(row+parts*part_width);
  const float v=source[t];
  __shared__ float tmp[T];
  const float s=block_scale(fmaxf(maximum(fabsf(v),tmp),a.f[0]));
  if(t==0)scales[g]=s;
  row[g*T+t]=s==0.f?0:pack_e4m3(v/s);
}
__global__ void index_score(Call a) {
  // Four DSA Q heads share a single cached K. Weighted ReLU(dot).
  const int row=blockIdx.x,d=threadIdx.x;
  const int heads=a.n[0],width=a.n[1],stride=a.n[2];
  const auto* key=P<uint8_t>(a,2)+size_t(row)*stride;
  const float kval=e4m3(key[d])*(*reinterpret_cast<const float*>(key+width));
  __shared__ float tmp[T];
  float score=0;
  for(int h=0;h<heads;++h) {
    const float dot=sum(P<float>(a,0)[h*width+d]*kval,tmp);
    score+=P<float>(a,1)[h]*fmaxf(dot,0.f);
  }
  if(d==0) {
    P<float>(a,3)[row]=score*rsqrtf(float(width*heads));
    P<int>(a,4)[row]=row;
  }
}
__device__ float warp_sum(float v) {
#if defined(__HIPCC__)
  for(int off=16;off>0;off>>=1)v+=__shfl_down(v,off,32);
#else
  for(int off=16;off>0;off>>=1)v+=__shfl_down_sync(0xffffffffu,v,off,32);
#endif
  return v;
}
__device__ __forceinline__ float shfl_down16(float v,int off) {
#if defined(__HIPCC__)
  return __shfl_down(v,off,16);
#else
  return __shfl_down_sync(0xffffffffu,v,off,16);
#endif
}
__device__ __forceinline__ int shfl_down32i(int v,int off) {
#if defined(__HIPCC__)
  return __shfl_down(v,off,32);
#else
  return __shfl_down_sync(0xffffffffu,v,off,32);
#endif
}
__device__ __forceinline__ float shfl_xor8(float v,int mask) {
#if defined(__HIPCC__)
  return __shfl_xor(v,mask,8);
#else
  return __shfl_xor_sync(0x0000ffffu,v,mask,8);
#endif
}
__device__ __forceinline__ int shfl_src32i(int v,int src) {
#if defined(__HIPCC__)
  return __shfl(v,src,32);
#else
  return __shfl_sync(0xffffffffu,v,src,32);
#endif
}
__device__ __forceinline__ float shfl_src32f(float v,int src) {
#if defined(__HIPCC__)
  return __shfl(v,src,32);
#else
  return __shfl_sync(0xffffffffu,v,src,32);
#endif
}
__device__ __forceinline__ uint32_t warp_ballot32(bool pred) {
#if defined(__HIPCC__)
  return uint32_t(__ballot(pred?1:0));
#else
  return __ballot_sync(0xffffffffu,pred?1:0);
#endif
}
__device__ __forceinline__ void index_dot_row128(
    const float (&q)[4][8], const float (&w)[4], const std::uint8_t* key,
    float norm, int lane_in_group, float* out) {
  const int dbase=lane_in_group*8;
  const uint32_t lo=*reinterpret_cast<const uint32_t*>(key+dbase);
  const uint32_t hi=*reinterpret_cast<const uint32_t*>(key+dbase+4);
  const float scale=*reinterpret_cast<const float*>(key+128);
  const float2 p0=e4m3x2(uint16_t(lo));
  const float2 p1=e4m3x2(uint16_t(lo>>16));
  const float2 p2=e4m3x2(uint16_t(hi));
  const float2 p3=e4m3x2(uint16_t(hi>>16));
  float kv[8];
  kv[0]=p0.x*scale;kv[1]=p0.y*scale;
  kv[2]=p1.x*scale;kv[3]=p1.y*scale;
  kv[4]=p2.x*scale;kv[5]=p2.y*scale;
  kv[6]=p3.x*scale;kv[7]=p3.y*scale;
  float d[4];
  #pragma unroll
  for(int h=0;h<4;++h) {
    float s=0.f;
    #pragma unroll
    for(int i=0;i<8;++i) s=fmaf(q[h][i],kv[i],s);
    d[h]=s;
  }
  #pragma unroll
  for(int off=8;off>0;off>>=1) {
    #pragma unroll
    for(int h=0;h<4;++h) d[h]+=shfl_down16(d[h],off);
  }
  if(lane_in_group==0) {
    float total=0.f;
    #pragma unroll
    for(int h=0;h<4;++h) total+=w[h]*fmaxf(d[h],0.f);
    *out=total*norm;
  }
}
__global__ void index_score128(Call a) {
  const int stride=a.n[2],len=int(a.n[3]);
  const int lane=threadIdx.x&31,warp=threadIdx.x/32;
  const int warps=blockDim.x/32;
  const int group=lane>>4,lane_in_group=lane&15;
  const auto* iq=P<float>(a,0);
  const auto* iw=P<float>(a,1);
  const auto* cache=P<uint8_t>(a,2);
  auto* scores=P<float>(a,3);
  auto* ids=P<int>(a,4);
  float q[4][8];
  const int dbase=lane_in_group*8;
  #pragma unroll
  for(int h=0;h<4;++h)
    #pragma unroll
    for(int i=0;i<8;++i) q[h][i]=iq[h*128+dbase+i];
  float w[4];
  #pragma unroll
  for(int h=0;h<4;++h) w[h]=iw[h];
  const float norm=rsqrtf(128.f*4.f);
  const int warp_global=blockIdx.x*warps+warp;
  const int pair_stride=gridDim.x*warps;
  for(int base_row=warp_global*2;base_row<len;base_row+=pair_stride*2) {
    const int row=base_row+group;
    const int safe_row=row<len?row:len-1;
    const auto* key=cache+size_t(safe_row)*stride;
    float result=0.f;
    index_dot_row128(q,w,key,norm,lane_in_group,&result);
    if(lane_in_group==0&&row<len) {
      scores[row]=result;
      ids[row]=row;
    }
  }
}
__global__ void index_score_batch128(Call a) {
  const int stride=a.n[2],score_stride=a.n[3],base_pos=a.n[5];
  const int b=blockIdx.x,warp=threadIdx.x/32,lane=threadIdx.x&31;
  const int warps=blockDim.x/32;
  const int group=lane>>4,lane_in_group=lane&15;
  const int len=base_pos+b+1;
  const auto* iq=P<float>(a,0)+size_t(b)*4*128;
  const auto* iw=P<float>(a,1)+size_t(b)*4;
  const auto* cache=P<uint8_t>(a,2);
  auto* scores=P<float>(a,3)+size_t(b)*score_stride;
  float q[4][8];
  const int dbase=lane_in_group*8;
  #pragma unroll
  for(int h=0;h<4;++h)
    #pragma unroll
    for(int i=0;i<8;++i) q[h][i]=iq[h*128+dbase+i];
  float w[4];
  #pragma unroll
  for(int h=0;h<4;++h) w[h]=iw[h];
  const float norm=rsqrtf(128.f*4.f);
  for(int base_row=warp*2;base_row<len;base_row+=warps*2) {
    const int row=base_row+group;
    const int safe_row=row<len?row:len-1;
    const auto* key=cache+size_t(safe_row)*stride;
    float result=0.f;
    index_dot_row128(q,w,key,norm,lane_in_group,&result);
    if(lane_in_group==0&&row<len) scores[row]=result;
  }
}
__global__ void index_score_batch(Call a) {
  const int heads=a.n[0],width=a.n[1],stride=a.n[2],score_stride=a.n[3];
  const int base_pos=a.n[5],warp=threadIdx.x/32,lane=threadIdx.x&31;
  const int b=blockIdx.y;
  const int len=base_pos+b+1;
  const auto* iq=P<float>(a,0)+size_t(b)*heads*width;
  const auto* iw=P<float>(a,1)+size_t(b)*heads;
  const auto* cache=P<uint8_t>(a,2);
  auto* scores=P<float>(a,3)+size_t(b)*score_stride;
  const int warps=blockDim.x/32;
  for(int row=blockIdx.x*warps+warp;row<len;row+=gridDim.x*warps) {
    const auto* key=cache+size_t(row)*stride;
    const float scale=*reinterpret_cast<const float*>(key+width);
    float score=0;
    if(width==128) {
      const uint32_t raw=*reinterpret_cast<const uint32_t*>(key+lane*4);
      float kv[4];
      #pragma unroll
      for(int t=0;t<4;++t) kv[t]=e4m3(std::uint8_t(raw>>(t*8))) * scale;
      for(int h=0;h<heads;++h) {
        const float* q=iq+h*width+lane*4;
        float dot=fmaf(q[0],kv[0],fmaf(q[1],kv[1],fmaf(q[2],kv[2],q[3]*kv[3])));
        dot=warp_sum(dot);
        if(lane==0)score+=iw[h]*fmaxf(dot,0.f);
      }
    } else {
      for(int h=0;h<heads;++h) {
        float dot=0;
        for(int i=lane;i<width;i+=32)
          dot=fmaf(iq[h*width+i],e4m3(key[i])*scale,dot);
        dot=warp_sum(dot);
        if(lane==0)score+=iw[h]*fmaxf(dot,0.f);
      }
    }
    if(lane==0)scores[row]=score*rsqrtf(float(width*heads));
  }
}
__global__ void attention_score(Call a) {
  const int h=blockIdx.y,j=blockIdx.x,d=threadIdx.x;
  const int width=a.n[0], selected=a.n[1],stride=a.n[2];
  const int index=P<int>(a,2)[j];
  const auto* kv=P<uint8_t>(a,1)+size_t(index)*stride;
  const auto* scales=reinterpret_cast<const float*>(kv+2*width);
  const auto* q=P<float>(a,0)+h*width;
  float z=0;
  for(int i=d;i<width;i+=T) z=fmaf(q[i],e4m3(kv[i])*scales[i/T],z);
  __shared__ float tmp[T];
  z=sum(z,tmp)*rsqrtf(float(width));
  if(d==0) P<float>(a,3)[size_t(h)*selected+j]=z;
}
__global__ void softmax(Call a) {
  const int h=blockIdx.x, count=a.n[0];
  auto* scores=P<float>(a,0)+size_t(h)*count;
  float mx=-INFINITY,z=0;
  __shared__ float tmp[T];
  for(int j=threadIdx.x;j<count;j+=T)mx=fmaxf(mx,scores[j]);
  mx=maximum(mx,tmp);
  for(int j=threadIdx.x;j<count;j+=T){scores[j]=expf(scores[j]-mx);z+=scores[j];}
  z=sum(z,tmp);
  for(int j=threadIdx.x;j<count;j+=T)scores[j]/=z;
}
__global__ void attention_value(Call a) {
  const int h=blockIdx.x,width=a.n[0],selected=a.n[1],stride=a.n[2];
  for(int d=threadIdx.x;d<width;d+=T) {
    float out=0;
    for(int j=0;j<selected;++j) {
      const auto* row=P<uint8_t>(a,1)+size_t(P<int>(a,2)[j])*stride;
      const auto* scales=reinterpret_cast<const float*>(row+2*width);
      out=fmaf(P<float>(a,0)[size_t(h)*selected+j],e4m3(row[width+d])*scales[(width+d)/T],out);
    }
    P<float>(a,3)[h*width+d]=out;
  }
}
__global__ void scale(Call a) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<a.n[0])P<float>(a,0)[i]*=a.f[0];
}
__device__ uint32_t order_key(float value) {
  const uint32_t bits=value==0.f?0u:__float_as_uint(value);
  return (bits&0x80000000u)?~bits:(bits^0x80000000u);
}
__device__ bool bitonic_better(uint32_t ka,int ia,uint32_t kb,int ib) {
  return ka>kb||(ka==kb&&ia<ib);
}
__device__ void bitonic_swap(uint32_t& ka,int& ia,uint32_t& kb,int& ib,bool desc) {
  const bool a_better=bitonic_better(ka,ia,kb,ib);
  if((desc&&!a_better)||(!desc&&a_better)) {
    const uint32_t tk=ka;const int ti=ia;
    ka=kb;ia=ib;kb=tk;ib=ti;
  }
}
__global__ void topk_batch(Call a) {
  const int b=blockIdx.x,topk=a.n[0],stride=a.n[1],base_pos=a.n[3];
  const int len=base_pos+b+1;
  if(len<=topk)return;
  const auto* scores=P<float>(a,0)+size_t(b)*stride;
  auto* out=P<int>(a,1)+size_t(b)*topk;
  __shared__ uint32_t keys[2048];
  __shared__ int ids[2048];
  __shared__ int hist[2048];
  __shared__ int warp_tot[8];
  __shared__ int chosen_s;
  __shared__ int keep_s;
  __shared__ int filled_s;
  const int t=threadIdx.x,threads=blockDim.x;
  const int lane=t&31,warp=t>>5;
  uint32_t prefix=0,mask=0;
  int remaining=topk;
  for(int pass=0;pass<3;++pass) {
    const int shift=pass==0?21:(pass==1?10:0);
    const uint32_t binmask=pass==2?1023u:2047u;
    for(int i=t;i<2048;i+=threads) hist[i]=0;
    __syncthreads();
    for(int i=t;i<len;i+=threads) {
      const uint32_t key=order_key(scores[i]);
      if((key&mask)==prefix) atomicAdd(&hist[(key>>shift)&binmask],1);
    }
    __syncthreads();
    int seg=0;
    #pragma unroll
    for(int k=0;k<8;++k) seg+=hist[t*8+k];
    int incl=seg;
    #pragma unroll
    for(int off=1;off<32;off<<=1) {
      const int other=shfl_down32i(incl,off);
      if(lane+off<32) incl+=other;
    }
    if(lane==0) warp_tot[warp]=incl;
    __syncthreads();
    int base=0;
    for(int w=warp+1;w<8;++w) base+=warp_tot[w];
    base+=incl-seg;
    if(base<remaining&&base+seg>=remaining) {
      int acc=0;
      for(int k=7;k>=0;--k) {
        const int j=t*8+k;
        const int hv=hist[j];
        acc+=hv;
        if(base+acc>=remaining) {
          chosen_s=j;
          keep_s=remaining-(base+acc-hv);
          break;
        }
      }
    }
    __syncthreads();
    const int chosen=chosen_s;
    prefix|=uint32_t(chosen)<<shift;
    mask|=(pass==2?0x3ffu:0x7ffu)<<shift;
    remaining=keep_s;
    __syncthreads();
  }
  if(t==0) filled_s=0;
  __syncthreads();
  for(int base_i=0;base_i<len;base_i+=threads) {
    const int i=base_i+t;
    bool match=false;
    uint32_t key=0;
    if(i<len) {
      key=order_key(scores[i]);
      match=key>prefix;
    }
    const uint32_t bm=warp_ballot32(match);
    if(bm) {
      int basepos=0;
      if(lane==0) basepos=atomicAdd(&filled_s,__popc(bm));
      basepos=shfl_src32i(basepos,0);
      if(match) {
        const uint32_t lower=(lane==0?0u:((1u<<lane)-1u));
        const int pos=basepos+__popc(bm&lower);
        if(pos<topk) {keys[pos]=key;ids[pos]=i;}
      }
    }
  }
  __syncthreads();
  const int needed=remaining;
  const int strict_greater=topk-needed;
  if(needed==1) {
    int best=0x7fffffff;
    for(int i=t;i<len;i+=threads) {
      if(order_key(scores[i])==prefix&&i<best) best=i;
    }
    #pragma unroll
    for(int off=16;off>0;off>>=1) {
      const int other=shfl_down32i(best,off);
      if(lane+off<32) best=min(best,other);
    }
    if(lane==0) warp_tot[warp]=best;
    __syncthreads();
    if(t==0) {
      int m=warp_tot[0];
      for(int w=1;w<8;++w) m=min(m,warp_tot[w]);
      if(strict_greater<topk) {keys[strict_greater]=prefix;ids[strict_greater]=m;}
    }
    __syncthreads();
  } else {
    if(t==0) {
      int pos=strict_greater;
      for(int i=0;i<len&&pos<topk;++i) {
        if(order_key(scores[i])==prefix) {keys[pos]=prefix;ids[pos]=i;++pos;}
      }
    }
    __syncthreads();
  }
  for(int k=2;k<=topk;k<<=1) {
    for(int j=k>>1;j>0;j>>=1) {
      for(int idx=t;idx<topk;idx+=threads) {
        const int other=idx^j;
        if(other>idx)bitonic_swap(keys[idx],ids[idx],keys[other],ids[other],(idx&k)==0);
      }
      __syncthreads();
    }
  }
  for(int idx=t;idx<topk;idx+=threads)out[idx]=ids[idx];
}
__global__ void attention_batch(Call a) {
  const int width=a.n[0],stride=a.n[1],heads=a.n[2];
  const int base_pos=a.n[4],topk=a.n[5];
  const int h=blockIdx.x,b=blockIdx.y,d=threadIdx.x;
  const int len=base_pos+b+1,selected=len<topk?len:topk;
  const auto* cache=P<uint8_t>(a,1);
  auto* mix=P<float>(a,3)+size_t(b)*heads*width;
  __shared__ float scores[2048];
  __shared__ float vpart[4][256];
  __shared__ float tmp[4];
  const bool identity=len<=topk;
  const int warp=d/32,lane=d&31;
  const auto* q=P<float>(a,0)+size_t(b)*heads*width+size_t(h)*width;
  const auto* selected_ids=P<int>(a,2)+size_t(b)*topk;
  auto index_of=[&](int j)->int { return identity?j:selected_ids[j]; };
  for(int j=warp;j<selected;j+=4) {
    const auto* row=cache+size_t(index_of(j))*stride;
    const float scale=reinterpret_cast<const float*>(row+2*width)[lane>>4];
    const uint2 raw=*reinterpret_cast<const uint2*>(row+lane*8);
    const float* qv=q+lane*8;
    const std::uint32_t bytes[2]={raw.x,raw.y};
    float dot=0;
    #pragma unroll
    for(int w=0;w<2;++w) {
      const std::uint32_t word=bytes[w];
      #pragma unroll
      for(int t=0;t<4;++t) {
        const int i=w*4+t;
        dot=fmaf(qv[i],e4m3(std::uint8_t(word>>(t*8)))*scale,dot);
      }
    }
    dot=warp_sum(dot);
    if(lane==0) scores[j]=dot*rsqrtf(float(width));
  }
  __syncthreads();
  float mx=-INFINITY;
  for(int j=d;j<selected;j+=T) mx=fmaxf(mx,scores[j]);
  #pragma unroll
  for(int off=16;off>0;off>>=1)
    mx=fmaxf(mx,__shfl_down_sync(
#if defined(__HIPCC__)
        ~0ull,
#else
        0xffffffffu,
#endif
        mx,off,32));
  if(lane==0) tmp[warp]=mx;
  __syncthreads();
  mx=fmaxf(fmaxf(tmp[0],tmp[1]),fmaxf(tmp[2],tmp[3]));
  float zsum=0;
  for(int j=d;j<selected;j+=T) {
    const float e=expf(scores[j]-mx);
    scores[j]=e;
    zsum+=e;
  }
  #pragma unroll
  for(int off=16;off>0;off>>=1)
    zsum+=__shfl_down_sync(
#if defined(__HIPCC__)
        ~0ull,
#else
        0xffffffffu,
#endif
        zsum,off,32);
  if(lane==0) tmp[warp]=zsum;
  __syncthreads();
  zsum=tmp[0]+tmp[1]+tmp[2]+tmp[3];
  const float inv_z=1.f/zsum;
  for(int j=d;j<selected;j+=T) scores[j]*=inv_z;
  __syncthreads();
  float acc[8]={0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
  for(int j=warp;j<selected;j+=4) {
    const auto* row=cache+size_t(index_of(j))*stride;
    const float scale=reinterpret_cast<const float*>(row+2*width)[(width+lane*8)>>7];
    const float w=scores[j];
    const uint2 raw=*reinterpret_cast<const uint2*>(row+width+lane*8);
    const std::uint32_t bytes[2]={raw.x,raw.y};
    #pragma unroll
    for(int wi=0;wi<2;++wi) {
      const std::uint32_t word=bytes[wi];
      #pragma unroll
      for(int t=0;t<4;++t) {
        const int i=wi*4+t;
        acc[i]=fmaf(w,e4m3(std::uint8_t(word>>(t*8)))*scale,acc[i]);
      }
    }
  }
  #pragma unroll
  for(int i=0;i<8;++i) vpart[warp][lane*8+i]=acc[i];
  __syncthreads();
  if(warp==0) {
    for(int i=0;i<8;++i) {
      const float v=vpart[0][lane*8+i]+vpart[1][lane*8+i]+
          vpart[2][lane*8+i]+vpart[3][lane*8+i];
      mix[size_t(h)*width+lane*8+i]=v;
    }
  }
}
__global__ void attention_batch_mqa16(Call a) {
  constexpr int R=8;
  const int stride=a.n[1];
  const int base_pos=a.n[4],topk=a.n[5];
  const int b=blockIdx.x;
  const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
  const int len=base_pos+b+1,selected=len<topk?len:topk;
  const auto* cache=P<uint8_t>(a,1);
  const int* selected_ids=P<int>(a,2)+size_t(b)*topk;
  auto* mix=P<float>(a,3)+size_t(b)*16*256;
  __shared__ float kv[R][512];
  __shared__ float sc[8][2][R];
  __shared__ float wt[8][2][R];
  __shared__ float alpha_s[8][2];
  const auto* qbase=P<float>(a,0)+size_t(b)*16*256;
  const int h0=warp*2,h1=h0+1;
  float q0[8],q1[8];
  #pragma unroll
  for(int i=0;i<8;++i) {
    const int d=lane+32*i;
    q0[i]=qbase[h0*256+d];
    q1[i]=qbase[h1*256+d];
  }
  float m0=-INFINITY,m1=-INFINITY,l0=0.f,l1=0.f;
  float acc0[8]={0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
  float acc1[8]={0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
  const bool identity=len<=topk;
  const float norm=rsqrtf(256.f);
  for(int j0=0;j0<selected;j0+=R) {
    const int rows=min(R,selected-j0);
    if(warp<rows) {
      const int index=identity?j0+warp:selected_ids[j0+warp];
      const auto* row=cache+size_t(index)*stride;
      const float ks[2]={*reinterpret_cast<const float*>(row+512),
                         *reinterpret_cast<const float*>(row+516)};
      const float vs[2]={*reinterpret_cast<const float*>(row+520),
                         *reinterpret_cast<const float*>(row+524)};
      #pragma unroll
      for(int i=0;i<4;++i) {
        const int d=lane*2+64*i;
        const int half=d>>7;
        const float2 kp=e4m3x2(*reinterpret_cast<const uint16_t*>(row+d));
        const float2 vp=e4m3x2(*reinterpret_cast<const uint16_t*>(row+256+d));
        kv[warp][d]=kp.x*ks[half];
        kv[warp][d+1]=kp.y*ks[half];
        kv[warp][256+d]=vp.x*vs[half];
        kv[warp][256+d+1]=vp.y*vs[half];
      }
    }
    __syncthreads();
    for(int r=0;r<rows;++r) {
      float d0=0.f,d1=0.f;
      #pragma unroll
      for(int i=0;i<8;++i) {
        const int d=lane+32*i;
        const float k=kv[r][d];
        d0=fmaf(q0[i],k,d0);
        d1=fmaf(q1[i],k,d1);
      }
      d0=warp_sum(d0);
      d1=warp_sum(d1);
      if(lane==0) {
        sc[warp][0][r]=d0*norm;
        sc[warp][1][r]=d1*norm;
      }
    }
    __syncwarp();
    const int grp=lane>>3;
    const int row_lane=lane&7;
    if(grp<2) {
      float score=(row_lane<rows)?sc[warp][grp][row_lane]:-INFINITY;
      float tmax=score;
      #pragma unroll
      for(int off=4;off>0;off>>=1) tmax=fmaxf(tmax,shfl_xor8(tmax,off));
      const float mold=grp==0?m0:m1;
      const float lold=grp==0?l0:l1;
      const float mnew=fmaxf(mold,tmax);
      const float alpha=expf(mold-mnew);
      float w=(row_lane<rows)?expf(score-mnew):0.f;
      wt[warp][grp][row_lane]=w;
      float lsum=w;
      #pragma unroll
      for(int off=4;off>0;off>>=1) lsum+=shfl_xor8(lsum,off);
      if(grp==0) {m0=mnew;l0=lold*alpha+lsum;}
      else {m1=mnew;l1=lold*alpha+lsum;}
      if(row_lane==0) alpha_s[warp][grp]=alpha;
    }
    __syncwarp();
    const float a0=alpha_s[warp][0],a1=alpha_s[warp][1];
    #pragma unroll
    for(int i=0;i<8;++i) {
      acc0[i]*=a0;
      acc1[i]*=a1;
    }
    for(int r=0;r<rows;++r) {
      const float w0=wt[warp][0][r],w1=wt[warp][1][r];
      #pragma unroll
      for(int i=0;i<8;++i) {
        const int d=lane+32*i;
        const float v=kv[r][256+d];
        acc0[i]=fmaf(w0,v,acc0[i]);
        acc1[i]=fmaf(w1,v,acc1[i]);
      }
    }
    __syncthreads();
  }
  const float inv0=1.f/shfl_src32f(l0,0),inv1=1.f/shfl_src32f(l1,8);
  #pragma unroll
  for(int i=0;i<8;++i) {
    const int d=lane+32*i;
    mix[size_t(h0)*256+d]=acc0[i]*inv0;
    mix[size_t(h1)*256+d]=acc1[i]*inv1;
  }
}
__global__ void attention_score_mqa16(Call a) {
  const int selected=a.n[1],stride=a.n[2];
  const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
  const auto* cache=P<uint8_t>(a,1);
  const auto* selected_ids=P<int>(a,2);
  auto* out=P<float>(a,3);
  const auto* q=P<float>(a,0);
  const int h0=warp*2,h1=h0+1;
  float q0[8],q1[8];
  #pragma unroll
  for(int i=0;i<8;++i) {
    const int d=lane+32*i;
    q0[i]=q[h0*256+d];
    q1[i]=q[h1*256+d];
  }
  __shared__ float sk[256];
  const float norm=rsqrtf(256.f);
  for(int j=blockIdx.x;j<selected;j+=gridDim.x) {
    const int index=selected_ids[j];
    const auto* row=cache+size_t(index)*stride;
    if(tid<128) {
      const int d=tid*2;
      const float scale=*reinterpret_cast<const float*>(row+512+(d>>7)*4);
      const float2 v=e4m3x2(*reinterpret_cast<const uint16_t*>(row+d));
      sk[d]=v.x*scale;
      sk[d+1]=v.y*scale;
    }
    __syncthreads();
    float d0=0.f,d1=0.f;
    #pragma unroll
    for(int i=0;i<8;++i) {
      const int dim=lane+32*i;
      const float k=sk[dim];
      d0=fmaf(q0[i],k,d0);
      d1=fmaf(q1[i],k,d1);
    }
    d0=warp_sum(d0);
    d1=warp_sum(d1);
    if(lane==0) {
      out[size_t(h0)*selected+j]=d0*norm;
      out[size_t(h1)*selected+j]=d1*norm;
    }
    __syncthreads();
  }
}
__global__ void attention_value_mqa16(Call a) {
  constexpr int R=32;
  const int width=256,selected=a.n[1],stride=a.n[2];
  const int tid=threadIdx.x;
  const int head=tid>>4,dim=tid&15;
  const int d0=blockIdx.x*16,d=d0+dim;
  const auto* w=P<float>(a,0);
  const auto* cache=P<uint8_t>(a,1);
  const auto* selected_ids=P<int>(a,2);
  auto* out=P<float>(a,3);
  __shared__ float sv[R][16];
  float acc=0.f;
  const int load_row=tid>>3;
  const int load_col=tid&7;
  const int load_dim=d0+load_col*2;
  const int load_scale_idx=2+(load_dim>>7);
  for(int j0=0;j0<selected;j0+=R) {
    const int rows=min(R,selected-j0);
    if(load_row<rows) {
      const int idx=selected_ids[j0+load_row];
      const auto* row=cache+size_t(idx)*stride;
      const float scale=*reinterpret_cast<const float*>(row+512+load_scale_idx*4);
      const float2 v=e4m3x2(*reinterpret_cast<const uint16_t*>(row+256+load_dim));
      sv[load_row][load_col*2]=v.x*scale;
      sv[load_row][load_col*2+1]=v.y*scale;
    }
    __syncthreads();
    const float* wh=w+size_t(head)*selected+j0;
    for(int r=0;r<rows;++r) acc=fmaf(wh[r],sv[r][dim],acc);
    __syncthreads();
  }
  out[size_t(head)*width+d]=acc;
}
int blocks(int64_t n) {return int((n+T-1)/T);}
thread_local char g_dense_error[256] = "";
std::mutex g_dense_mutex;
int launch_gemm_scalar(const Call& a) {
  const int shared=int((a.n[1]+T)*sizeof(float));
  if(shared>48*1024) {
    const void* func=reinterpret_cast<const void*>(gemm_scalar);
    const auto st=RT_FUNC_ATTR(func,RT_FUNC_MAX_DYN,shared);
    if(st!=RT(Success))return int(st);
  }
  gemm_scalar<<<a.n[0],T,shared>>>(a);
  return int(RT(GetLastError)());
}
#if defined(__HIPCC__)
struct DenseSlot { int ordinal=-1; rocblas_handle handle=nullptr; };
DenseSlot g_dense_slots[16];
rocblas_handle dense_handle(int ordinal) {
  if(ordinal<0||ordinal>=16)return nullptr;
  auto& s=g_dense_slots[ordinal];
  if(!s.handle) {
    if(rocblas_create_handle(&s.handle)!=rocblas_status_success) { s.handle=nullptr; return nullptr; }
    rocblas_set_pointer_mode(s.handle,rocblas_pointer_mode_host);
    rocblas_set_stream(s.handle,nullptr);
    s.ordinal=ordinal;
  }
  return s.handle;
}
int dense_gemm(const void* w,const void* x,void* y,int64_t N,int64_t K,int64_t B,int ordinal) {
  std::lock_guard<std::mutex> lock(g_dense_mutex);
  rocblas_handle h=dense_handle(ordinal);
  if(!h) {
    std::snprintf(g_dense_error,sizeof(g_dense_error),"rocblas_create_handle failed device=%d",ordinal);
    return -1000;
  }
  const float alpha=1.f, beta=0.f;
  const auto st=rocblas_gemm_ex(h,rocblas_operation_transpose,rocblas_operation_none,
      (rocblas_int)N,(rocblas_int)B,(rocblas_int)K,&alpha,
      w,rocblas_datatype_bf16_r,(rocblas_int)K,
      x,rocblas_datatype_bf16_r,(rocblas_int)K,
      &beta,
      y,rocblas_datatype_f32_r,(rocblas_int)N,
      y,rocblas_datatype_f32_r,(rocblas_int)N,
      rocblas_datatype_f32_r,rocblas_gemm_algo_standard,0,0);
  if(st!=rocblas_status_success) {
    std::snprintf(g_dense_error,sizeof(g_dense_error),"rocblas_gemm_ex failed status=%d N=%lld K=%lld B=%lld",int(st),(long long)N,(long long)K,(long long)B);
    return -1000-int(st);
  }
  return int(RT(GetLastError)());
}
int dense_gemm_tn(const void* w,const void* x,void* y,int64_t N,int64_t K,int64_t B,int ordinal) {
  std::lock_guard<std::mutex> lock(g_dense_mutex);
  rocblas_handle h=dense_handle(ordinal);
  if(!h) {
    std::snprintf(g_dense_error,sizeof(g_dense_error),"rocblas_create_handle failed device=%d",ordinal);
    return -1000;
  }
  const float alpha=1.f, beta=0.f;
  const auto st=rocblas_gemm_ex(h,rocblas_operation_none,rocblas_operation_none,
      (rocblas_int)N,(rocblas_int)B,(rocblas_int)K,&alpha,
      w,rocblas_datatype_bf16_r,(rocblas_int)N,
      x,rocblas_datatype_bf16_r,(rocblas_int)K,
      &beta,
      y,rocblas_datatype_f32_r,(rocblas_int)N,
      y,rocblas_datatype_f32_r,(rocblas_int)N,
      rocblas_datatype_f32_r,rocblas_gemm_algo_standard,0,0);
  if(st!=rocblas_status_success) {
    std::snprintf(g_dense_error,sizeof(g_dense_error),"rocblas_gemm_ex(TN) failed status=%d N=%lld K=%lld B=%lld",int(st),(long long)N,(long long)K,(long long)B);
    return -1000-int(st);
  }
  return int(RT(GetLastError)());
}
#else
struct DenseSlot { int ordinal=-1; cublasHandle_t handle=nullptr; };
DenseSlot g_dense_slots[16];
cublasHandle_t dense_handle(int ordinal) {
  if(ordinal<0||ordinal>=16)return nullptr;
  auto& s=g_dense_slots[ordinal];
  if(!s.handle) {
    if(cublasCreate(&s.handle)!=CUBLAS_STATUS_SUCCESS) { s.handle=nullptr; return nullptr; }
    cublasSetPointerMode(s.handle,CUBLAS_POINTER_MODE_HOST);
    cublasSetStream(s.handle,nullptr);
    s.ordinal=ordinal;
  }
  return s.handle;
}
int dense_gemm(const void* w,const void* x,void* y,int64_t N,int64_t K,int64_t B,int ordinal) {
  std::lock_guard<std::mutex> lock(g_dense_mutex);
  cublasHandle_t h=dense_handle(ordinal);
  if(!h) {
    std::snprintf(g_dense_error,sizeof(g_dense_error),"cublasCreate failed device=%d",ordinal);
    return -1000;
  }
  const float alpha=1.f, beta=0.f;
  const auto st=cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,(int)N,(int)B,(int)K,&alpha,
      w,CUDA_R_16BF,(int)K,
      x,CUDA_R_16BF,(int)K,
      &beta,y,CUDA_R_32F,(int)N,
      CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  if(st!=CUBLAS_STATUS_SUCCESS) {
    std::snprintf(g_dense_error,sizeof(g_dense_error),"cublasGemmEx failed status=%d N=%lld K=%lld B=%lld",int(st),(long long)N,(long long)K,(long long)B);
    return -1000-int(st);
  }
  return int(RT(GetLastError)());
}
int dense_gemm_tn(const void* w,const void* x,void* y,int64_t N,int64_t K,int64_t B,int ordinal) {
  std::lock_guard<std::mutex> lock(g_dense_mutex);
  cublasHandle_t h=dense_handle(ordinal);
  if(!h) {
    std::snprintf(g_dense_error,sizeof(g_dense_error),"cublasCreate failed device=%d",ordinal);
    return -1000;
  }
  const float alpha=1.f, beta=0.f;
  const auto st=cublasGemmEx(h,CUBLAS_OP_N,CUBLAS_OP_N,(int)N,(int)B,(int)K,&alpha,
      w,CUDA_R_16BF,(int)N,
      x,CUDA_R_16BF,(int)K,
      &beta,y,CUDA_R_32F,(int)N,
      CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  if(st!=CUBLAS_STATUS_SUCCESS) {
    std::snprintf(g_dense_error,sizeof(g_dense_error),"cublasGemmEx(TN) failed status=%d N=%lld K=%lld B=%lld",int(st),(long long)N,(long long)K,(long long)B);
    return -1000-int(st);
  }
  return int(RT(GetLastError)());
}
#endif
}  // namespace

struct ProfileEvent {
  int category;
  RT(Event_t) event;
};
struct ProfileState {
  std::mutex mutex;
  std::vector<ProfileEvent> events;
};
ProfileState g_profile[16];
extern "C" int nc_profile_begin(int ordinal) {
  const auto r = RT(SetDevice)(ordinal);
  if (r != RT(Success)) return int(r);
  if (ordinal < 0 || ordinal >= 16) return -1;
  std::lock_guard<std::mutex> lock(g_profile[ordinal].mutex);
  for (auto& e : g_profile[ordinal].events) RT(EventDestroy)(e.event);
  g_profile[ordinal].events.clear();
  return 0;
}
extern "C" int nc_profile_mark(int ordinal, int category) {
  const auto r = RT(SetDevice)(ordinal);
  if (r != RT(Success)) return int(r);
  if (ordinal < 0 || ordinal >= 16) return -1;
  RT(Event_t event{});
  const auto st = RT(EventCreate)(&event);
  if (st != RT(Success)) return int(st);
  const auto rec = RT(EventRecord)(event, nullptr);
  if (rec != RT(Success)) {
    (void)RT(EventDestroy)(event);
    return int(rec);
  }
  std::lock_guard<std::mutex> lock(g_profile[ordinal].mutex);
  g_profile[ordinal].events.push_back({category, event});
  return 0;
}
extern "C" int nc_profile_report(int ordinal, double* milliseconds) {
  if (ordinal < 0 || ordinal >= 16) return -1;
  const auto r = RT(SetDevice)(ordinal);
  if (r != RT(Success)) return int(r);
  const auto st = RT(DeviceSynchronize)();
  if (st != RT(Success)) return int(st);
  std::array<double, 16> sums{};
  std::lock_guard<std::mutex> lock(g_profile[ordinal].mutex);
  auto& events = g_profile[ordinal].events;
  for (std::size_t i = 0; i + 1 < events.size(); ++i) {
    float elapsed = 0.f;
    const auto et = RT(EventElapsedTime)(&elapsed, events[i].event, events[i + 1].event);
    if (et != RT(Success)) {
      for (auto& e : events) RT(EventDestroy)(e.event);
      events.clear();
      return int(et);
    }
    if (events[i].category >= 0 && events[i].category < 16)
      sums[events[i].category] += elapsed;
  }
  for (auto& e : events) RT(EventDestroy)(e.event);
  events.clear();
  for (int i = 0; i < 16; ++i) milliseconds[i] = sums[i];
  return 0;
}

extern "C" int nc_launch(int ordinal,int opcode,const Call* p) {
  auto rc=RT(SetDevice)(ordinal);
  if(rc!=RT(Success))return int(rc);
  const auto a=*p;
  switch(static_cast<Op>(opcode)) {
    case Op::kEmbed: embed<<<blocks(a.n[0]*a.n[1]),T>>>(a);break;
    case Op::kWideRead: wide_read<<<blocks(int64_t(a.n[0])*(a.n[2]>0?a.n[2]:1)),T>>>(a);break;
    case Op::kWideWrite:
      if((a.n[0]&3)==0) {
        const int vectors=int(a.n[0]/4);
        const int gx=(vectors+T*4-1)/(T*4);
        wide_write<<<dim3(gx>0?gx:1,int(a.n[1]),int(a.n[2]>0?a.n[2]:1)),T>>>(a);
      } else wide_write<<<blocks(int64_t(a.n[0])*a.n[1]*(a.n[2]>0?a.n[2]:1)),T>>>(a);
      break;
    case Op::kReadNorm: {
      const int nt=a.n[0]>=1024?256:T;
      read_norm<<<int(a.n[2]>0?a.n[2]:1),nt,size_t(a.n[0])*sizeof(float)>>>(a);
      break;
    }
    case Op::kNorm: {
      const bool warp_path=(a.n[0]<=1024)&&((a.n[0]&3)==0)&&
          ((reinterpret_cast<std::uintptr_t>(a.p[0])|reinterpret_cast<std::uintptr_t>(a.p[1]))&15u)==0;
      if(warp_path) {
        const int gw=int((a.n[1]+3)/4);
        norm_warp<<<gw>0?gw:1,T>>>(a);
      } else {
        const int nt=a.n[0]<=256?T:256;
        norm<<<a.n[1],nt>>>(a);
      }
      break;
    }
    case Op::kGemv: {
      const bool vec = a.p[3]==nullptr && a.n[0]>0 && a.n[1]>0 && (a.n[1]&7)==0 &&
          (reinterpret_cast<std::uintptr_t>(a.p[0])&15u)==0;
      if(vec) {
        constexpr int warps=4;
        gemv_opt<<<int((a.n[0]+warps-1)/warps),warps*32>>>(a);
      } else {
        gemv_scalar<<<a.n[0],T>>>(a);
      }
      break;
    }
    case Op::kGemm: {
      if(a.p[3]==nullptr && a.n[0]>0 && a.n[1]>0 && a.n[2]>0) {
        const int st=dense_gemm(a.p[0],a.p[1],a.p[2],a.n[0],a.n[1],a.n[2],ordinal);
        if(st)return st;
      } else {
        const int st=launch_gemm_scalar(a);
        if(st)return st;
      }
      break;
    }
    case Op::kGemmTn: {
      if(a.p[3]==nullptr && a.n[0]>0 && a.n[1]>0 && a.n[2]>0) {
        const int st=dense_gemm_tn(a.p[0],a.p[1],a.p[2],a.n[0],a.n[1],a.n[2],ordinal);
        if(st)return st;
      } else return -1;
      break;
    }
    case Op::kGemvTn: {
      const int st=launch_gemv_tn(a);
      if(st)return st;
      break;
    }
    case Op::kGemvTnBatch: {
      const int st=launch_gemv_tn_batch(a);
      if(st)return st;
      break;
    }
    case Op::kPrepackMxfp8Tn: prepack_mxfp8_tn<<<blocks(a.n[0]*a.n[1]),T>>>(a);break;
    case Op::kGemvBatch: {
      if(a.n[0]<=0||a.n[1]<=0||a.n[2]<=0||a.n[2]>8) return -1;
      const int warps=4;
      const int grid=int((a.n[0]+warps-1)/warps);
      switch(int(a.n[2])) {
        case 1: gemv_batch_opt<1><<<grid,warps*32>>>(a);break;
        case 2: gemv_batch_opt<2><<<grid,warps*32>>>(a);break;
        case 3: gemv_batch_opt<3><<<grid,warps*32>>>(a);break;
        case 4: gemv_batch_opt<4><<<grid,warps*32>>>(a);break;
        case 5: gemv_batch_opt<5><<<grid,warps*32>>>(a);break;
        case 6: gemv_batch_opt<6><<<grid,warps*32>>>(a);break;
        case 7: gemv_batch_opt<7><<<grid,warps*32>>>(a);break;
        case 8: gemv_batch_opt<8><<<grid,warps*32>>>(a);break;
        default: return -1;
      }
      break;
    }
    case Op::kPrepackMxfp8: prepack_mxfp8<<<blocks(a.n[0]*a.n[1]),T>>>(a);break;
    case Op::kCastBf16: cast_bf16<<<blocks(a.n[0]),T>>>(a);break;
    case Op::kQuantCastBf16: {
      const int warps=T/32;
      const int64_t groups=a.n[0]/32;
      quant_cast_bf16<<<int((groups+warps-1)/warps),T>>>(a);
      break;
    }
    case Op::kGemmScalar: {
      const int st=launch_gemm_scalar(a);
      if(st)return st;
      break;
    }
    case Op::kGemvScalar: gemv_scalar<<<a.n[0],T>>>(a);break;
    case Op::kRelu2: relu<<<blocks(a.n[0]),T>>>(a);break;
    case Op::kAdd: add<<<blocks(a.n[0]),T>>>(a);break;
    case Op::kConv: conv<<<blocks(a.n[0]),T>>>(a);break;
    case Op::kConvBatch:
      if(a.n[1]==4) {
        const int gx=int((a.n[0]+kConvTileCols-1)/kConvTileCols);
        conv_batch<<<gx>0?gx:1,256>>>(a);
      } else conv_batch_fallback<<<blocks(a.n[0]),T>>>(a);
      break;
    case Op::kGdp: {
      Call b=a; b.n[4]=1;
      gdp_chunk<<<dim3((int(a.n[1])+kGdpVPerWarp*4-1)/(kGdpVPerWarp*4),a.n[3]),T>>>(b);break;
    }
    case Op::kGdpChunk:
      gdp_chunk<<<dim3((int(a.n[1])+kGdpVPerWarp*4-1)/(kGdpVPerWarp*4),a.n[3]),T>>>(a);break;
    case Op::kGatedRms: gated_rms<<<a.n[1],T>>>(a);break;
    case Op::kGatedRmsBatch: {
      const int nt=a.n[0]<=64?64:T;
      gated_rms_batch<<<dim3(a.n[1],a.n[2]),nt>>>(a);
      break;
    }
    case Op::kRoute:
      if(a.n[0]<=0||a.n[1]<=0||a.n[1]>a.n[0])return -1;
      route_parallel<<<int(a.n[2]>0?a.n[2]:1),T>>>(a);break;
    case Op::kRouteScalar: route_scalar<<<int(a.n[2]>0?a.n[2]:1),1>>>(a);break;
    case Op::kArgmax: {
      if(a.n[0]<=0||a.n[0]>0x7fffffff||!a.p[0]||!a.p[1]||!a.p[2]||!a.p[3])return -1;
      static thread_local int last_ordinal=-1, units=0;
      if(last_ordinal!=ordinal) {
#if defined(__HIPCC__)
        hipDeviceProp_t prop{};
        const auto st=hipGetDeviceProperties(&prop,ordinal);
#else
        cudaDeviceProp prop{};
        const auto st=cudaGetDeviceProperties(&prop,ordinal);
#endif
        if(st!=RT(Success))return int(st);
        units=prop.multiProcessorCount;
        last_ordinal=ordinal;
      }
      const int n=std::max(1,std::min({4*units,nemochonk::gpu::kArgmaxMaxBlocks,
                                    int((a.n[0]+T-1)/T)}));
      argmax_partial<<<n,T>>>(a);
      const auto st=RT(GetLastError)();
      if(st!=RT(Success))return int(st);
      argmax_final<<<1,T>>>(a,n);
      break;
    }
    case Op::kExpertUp: expert<false><<<dim3((int(a.n[0])+7)/8,a.n[2]),256>>>(a);break;
    case Op::kExpertDown: expert<true><<<dim3((int(a.n[0])+7)/8,a.n[2]),256>>>(a);break;
    case Op::kExpertReduce: expert_reduce<<<blocks(a.n[0]),T>>>(a);break;
    case Op::kQuantRound: quant_round<<<a.n[0]/a.n[1],a.n[1]>>>(a);break;
    case Op::kCacheWrite:
      cache_write<<<dim3(a.n[0]*a.n[1]/T,a.n[4]>0?a.n[4]:1),T>>>(a);break;
    case Op::kIndexScore:
      if(a.n[0]==4&&a.n[1]==128) {
        const int len=int(a.n[3]);
        const int gx=std::max(1,std::min((len+15)/16,512));
        index_score128<<<gx,256>>>(a);
      } else index_score<<<a.n[3],T>>>(a);
      break;
    case Op::kIndexScoreBatch: {
      if(a.n[0]==4&&a.n[1]==128) {
        index_score_batch128<<<std::max(1,int(a.n[4])),256>>>(a);
      } else {
        const int max_len=int(a.n[5]+a.n[4]);
        const int warps=T/32;
        const int gx=std::min((max_len+warps-1)/warps,256);
        index_score_batch<<<dim3(gx>0?gx:1,a.n[4]),T>>>(a);
      }
      break;
    }
    case Op::kTopKBatch: topk_batch<<<int(a.n[2]),256>>>(a);break;
    case Op::kAttentionBatch:
      if(a.n[0]==256&&a.n[2]==16) attention_batch_mqa16<<<std::max(1,int(a.n[3])),256>>>(a);
      else attention_batch<<<dim3(a.n[2],a.n[3]),T>>>(a);
      break;
    case Op::kAttentionScore:
      if(a.n[0]==256&&a.n[3]==16) {
        const int gx=std::max(1,std::min(int(a.n[1]),512));
        attention_score_mqa16<<<gx,256>>>(a);
      } else attention_score<<<dim3(a.n[1],a.n[3]),T>>>(a);
      break;
    case Op::kSoftmax: softmax<<<a.n[1],T>>>(a);break;
    case Op::kAttentionValue:
      if(a.n[0]==256&&a.n[3]==16) attention_value_mqa16<<<16,256>>>(a);
      else attention_value<<<a.n[3],T>>>(a);
      break;
    case Op::kScale: scale<<<blocks(a.n[0]),T>>>(a);break;
    default:return -1;
  }
  return int(RT(GetLastError)());
}
extern "C" int nc_sync(int ordinal) {
  auto r=RT(SetDevice)(ordinal);
  return int(r==RT(Success)?RT(DeviceSynchronize)():r);
}
extern "C" int nc_download(int ordinal,void* dst,const void* src,size_t bytes) {
  auto r=RT(SetDevice)(ordinal);
  return int(r==RT(Success)?RT(Memcpy)(dst,src,bytes,RT(MemcpyDeviceToHost)):r);
}
extern "C" int nc_copy(int ordinal,void* dst,const void* src,size_t bytes) {
  auto r=RT(SetDevice)(ordinal);
  return int(r==RT(Success)?RT(Memcpy)(dst,src,bytes,RT(MemcpyDeviceToDevice)):r);
}
extern "C" int nc_zero(int ordinal,void* dst,size_t bytes) {
  auto r=RT(SetDevice)(ordinal);
  return int(r==RT(Success)?RT(Memset)(dst,0,bytes):r);
}
extern "C" int nc_sort_bytes(int ordinal,int count,size_t* size) {
  auto r=RT(SetDevice)(ordinal);
  if(r!=RT(Success))return int(r);
  return int(radix::DeviceRadixSort::SortPairsDescending(nullptr,*size,
      static_cast<const float*>(nullptr),static_cast<float*>(nullptr),
      static_cast<const int*>(nullptr),static_cast<int*>(nullptr),count));
}
extern "C" int nc_sort(int ordinal,int count,void* work,size_t bytes,const float* score,
                        float* sorted,const int* indices,int* result) {
  auto r=RT(SetDevice)(ordinal);
  if(r!=RT(Success))return int(r);
  return int(radix::DeviceRadixSort::SortPairsDescending(work,bytes,score,sorted,indices,result,count));
}
extern "C" const char* nc_dense_backend() {
  return DENSE_BACKEND_NAME;
}
extern "C" int nc_dense_transposed_weights() {
#if defined(__HIPCC__)
  return 1;
#else
  return 0;
#endif
}
extern "C" const char* nc_error(int status) {
  if(status<=-1000) return g_dense_error[0]?g_dense_error:"dense blas error";
  return status<0?"invalid operation":RT(GetErrorString)(static_cast<RT(Error_t)>(status));
}
