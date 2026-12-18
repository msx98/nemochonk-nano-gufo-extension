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
#include <cstdio>
#include <mutex>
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
__device__ float e4m3(uint8_t x) {
  const int e = (x >> 3) & 15, m = x & 7;
  if (e == 15 && m == 7) return nanf("");
  float v = e == 0 ? ldexpf(float(m), -9) : ldexpf(1.f + float(m) / 8.f, e - 7);
  return (x & 128) ? -v : v;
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
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  const int width=a.n[0], streams=a.n[1], batch=a.n[2]>0?a.n[2]:1;
  if(i>=width*streams*batch)return;
  const int b=i/(width*streams), rem=i-b*width*streams;
  const int s=rem/width, col=rem-s*width;
  const float w=2.f*sigmoid(bf16(P<uint16_t>(a,2)[s]));
  const float r=1.f-a.f[0]*sigmoid(-bf16(P<uint16_t>(a,3)[s]));
  P<float>(a,0)[i]=r*P<float>(a,0)[i]+w*P<float>(a,1)[b*width+col];
}
__global__ void norm(Call a) {
  // kind 0: RMS with optional BF16 affine; kind 1: LayerNorm; kind 2: L2.
  // n[1]=groups; n[3]!=0 broadcasts one affine weight/bias over all groups.
  const int size=a.n[0], kind=a.n[2], g=blockIdx.x;
  const bool shared=a.n[3]!=0;
  const auto* in=P<float>(a,0)+size_t(g)*size;
  auto* out=P<float>(a,1)+size_t(g)*size;
  __shared__ float tmp[T];
  float m=0, ss=0;
  for(int i=threadIdx.x;i<size;i+=T) {m+=in[i];ss+=in[i]*in[i];}
  m=sum(m,tmp)/size;
  ss=sum(ss,tmp);
  const float inv=kind==2 ? rsqrtf(ss+a.f[0]) :
      rsqrtf(fmaxf(0.f,ss/size-(kind==1?m*m:0.f))+a.f[0]);
  for(int i=threadIdx.x;i<size;i+=T) {
    float x=(in[i]-(kind==1?m:0.f))*inv;
    if(a.p[2])x*=bf16(P<uint16_t>(a,2)[shared?i:size_t(g)*size+i]);
    if(a.p[3])x+=bf16(P<uint16_t>(a,3)[shared?i:size_t(g)*size+i]);
    out[i]=x;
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
__global__ void cast_bf16(Call a) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= a.n[0]) return;
  P<uint16_t>(a, 1)[i] = bf16_bits(P<float>(a, 0)[i]);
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
__global__ void conv_batch(Call a) {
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
__global__ void gdp(Call a) {
  // State [heads,value_dim,key_dim]; row per block, one thread per key.
  int h=blockIdx.y,v=blockIdx.x,d=threadIdx.x;
  const int kd=a.n[0], vd=a.n[1], steps=a.n[2];
  const auto* q=P<float>(a,0)+h*kd;
  const auto* k=P<float>(a,1)+h*steps*kd;
  const auto* value=P<float>(a,2)+h*steps*vd;
  const auto* beta=P<float>(a,3)+h*steps;
  auto* state=P<float>(a,6)+(size_t(h)*vd+v)*kd;
  const auto z=P<float>(a,4)[h]+bf16(P<uint16_t>(a,8)[h]);
  const auto log_decay=-expf(bf16(P<uint16_t>(a,7)[h]))*(z>20.f?z:log1pf(expf(z)));
  const float keep=expf(log_decay);
  float s=state[d]*keep;
  __shared__ float tmp[T];
  for(int j=0;j<steps;++j) {
    const float key=k[j*kd+d];
    const float prior=sum(s*key,tmp);
    s=fmaf(sigmoid(beta[j])*(value[j*vd+v]-prior),key,s);
  }
  state[d]=s;
  const float y=sum(q[d]*s,tmp)*rsqrtf(float(kd));
  if(d==0)P<float>(a,5)[h*vd+v]=y;
}
__global__ void gdp_chunk(Call a) {
  const int h=blockIdx.y,v=blockIdx.x,d=threadIdx.x;
  const int kd=a.n[0],vd=a.n[1],steps=a.n[2],heads=a.n[3],batch=a.n[4];
  const bool active=d<kd;
  const auto* q=P<float>(a,0);
  const auto* k=P<float>(a,1);
  const auto* value=P<float>(a,2);
  const auto* beta=P<float>(a,3);
  const auto* decay=P<float>(a,4);
  auto* mix=P<float>(a,5);
  auto* state=P<float>(a,6)+(size_t(h)*vd+v)*kd;
  const float log_a=-expf(bf16(P<uint16_t>(a,7)[h]));
  const float dt_bias=bf16(P<uint16_t>(a,8)[h]);
  __shared__ float tmp[T];
  float s=active?state[d]:0.f;
  for(int b=0;b<batch;++b) {
    const float z=decay[size_t(b)*heads+h]+dt_bias;
    const float keep=expf(log_a*(z>20.f?z:log1pf(expf(z))));
    s*=keep;
    const size_t kb=(size_t(b)*heads+h)*steps*kd;
    const size_t vb=(size_t(b)*heads+h)*steps*vd;
    const size_t bb=size_t(b)*heads*steps+size_t(h)*steps;
    for(int j=0;j<steps;++j) {
      const float key=active?k[kb+size_t(j)*kd+d]:0.f;
      const float prior=sum(s*key,tmp);
      if(active) s=fmaf(sigmoid(beta[bb+j])*(value[vb+size_t(j)*vd+v]-prior),key,s);
    }
    const float qv=active?q[(size_t(b)*heads+h)*kd+d]:0.f;
    const float y=sum(qv*s,tmp)*rsqrtf(float(kd));
    if(active&&d==0) mix[(size_t(b)*heads+h)*vd+v]=y;
  }
  if(active) state[d]=s;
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
  __shared__ float tmp[T];
  float ss=0;
  for(int i=threadIdx.x;i<width;i+=T) { x[i]*=silu(gate[i]); ss+=x[i]*x[i]; }
  const float inv=rsqrtf(sum(ss,tmp)/width+a.f[0]);
  for(int i=threadIdx.x;i<width;i+=T) x[i]*=inv*bf16(w[i]);
}
__global__ void route(Call a) {
  if(threadIdx.x)return;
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
template<bool Down> __global__ void expert(Call a) {
  const int row=blockIdx.x, slot=blockIdx.y;
  const int cols=a.n[1], rows=a.n[0];
  auto p=P<ExpertPtrs>(a,0)[P<int>(a,1)[slot]];
  const auto* w=(Down?p.down:p.up)+size_t(row)*(cols/2);
  const auto* scales=(Down?p.down_scale:p.up_scale)+size_t(row)*(cols/32);
  const auto* x=P<float>(a,2)+(Down?size_t(slot)*cols:0);
  float z=0;
  // Each iteration gathers a packed byte and two activations.
  for(int i=threadIdx.x;i<cols/2;i+=T) {
    uint8_t wb=w[i];
    const float scale=ldexpf(1.f,int(scales[i/16])-127);
    z=fmaf(e2m1(wb&15)*scale,x[2*i],z);
    z=fmaf(e2m1(wb>>4)*scale,x[2*i+1],z);
  }
  __shared__ float tmp[T];
  z=sum(z,tmp);
  if(threadIdx.x==0)P<float>(a,3)[size_t(slot)*rows+row]=Down?z:relu2(z,a.f[0]);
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
    for(int h=0;h<heads;++h) {
      float dot=0;
      for(int i=lane;i<width;i+=32)
        dot=fmaf(iq[h*width+i],e4m3(key[i])*scale,dot);
      dot=warp_sum(dot);
      if(lane==0)score+=iw[h]*fmaxf(dot,0.f);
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
  __shared__ int hist[256];
  __shared__ int chosen;
  __shared__ int keep;
  __shared__ int filled;
  const int t=threadIdx.x,threads=blockDim.x;
  uint32_t prefix=0,mask=0;
  int remaining=topk;
  for(int pass=0;pass<4;++pass) {
    const int shift=24-pass*8;
    for(int i=t;i<256;i+=threads)hist[i]=0;
    __syncthreads();
    for(int i=t;i<len;i+=threads) {
      const uint32_t key=order_key(scores[i]);
      if((key&mask)==prefix)atomicAdd(&hist[(key>>shift)&255u],1);
    }
    __syncthreads();
    if(t==0) {
      int acc=0;
      int bin=0;
      for(int j=255;j>=0;--j) {
        if(acc+hist[j]>=remaining) {bin=j;break;}
        acc+=hist[j];
      }
      chosen=bin;
      keep=remaining-acc;
    }
    __syncthreads();
    prefix|=uint32_t(chosen)<<shift;
    mask|=0xffu<<shift;
    remaining=keep;
  }
  if(t==0)filled=0;
  __syncthreads();
  for(int i=t;i<len;i+=threads) {
    const uint32_t key=order_key(scores[i]);
    if(key>prefix) {
      const int pos=atomicAdd(&filled,1);
      if(pos<topk) {keys[pos]=key;ids[pos]=i;}
    }
  }
  __syncthreads();
  // Reserve every strictly higher score before admitting ties. Otherwise
  // an arbitrary atomic arrival order may discard higher-scoring rows.
  // Fill ties by ascending position for deterministic causal selection.
  if(t==0) {
    int pos=filled;
    for(int i=0;i<len&&pos<topk;++i) {
      if(order_key(scores[i])==prefix) {keys[pos]=prefix;ids[pos]=i;++pos;}
    }
  }
  __syncthreads();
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
  __shared__ int indices[2048];
  __shared__ float tmp[T];
  const bool identity=len<=topk;
  const int warp=d/32,lane=d&31,warps=blockDim.x/32;
  const auto* q=P<float>(a,0)+size_t(b)*heads*width+size_t(h)*width;
  const auto* selected_ids=P<int>(a,2)+size_t(b)*topk;
  for(int j=d;j<selected;j+=T)indices[j]=identity?j:selected_ids[j];
  __syncthreads();
  for(int j=warp;j<selected;j+=warps) {
    const auto* row=cache+size_t(indices[j])*stride;
    const auto* scales=reinterpret_cast<const float*>(row+2*width);
    float z=0;
    for(int i=lane;i<width;i+=32)z=fmaf(q[i],e4m3(row[i])*scales[i/T],z);
    z=warp_sum(z);
    if(lane==0)scores[j]=z*rsqrtf(float(width));
  }
  __syncthreads();
  float mx=-INFINITY;
  for(int j=d;j<selected;j+=T)mx=fmaxf(mx,scores[j]);
  mx=maximum(mx,tmp);
  float zsum=0;
  for(int j=d;j<selected;j+=T){scores[j]=expf(scores[j]-mx);zsum+=scores[j];}
  zsum=sum(zsum,tmp);
  for(int j=d;j<selected;j+=T)scores[j]/=zsum;
  __syncthreads();
  for(int dd=d;dd<width;dd+=T) {
    float out=0;
    for(int j=0;j<selected;++j) {
      const auto* row=cache+size_t(indices[j])*stride;
      const auto* scales=reinterpret_cast<const float*>(row+2*width);
      out=fmaf(scores[j],e4m3(row[width+dd])*scales[(width+dd)/T],out);
    }
    mix[size_t(h)*width+dd]=out;
  }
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
#endif
}  // namespace
extern "C" int nc_launch(int ordinal,int opcode,const Call* p) {
  auto rc=RT(SetDevice)(ordinal);
  if(rc!=RT(Success))return int(rc);
  const auto a=*p;
  switch(static_cast<Op>(opcode)) {
    case Op::kEmbed: embed<<<blocks(a.n[0]*a.n[1]),T>>>(a);break;
    case Op::kWideRead: wide_read<<<blocks(int64_t(a.n[0])*(a.n[2]>0?a.n[2]:1)),T>>>(a);break;
    case Op::kWideWrite: wide_write<<<blocks(int64_t(a.n[0])*a.n[1]*(a.n[2]>0?a.n[2]:1)),T>>>(a);break;
    case Op::kNorm: norm<<<a.n[1],T>>>(a);break;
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
    case Op::kPrepackMxfp8: prepack_mxfp8<<<blocks(a.n[0]*a.n[1]),T>>>(a);break;
    case Op::kCastBf16: cast_bf16<<<blocks(a.n[0]),T>>>(a);break;
    case Op::kGemmScalar: {
      const int st=launch_gemm_scalar(a);
      if(st)return st;
      break;
    }
    case Op::kGemvScalar: gemv_scalar<<<a.n[0],T>>>(a);break;
    case Op::kRelu2: relu<<<blocks(a.n[0]),T>>>(a);break;
    case Op::kAdd: add<<<blocks(a.n[0]),T>>>(a);break;
    case Op::kConv: conv<<<blocks(a.n[0]),T>>>(a);break;
    case Op::kConvBatch: conv_batch<<<blocks(a.n[0]),T>>>(a);break;
    case Op::kGdp: gdp<<<dim3(a.n[1],a.n[3]),T>>>(a);break;
    case Op::kGdpChunk: gdp_chunk<<<dim3(a.n[1],a.n[3]),T>>>(a);break;
    case Op::kGatedRms: gated_rms<<<a.n[1],T>>>(a);break;
    case Op::kGatedRmsBatch: gated_rms_batch<<<dim3(a.n[1],a.n[2]),T>>>(a);break;
    case Op::kRoute: route<<<int(a.n[2]>0?a.n[2]:1),1>>>(a);break;
    case Op::kExpertUp: expert<false><<<dim3(a.n[0],a.n[2]),T>>>(a);break;
    case Op::kExpertDown: expert<true><<<dim3(a.n[0],a.n[2]),T>>>(a);break;
    case Op::kExpertReduce: expert_reduce<<<blocks(a.n[0]),T>>>(a);break;
    case Op::kQuantRound: quant_round<<<a.n[0]/a.n[1],a.n[1]>>>(a);break;
    case Op::kCacheWrite:
      cache_write<<<dim3(a.n[0]*a.n[1]/T,a.n[4]>0?a.n[4]:1),T>>>(a);break;
    case Op::kIndexScore: index_score<<<a.n[3],T>>>(a);break;
    case Op::kIndexScoreBatch: {
      const int max_len=int(a.n[5]+a.n[4]);
      const int warps=T/32;
      const int gx=std::min((max_len+warps-1)/warps,256);
      index_score_batch<<<dim3(gx>0?gx:1,a.n[4]),T>>>(a);break;
    }
    case Op::kTopKBatch: topk_batch<<<int(a.n[2]),256>>>(a);break;
    case Op::kAttentionBatch:
      attention_batch<<<dim3(a.n[2],a.n[3]),T>>>(a);break;
    case Op::kAttentionScore: attention_score<<<dim3(a.n[1],a.n[3]),T>>>(a);break;
    case Op::kSoftmax: softmax<<<a.n[1],T>>>(a);break;
    case Op::kAttentionValue: attention_value<<<a.n[3],T>>>(a);break;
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
extern "C" const char* nc_error(int status) {
  if(status<=-1000) return g_dense_error[0]?g_dense_error:"dense blas error";
  return status<0?"invalid operation":RT(GetErrorString)(static_cast<RT(Error_t)>(status));
}
