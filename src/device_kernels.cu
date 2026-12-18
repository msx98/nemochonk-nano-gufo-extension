// The same kernels are compiled with hipcc and nvcc. Baseline decode, no
// architecture-specific WMMA assumptions. All tensors in p[] are device pointers.
#include "device_kernels.hpp"

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hipcub/hipcub.hpp>
namespace radix = hipcub;
#define RT(x) hip##x
#define RT_FUNC_ATTR hipFuncSetAttribute
#define RT_FUNC_MAX_DYN hipFuncAttributeMaxDynamicSharedMemorySize
#else
#include <cuda_runtime.h>
#include <cub/cub.cuh>
namespace radix = cub;
#define RT(x) cuda##x
#define RT_FUNC_ATTR cudaFuncSetAttribute
#define RT_FUNC_MAX_DYN cudaFuncAttributeMaxDynamicSharedMemorySize
#endif

#include <cmath>
#include <cstdint>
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
__global__ void gemv(Call a) {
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
__global__ void gemm(Call a) {
  // One block per output row; cache the dequantized weight row in shared
  // memory once, then loop over the batch tokens with GEMV-equivalent order.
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
  const auto* source=P<float>(a,g/(part_width/T))+(g%(part_width/T))*T;
  auto* row=P<uint8_t>(a,2)+size_t(a.n[3])*row_bytes;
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
int blocks(int64_t n) {return int((n+T-1)/T);}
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
    case Op::kGemv: gemv<<<a.n[0],T>>>(a);break;
    case Op::kGemm: {
      const int shared=int((a.n[1]+T)*sizeof(float));
      if(shared>48*1024) {
        const void* func=reinterpret_cast<const void*>(gemm);
        const auto st=RT_FUNC_ATTR(func,RT_FUNC_MAX_DYN,shared);
        if(st!=RT(Success))return int(st);
      }
      gemm<<<a.n[0],T,shared>>>(a);
      break;
    }
    case Op::kRelu2: relu<<<blocks(a.n[0]),T>>>(a);break;
    case Op::kAdd: add<<<blocks(a.n[0]),T>>>(a);break;
    case Op::kConv: conv<<<blocks(a.n[0]),T>>>(a);break;
    case Op::kGdp: gdp<<<dim3(a.n[1],a.n[3]),T>>>(a);break;
    case Op::kGatedRms: gated_rms<<<a.n[1],T>>>(a);break;
    case Op::kRoute: route<<<int(a.n[2]>0?a.n[2]:1),1>>>(a);break;
    case Op::kExpertUp: expert<false><<<dim3(a.n[0],a.n[2]),T>>>(a);break;
    case Op::kExpertDown: expert<true><<<dim3(a.n[0],a.n[2]),T>>>(a);break;
    case Op::kExpertReduce: expert_reduce<<<blocks(a.n[0]),T>>>(a);break;
    case Op::kQuantRound: quant_round<<<a.n[0]/a.n[1],a.n[1]>>>(a);break;
    case Op::kCacheWrite: cache_write<<<a.n[0]*a.n[1]/T,T>>>(a);break;
    case Op::kIndexScore: index_score<<<a.n[3],T>>>(a);break;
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
extern "C" const char* nc_error(int status) {
  return status<0?"invalid operation":RT(GetErrorString)(static_cast<RT(Error_t)>(status));
}
