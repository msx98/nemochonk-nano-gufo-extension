// Compare optimized and scalar vision kernels on the same GPU.
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define RT(x) hip##x
#else
#include <cuda_runtime.h>
#define RT(x) cuda##x
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

static void Check(int rc) {if(rc) throw std::runtime_error("GPU error "+std::to_string(rc));}
template<typename T> struct Buf {
  T* p=nullptr; void* host=nullptr; size_t n;
  explicit Buf(size_t count):n(count) {
#if defined(__HIPCC__)
    if(std::getenv("NEMOCHONK_TEST_PINNED")) {
      Check(hipHostMalloc(&host,n*sizeof(T),hipHostMallocMapped|hipHostMallocNonCoherent));
      Check(hipHostGetDevicePointer(reinterpret_cast<void**>(&p),host,0));return;
    }
#endif
    Check(RT(Malloc)((void**)&p,n*sizeof(T)));
  }
  ~Buf() {
#if defined(__HIPCC__)
    if(host){(void)hipHostFree(host);return;}
#endif
    if(p)(void)RT(Free)(p);
  }
  void put(const std::vector<T>& x) {
    if(host)std::memcpy(host,x.data(),x.size()*sizeof(T));
    else Check(RT(Memcpy)(p,x.data(),x.size()*sizeof(T),RT(MemcpyHostToDevice)));
  }
  std::vector<T> get() {
    std::vector<T>x(n);Check(RT(Memcpy)(x.data(),p,n*sizeof(T),RT(MemcpyDeviceToHost)));return x;
  }
};
template<typename T> T sym(void* h,const char* s){auto p=dlsym(h,s);if(!p)throw std::runtime_error(s);return reinterpret_cast<T>(p);}
struct K {
  using G=int(*)(int,const void*,const void*,void*,int,int,int);
  using A=int(*)(int,const void*,const void*,const void*,void*,int,int,int);
  using C=int(*)(int,const void*,const void*,void*,void*,int,int);
  using B=int(*)(int,const void*,const void*,const void*,const void*,const void*,void*,int,int,int);
  void* h;
  G gemm;
  A attn;
  C pack;
  B attn_bf16;
  explicit K(const char* path):h(dlopen(path,RTLD_NOW|RTLD_LOCAL)),gemm(nullptr),attn(nullptr),pack(nullptr),attn_bf16(nullptr) {
    if(!h) throw std::runtime_error(dlerror());
    gemm=sym<G>(h,"nv_gemm");attn=sym<A>(h,"nv_attention");
    pack=reinterpret_cast<C>(dlsym(h,"nv_convert_kv_bf16"));
    attn_bf16=reinterpret_cast<B>(dlsym(h,"nv_attention_bf16_kv"));
  }
};
std::mt19937 rng(13);
std::vector<float> data(size_t n,float scale) {
  std::uniform_real_distribution<float> dist(-scale,scale);
  std::vector<float> a(n);for(auto& f:a)f=dist(rng);return a;
}
uint16_t bf(float f){uint32_t u;memcpy(&u,&f,4);u+=0x7fff+((u>>16)&1);return u>>16;}
template<class F> double time(F f){
  auto t=std::chrono::steady_clock::now();Check(f());Check(RT(DeviceSynchronize)());
  return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
}
void compare(std::vector<float> a,std::vector<float> b) {
  double err=0,power=0,mx=0;
  for(size_t i=0;i<a.size();++i) {
    if(!std::isfinite(a[i])||!std::isfinite(b[i]))throw std::runtime_error("nonfinite");
    const double d=a[i]-b[i];err+=d*d;power+=double(b[i])*b[i];mx=std::max(mx,std::abs(d));
  }
  double rel=std::sqrt(err/std::max(power,1e-30));
  std::cout<<" relative_rmse="<<rel<<" max_abs="<<mx<<std::flush;
  if(rel>0.025)throw std::runtime_error("numerical regression");
}
void gemm(K& opt,K& ref,int m,int n,int k) {
  Buf<float> a(size_t(m)*k),c(size_t(m)*n);Buf<uint16_t>w(size_t(n)*k);
  a.put(data(a.n,1.f));auto wf=data(w.n,1.f/std::sqrt(float(k)));std::vector<uint16_t> wb(w.n);
  std::transform(wf.begin(),wf.end(),wb.begin(),bf);w.put(wb);
  auto run=[&](K& z){return z.gemm(0,a.p,w.p,c.p,m,n,k);};
  setenv("NEMOCHONK_VISION_REFERENCE","1",1);
  double old=time([&]{return run(ref);});auto baseline=c.get();
  unsetenv("NEMOCHONK_VISION_REFERENCE");
  double now=time([&]{return run(opt);});auto actual=c.get();
  std::cout<<"gemm "<<m<<"x"<<n<<"x"<<k<<" old_ms="<<old<<" new_ms="<<now<<" speedup="<<old/now;
  compare(actual,baseline);std::cout<<std::endl;
}
void attention(K& opt,K& ref,int tokens,int heads,float scale,bool reference=true) {
  const size_t n=size_t(tokens)*heads*128;
  Buf<float> q(n),k(n),v(n),out(n);
  const size_t padded_n=size_t((tokens+63)/64*64)*heads*128;
  Buf<uint16_t> kb(padded_n),vb(padded_n);
  q.put(data(n,scale));k.put(data(n,scale));v.put(data(n,1.f));
  auto run=[&](K& z){return z.attn(0,q.p,k.p,v.p,out.p,tokens,heads,128);};
  double old=0;std::vector<float> baseline;
  if(reference){old=time([&]{return run(ref);});baseline=out.get();}
  const bool packed=opt.pack&&opt.attn_bf16;
  double pack_ms=0;
  if(packed)pack_ms=time([&]{return opt.pack(0,k.p,v.p,kb.p,vb.p,int(n),int(padded_n));});
  double attn_ms=time([&]{
    if(packed)return opt.attn_bf16(0,q.p,k.p,v.p,kb.p,vb.p,out.p,tokens,heads,128);
    return run(opt);
  });
  double now=pack_ms+attn_ms;
  std::cout<<"attention tokens="<<tokens<<" heads="<<heads<<" scale="<<scale<<" old_ms="<<old<<" new_ms="<<now<<" pack_ms="<<pack_ms<<" attn_ms="<<attn_ms;
  if(reference){std::cout<<" speedup="<<old/now;compare(out.get(),baseline);}else {
    auto res=out.get();for(float x:res)if(!std::isfinite(x))throw std::runtime_error("nonfinite full attention");
  }
  std::cout<<std::endl;
}
int main(int argc,char** argv){
  if(argc!=3&&argc!=4){std::cerr<<"usage: vision-kernel-test optimized.so reference.so [full|full-reference]\n";return 2;}
  try {
    Check(RT(SetDevice)(0));K opt(argv[1]),ref(argv[2]);
    gemm(opt,ref,67,79,588);
    gemm(opt,ref,1024,2048,2048);
    attention(opt,ref,37,2,1.f);
    attention(opt,ref,129,2,3.f);
    attention(opt,ref,1024,16,1.f);
    if(argc==4)attention(opt,ref,12100,16,1.f,std::string(argv[3])=="full-reference");
  } catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<std::endl;return 1;}
}

