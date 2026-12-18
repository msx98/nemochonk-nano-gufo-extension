#include "forward.hpp"
#include "device_kernels.hpp"
#include "mtp.hpp"

#include <gufo/ext/platform/library.hpp>
#include <algorithm>
#include <array>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace nemochonk {
namespace {
using gpu::Call;
using gpu::Op;
using Dtype = gufo::safetensors::Dtype;
[[noreturn]] void Fail(std::string message) { throw std::runtime_error("NemoChonk forward: " + message); }
void Require(bool condition, std::string message) { if(!condition) Fail(std::move(message)); }
std::size_t DeviceIndex(Device d) { return d == Device::kRocm ? 0 : 1; }
std::string Prefix(std::size_t layer) { return "layers." + std::to_string(layer) + "."; }
constexpr std::size_t kIndexRow = 132, kKvRow = 528;
float* FloatAt(void* p, std::size_t i) { return static_cast<float*>(p) + i; }
int* IntAt(void* p, std::size_t i) { return static_cast<int*>(p) + i; }
struct Buffer {
  std::shared_ptr<void> owner;
  std::size_t size{};
  void* ptr() const { return owner.get(); }
  void* offset(std::size_t n) const {
    Require(n <= size, "buffer offset out of range");
    return reinterpret_cast<void*>(reinterpret_cast<std::uintptr_t>(ptr()) + n);
  }
};
class Gpu {
 public:
  Gpu(Device device, int ordinal, const std::filesystem::path& path, RocmPlacement rocm)
      : library_(path.string()), ordinal_(ordinal),
        allocator_(device == Device::kRocm ? MakeRocmAllocator(ordinal, rocm)
                                           : MakeCudaAllocator(ordinal)) {}
  Buffer Alloc(std::size_t bytes) const {
    Require(bytes > 0, "zero allocation");
    auto p = allocator_.allocate(bytes);
    Require(bool(p), "device allocation failed");
    return {std::move(p), bytes};
  }
  void UploadAt(const Buffer& b, std::size_t offset,
                std::span<const std::uint8_t> bytes) const {
    Require(offset <= b.size && bytes.size() <= b.size - offset,
            "upload exceeds buffer");
    allocator_.upload(b.ptr(), offset, bytes);
  }
  void Upload(const Buffer& b, std::span<const std::uint8_t> bytes) const {
    UploadAt(b, 0, bytes);
  }
  void Download(const Buffer& b, std::span<std::uint8_t> bytes) const {
    Require(bytes.size() <= b.size, "download exceeds buffer");
    Check(download_(ordinal_,bytes.data(),b.ptr(),bytes.size()));
  }
  void Zero(const Buffer& b) const { Check(zero_(ordinal_,b.ptr(),b.size)); }
  void Sync() const { Check(sync_(ordinal_)); }
  void Run(Op op,std::initializer_list<void*> pointers,
           std::initializer_list<std::int64_t> dims = {},
           std::initializer_list<float> scalars = {}) const {
    Require(pointers.size()<=12 && dims.size()<=8 && scalars.size()<=4, "invalid kernel call");
    Call c{};
    std::ranges::copy(pointers,c.p);
    std::ranges::copy(dims,c.n);
    std::ranges::copy(scalars,c.f);
    Check(launch_(ordinal_,int(op),&c));
  }
  std::size_t SortBytes(std::size_t len) const {
    std::size_t n=0;
    Check(sort_bytes_(ordinal_,int(len),&n));
    return n;
  }
  void Sort(std::size_t len,const Buffer& work,const Buffer& scores,const Buffer& sorted,
            const Buffer& ids,const Buffer& result) const {
    Check(sort_(ordinal_,int(len),work.ptr(),work.size,
                static_cast<const float*>(scores.ptr()),static_cast<float*>(sorted.ptr()),
                static_cast<const int*>(ids.ptr()),static_cast<int*>(result.ptr())));
  }
  const DeviceAllocator& allocator() const { return allocator_; }
 private:
  template<class T> T Symbol(const char* name) {
    return reinterpret_cast<T>(library_.Symbol(name));
  }
  void Check(int status) const {
    if(status)Fail(error_(status));
  }
  gufo::platform::Library library_;
  int ordinal_;
  DeviceAllocator allocator_;
  gpu::Launch launch_ = Symbol<gpu::Launch>("nc_launch");
  gpu::Sync sync_ = Symbol<gpu::Sync>("nc_sync");
  gpu::Transfer download_ = Symbol<gpu::Transfer>("nc_download");
  gpu::Zero zero_ = Symbol<gpu::Zero>("nc_zero");
  gpu::SortBytes sort_bytes_ = Symbol<gpu::SortBytes>("nc_sort_bytes");
  gpu::Sort sort_ = Symbol<gpu::Sort>("nc_sort");
  gpu::Error error_ = Symbol<gpu::Error>("nc_error");
};
std::span<const std::uint8_t> Bytes(const void* p,std::size_t n) {
  return {static_cast<const std::uint8_t*>(p),n};
}
std::span<std::uint8_t> MutableBytes(void* p,std::size_t n) {
  return {static_cast<std::uint8_t*>(p),n};
}
struct Layer {
  Block block;
  std::string p,f;
  Device device;
  Buffer experts;
};
struct LayerState {
  Buffer history_q,history_k,history_v,gdp,kv,index;
};
struct Scratch {
  Buffer residual, x, shortcut, quant, q, k, v, gate, decay, beta, mix,
    update, hidden, latent, route_logits, route_ids, route_weights,
    expert_result, routed, ik, iq, iw, scores, sorted, ids, sorted_ids,
    attn_scores, sort_work, logits;
  Scratch(const Gpu& g,const Config& c,std::size_t context,bool sparse,bool output) {
    auto floatbuf=[&](std::size_t n){return g.Alloc(n*sizeof(float));};
    const auto B=kPrefillChunkTokens;
    const auto qdim=c.gdp_qk_heads*c.gdp_qk_dim;
    const auto vdim=c.gdp_v_heads*c.gdp_v_dim;
    const auto attn_q=c.heads*c.head_dim;
    residual=floatbuf(B*c.dim*c.residuals);
    x=floatbuf(B*c.dim);shortcut=floatbuf(B*c.dim);
    quant=floatbuf(std::max({B*c.dense_dim,B*c.dim,B*c.expert_dim,
        c.expert_dim*c.active_experts}));
    q=floatbuf(B*std::max(qdim,attn_q));
    k=floatbuf(B*std::max(qdim*c.householder,c.kv_heads*c.head_dim));
    v=floatbuf(B*std::max(vdim*c.householder,c.kv_heads*c.head_dim));
    gate=floatbuf(B*vdim);decay=floatbuf(B*c.gdp_v_heads);
    beta=floatbuf(B*c.gdp_v_heads*c.householder);
    mix=floatbuf(B*std::max(vdim,attn_q));
    update=floatbuf(B*c.dim);
    hidden=floatbuf(std::max({B*c.dense_dim,B*c.expert_dim,
        c.expert_dim*c.active_experts}));
    latent=floatbuf(B*c.latent);route_logits=floatbuf(B*c.experts);
    route_ids=g.Alloc(B*c.active_experts*sizeof(int));
    route_weights=floatbuf(B*c.active_experts);
    expert_result=floatbuf(c.active_experts*c.latent);routed=floatbuf(B*c.dim);
    if(sparse) {
      ik=floatbuf(B*std::max(c.dim,c.index_dim));
      iq=floatbuf(B*c.index_heads*c.index_dim);
      iw=floatbuf(B*c.index_heads);
      scores=floatbuf(context);sorted=floatbuf(context);
      ids=g.Alloc(context*sizeof(int));sorted_ids=g.Alloc(context*sizeof(int));
      attn_scores=floatbuf(c.heads*c.topk);
      if(context>c.topk) sort_work=g.Alloc(std::max<std::size_t>(1,g.SortBytes(context)));
    }
    if(output) logits=floatbuf(c.vocab);
  }
  std::uint64_t Bytes() const {
    std::uint64_t total=0;
    for(auto* b:{&residual,&x,&shortcut,&quant,&q,&k,&v,&gate,&decay,&beta,&mix,
        &update,&hidden,&latent,&route_logits,&route_ids,&route_weights,&expert_result,
        &routed,&ik,&iq,&iw,&scores,&sorted,&ids,&sorted_ids,&attn_scores,&sort_work,&logits})
      total+=b->size;
    return total;
  }
};
}  // namespace

struct ForwardModel::Impl {
  ForwardOptions options;
  Config c;
  PlacementPlan plan;
  // Library/runtime owners outlive every weight arena and pointer table.
  std::array<std::unique_ptr<Gpu>,2> gpu;
  std::unique_ptr<ResidentWeights> weights;
  // Declared after weights so the MTP model sharing resident tensors is
  // destroyed before its weight arenas and pointer tables.
  std::shared_ptr<MtpModel> mtp;
  std::vector<Layer> layers;
  Device input{}, output{};
  mutable std::mutex mutex;

  explicit Impl(const ForwardOptions& opt) : options(opt) {
    // Checkpoint file handles live only inside this constructor. Inference
    // has no reference to the checkpoint, even if the shards are deleted.
    const bool trace = std::getenv("NEMOCHONK_TRACE") != nullptr;
    if (trace) {
      std::fprintf(stderr, "NemoChonk forward: opening checkpoint\n");
      std::fflush(stderr);
    }
    Checkpoint checkpoint(opt.checkpoint);
    c=checkpoint.config();
    Require(opt.context>0 && opt.context<=c.context, "invalid context capacity");
    plan=PlanResident(checkpoint,opt.weights);
    if (trace) {
      std::fprintf(stderr, "NemoChonk forward: planning complete blocks=%zu ROCm=%llu MiB CUDA=%llu MiB\n",
                   c.blocks.size(), static_cast<unsigned long long>(plan.rocm_bytes >> 20),
                   static_cast<unsigned long long>(plan.cuda_bytes >> 20));
      std::fflush(stderr);
    }
    if(plan.rocm_bytes)gpu[0]=std::make_unique<Gpu>(Device::kRocm,opt.rocm_device,
        opt.kernel_directory/"libnemochonk_hip.so",opt.rocm_placement);
    if(plan.cuda_bytes)gpu[1]=std::make_unique<Gpu>(Device::kCuda,opt.cuda_device,
        opt.kernel_directory/"libnemochonk_cuda.so",opt.rocm_placement);
    if (trace) {
      std::fprintf(stderr, "NemoChonk forward: kernel libraries loaded\n");
      std::fflush(stderr);
    }
    static const DeviceAllocator empty{};
    weights=std::make_unique<ResidentWeights>(checkpoint,plan,
        gpu[0]?gpu[0]->allocator():empty,gpu[1]?gpu[1]->allocator():empty);
    if (trace) {
      std::fprintf(stderr, "NemoChonk forward: resident weights ready\n");
      std::fflush(stderr);
    }
    if(opt.weights.mtp) {
      const auto* embedding=weights->Find("tok_embeddings.weight");
      const auto* lm_head=weights->Find("output.weight");
      Require(embedding!=nullptr&&lm_head!=nullptr,
              "MTP shared embedding/output tensors are missing");
      MtpOptions mtp_options;
      mtp_options.kernel_directory=opt.kernel_directory;
      mtp_options.context=opt.context;
      mtp_options.rocm_device=opt.rocm_device;
      mtp_options.cuda_device=opt.cuda_device;
      mtp_options.rocm_placement=opt.rocm_placement;
      mtp_options.mxfp8_rounding=opt.mxfp8_rounding;
      mtp=MtpModel::Open(c,*weights,{embedding,lm_head},mtp_options);
      if (trace) {
        std::fprintf(stderr, "NemoChonk forward: MTP model opened depth=%zu device=%s\n",
                     mtp->depth(), mtp->device()==Device::kCuda?"CUDA":"ROCm");
        std::fflush(stderr);
      }
    }
    input=weights->At("tok_embeddings.weight").device;
    output=weights->At("output.weight").device;
    for(auto block:c.blocks) {
      Layer l{block,Prefix(block.mixer_index),Prefix(block.FfnWeightIndex()),
          weights->At(Prefix(block.mixer_index)+"attention.wq.weight").device,{}};
      if(block.ffn==Ffn::kMoe) {
        std::vector<gpu::ExpertPtrs> table;
        table.reserve(c.experts);
        for(std::size_t e=0;e<c.experts;++e) {
          const auto p=l.f+"experts."+std::to_string(e)+".";
          table.push_back({static_cast<const uint8_t*>(W(p+"w1.weight",l.device)),
              static_cast<const uint8_t*>(W(p+"w1.weight_scale",l.device)),
              static_cast<const uint8_t*>(W(p+"w2.weight",l.device)),
              static_cast<const uint8_t*>(W(p+"w2.weight_scale",l.device))});
        }
        l.experts=GpuFor(l.device).Alloc(table.size()*sizeof(gpu::ExpertPtrs));
        GpuFor(l.device).Upload(l.experts,Bytes(table.data(),l.experts.size));
      }
      layers.push_back(std::move(l));
    }
  }
  const Gpu& GpuFor(Device d) const {
    auto* p=gpu[DeviceIndex(d)].get();Require(p!=nullptr,"device not present");return *p;
  }
  void* W(const std::string& name,Device d) const {
    const auto& t=weights->At(name);
    Require(t.device==d,"cross-device tensor: "+name);
    return t.ptr;
  }
  bool Sparse(Device d) const {
    return std::ranges::any_of(layers,[&](const Layer& l){return l.device==d&&l.block.mixer==Mixer::kSparseMqa;});
  }
  void Quant(const Gpu& g,void* x,void* out,std::size_t count,int group=32,float floor=0.f) const {
    g.Run(Op::kQuantRound,{x,out},{std::int64_t(count),group},{floor});
  }
  void Gemv(Device d,Scratch& s,const std::string& matrix,void* x,void* out) const {
    const auto& t=weights->At(matrix+".weight");
    Require(t.device==d&&t.type==Dtype::kBF16&&t.shape.size()==2,"invalid matrix: "+matrix);
    const auto* scales=weights->Find(matrix+".qscale_weight");
    void* quant=nullptr;
    if(scales&&options.mxfp8_rounding) {
      Require(scales->device==d&&scales->type==Dtype::kF32&&
              t.shape[1]%32==0&&scales->shape.size()==2&&scales->shape[0]==t.shape[0]&&
              scales->shape[1]==t.shape[1]/32,"invalid scale: "+matrix);
      Quant(GpuFor(d),x,s.quant.ptr(),t.shape[1]); x=s.quant.ptr();quant=scales->ptr;
    }
    GpuFor(d).Run(Op::kGemv,{t.ptr,x,out,quant},{std::int64_t(t.shape[0]),std::int64_t(t.shape[1])});
  }
  void Gemm(Device d,Scratch& s,const std::string& matrix,void* x,void* out,
            std::size_t batch) const {
    const auto& t=weights->At(matrix+".weight");
    Require(t.device==d&&t.type==Dtype::kBF16&&t.shape.size()==2,"invalid matrix: "+matrix);
    const auto cols=t.shape[1];
    const auto* scales=weights->Find(matrix+".qscale_weight");
    void* quant=nullptr;
    if(scales&&options.mxfp8_rounding) {
      Require(scales->device==d&&scales->type==Dtype::kF32&&
              cols%32==0&&scales->shape.size()==2&&scales->shape[0]==t.shape[0]&&
              scales->shape[1]==cols/32,"invalid scale: "+matrix);
      Require(batch*cols<=s.quant.size/sizeof(float),"batch quant scratch overflow");
      Quant(GpuFor(d),x,s.quant.ptr(),batch*cols);x=s.quant.ptr();quant=scales->ptr;
    }
    GpuFor(d).Run(Op::kGemm,{t.ptr,x,out,quant},
        {std::int64_t(t.shape[0]),std::int64_t(cols),std::int64_t(batch)});
  }
  void Norm(Device d,void* x,void* y,std::size_t width,const std::string& p,
            bool layer_norm=false,float eps=0.f,std::size_t groups=1) const {
    auto* weight=W(p+".weight",d);
    auto* bias=layer_norm?W(p+".bias",d):nullptr;
    GpuFor(d).Run(Op::kNorm,{x,y,weight,bias},
        {std::int64_t(width),std::int64_t(groups),layer_norm?1:0,groups>1?1:0},
        {eps?eps:float(c.norm_eps)});
  }
  void ReadBatch(Device d,Scratch& s,const std::string& reader,const std::string& norm,
                 void* out,std::size_t batch) const {
    GpuFor(d).Run(Op::kWideRead,{s.residual.ptr(),W(reader,d),out},
        {std::int64_t(c.dim),std::int64_t(c.residuals),std::int64_t(batch)});
    Norm(d,out,out,c.dim,norm,false,0.f,batch);
  }
  void Read(Device d,Scratch& s,const std::string& reader,const std::string& norm,void* out) const {
    ReadBatch(d,s,reader,norm,out,1);
  }
  void WriteBatch(Device d,Scratch& s,const std::string& connection,std::size_t batch) const {
    GpuFor(d).Run(Op::kWideWrite,{s.residual.ptr(),s.update.ptr(),
        W(connection+".writer.write_logit",d),W(connection+".writer.discount.retention_logit",d)},
        {std::int64_t(c.dim),std::int64_t(c.residuals),std::int64_t(batch)},{.1f});
  }
  void Write(Device d,Scratch& s,const std::string& connection) const {
    WriteBatch(d,s,connection,1);
  }
  void Gdp(const Layer& l,LayerState& state,Scratch& s) const {
    const auto d=l.device;const auto& g=GpuFor(d);const auto a=l.p+"attention.";
    const auto q=c.gdp_qk_heads*c.gdp_qk_dim,v=c.gdp_v_heads*c.gdp_v_dim,h=c.householder;
    Gemv(d,s,a+"wq",s.x.ptr(),s.q.ptr());
    Gemv(d,s,a+"wk",s.x.ptr(),s.k.ptr());
    Gemv(d,s,a+"wv",s.x.ptr(),s.v.ptr());
    Gemv(d,s,a+"wo_gate",s.x.ptr(),s.gate.ptr());
    Gemv(d,s,a+"w_decay",s.x.ptr(),s.decay.ptr());
    Gemv(d,s,a+"w_beta",s.x.ptr(),s.beta.ptr());
    g.Run(Op::kConv,{s.q.ptr(),W(a+"q_conv1d.weight",d),state.history_q.ptr()},
          {std::int64_t(q),std::int64_t(c.conv)});
    g.Run(Op::kConv,{s.k.ptr(),W(a+"k_conv1d.weight",d),state.history_k.ptr()},
          {std::int64_t(q*h),std::int64_t(c.conv)});
    g.Run(Op::kConv,{s.v.ptr(),W(a+"v_conv1d.weight",d),state.history_v.ptr()},
          {std::int64_t(v*h),std::int64_t(c.conv)});
    g.Run(Op::kNorm,{s.q.ptr(),s.q.ptr()},{std::int64_t(c.gdp_qk_dim),std::int64_t(c.gdp_qk_heads),2},{1e-6f});
    g.Run(Op::kNorm,{s.k.ptr(),s.k.ptr()},{std::int64_t(c.gdp_qk_dim),std::int64_t(c.gdp_qk_heads*h),2},{1e-6f});
    g.Run(Op::kGdp,{s.q.ptr(),s.k.ptr(),s.v.ptr(),s.beta.ptr(),s.decay.ptr(),
        s.mix.ptr(),state.gdp.ptr(),W(a+"decay.A_log",d),W(a+"decay.dt_bias",d)},
        {std::int64_t(c.gdp_qk_dim),std::int64_t(c.gdp_v_dim),std::int64_t(h),std::int64_t(c.gdp_v_heads)});
    g.Run(Op::kGatedRms,{s.mix.ptr(),s.gate.ptr(),W(a+"o_norm.weight",d)},
        {std::int64_t(c.gdp_v_dim),std::int64_t(c.gdp_v_heads)},{float(c.norm_eps)});
    Gemv(d,s,a+"wo",s.mix.ptr(),s.update.ptr());
  }
  void SparseMqa(const Layer& l,LayerState& state,Scratch& s,std::size_t position) const {
    const auto d=l.device;const auto& g=GpuFor(d);const auto a=l.p+"attention.";
    const auto ix=a+"indexer.";
    const auto len=position+1, selected=std::min(len,c.topk);
    Gemv(d,s,a+"wq",s.x.ptr(),s.q.ptr());
    Gemv(d,s,a+"wk",s.x.ptr(),s.k.ptr());
    Gemv(d,s,a+"wv",s.x.ptr(),s.v.ptr());
    g.Run(Op::kCacheWrite,{s.k.ptr(),s.v.ptr(),state.kv.ptr()},
        {std::int64_t(c.head_dim),2,kKvRow,std::int64_t(position)});
    // Indexer's Q has its own LayerNorm; K and head weights read the
    // original RMS-normalized mixer input, not the Q-normalized input.
    Norm(d,s.x.ptr(),s.ik.ptr(),c.dim,ix+"q_input_norm",true,1e-6f);
    Gemv(d,s,ix+"wq_b",s.ik.ptr(),s.iq.ptr());
    Gemv(d,s,ix+"wk",s.x.ptr(),s.ik.ptr());
    Gemv(d,s,ix+"weights_proj",s.x.ptr(),s.iw.ptr());
    Norm(d,s.ik.ptr(),s.ik.ptr(),c.index_dim,ix+"k_norm",true,1e-6f);
    Quant(g,s.iq.ptr(),s.iq.ptr(),c.index_heads*c.index_dim,128,1e-10f);
    g.Run(Op::kCacheWrite,{s.ik.ptr(),nullptr,state.index.ptr()},
        {std::int64_t(c.index_dim),1,kIndexRow,std::int64_t(position)},{1e-10f});
    g.Run(Op::kIndexScore,{s.iq.ptr(),s.iw.ptr(),state.index.ptr(),s.scores.ptr(),s.ids.ptr()},
        {std::int64_t(c.index_heads),std::int64_t(c.index_dim),kIndexRow,std::int64_t(len)});
    const Buffer* indices=&s.ids;
    if(len>c.topk) {
      g.Sort(len,s.sort_work,s.scores,s.sorted,s.ids,s.sorted_ids);indices=&s.sorted_ids;
    }
    g.Run(Op::kAttentionScore,{s.q.ptr(),state.kv.ptr(),indices->ptr(),s.attn_scores.ptr()},
        {std::int64_t(c.head_dim),std::int64_t(selected),kKvRow,std::int64_t(c.heads)});
    g.Run(Op::kSoftmax,{s.attn_scores.ptr()},{std::int64_t(selected),std::int64_t(c.heads)});
    g.Run(Op::kAttentionValue,{s.attn_scores.ptr(),state.kv.ptr(),indices->ptr(),s.mix.ptr()},
        {std::int64_t(c.head_dim),std::int64_t(selected),kKvRow,std::int64_t(c.heads)});
    Gemv(d,s,a+"wo",s.mix.ptr(),s.update.ptr());
  }
  void Dense(const Layer& l,Scratch& s,const std::string& p,std::size_t width) const {
    Gemv(l.device,s,p+"w1",s.x.ptr(),s.hidden.ptr());
    GpuFor(l.device).Run(Op::kRelu2,{s.hidden.ptr()},{std::int64_t(width)},{float(c.relu_clamp)});
    Gemv(l.device,s,p+"w2",s.hidden.ptr(),s.update.ptr());
  }
  void Moe(const Layer& l,Scratch& s) const {
    const auto d=l.device;const auto& g=GpuFor(d);const auto& p=l.f;
    Gemv(d,s,p+"gate",s.shortcut.ptr(),s.route_logits.ptr());
    g.Run(Op::kRoute,{s.route_logits.ptr(),W(p+"router_biases",d),
        s.route_ids.ptr(),s.route_weights.ptr()},
        {std::int64_t(c.experts),std::int64_t(c.active_experts),1},{float(c.routed_scale)});
    Gemv(d,s,p+"routed_expert_down_proj",s.shortcut.ptr(),s.latent.ptr());
    auto* latent=s.latent.ptr();
    if(options.mxfp8_rounding){Quant(g,latent,s.quant.ptr(),c.latent);latent=s.quant.ptr();}
    g.Run(Op::kExpertUp,{l.experts.ptr(),s.route_ids.ptr(),latent,s.hidden.ptr()},
        {std::int64_t(c.expert_dim),std::int64_t(c.latent),std::int64_t(c.active_experts)},{float(c.relu_clamp)});
    if(options.mxfp8_rounding)Quant(g,s.hidden.ptr(),s.hidden.ptr(),c.expert_dim*c.active_experts);
    g.Run(Op::kExpertDown,{l.experts.ptr(),s.route_ids.ptr(),s.hidden.ptr(),s.expert_result.ptr()},
        {std::int64_t(c.latent),std::int64_t(c.expert_dim),std::int64_t(c.active_experts)});
    g.Run(Op::kExpertReduce,{s.expert_result.ptr(),s.route_weights.ptr(),s.latent.ptr()},
        {std::int64_t(c.latent),std::int64_t(c.active_experts)});
    Norm(d,s.latent.ptr(),s.latent.ptr(),c.latent,p+"routed_expert_norm");
    Gemv(d,s,p+"routed_expert_up_proj",s.latent.ptr(),s.routed.ptr());
    Dense(l,s,p+"shared_experts.",c.expert_dim);
    g.Run(Op::kAdd,{s.update.ptr(),s.routed.ptr()},{std::int64_t(c.dim)});
  }
  void StepLayer(const Layer& l,LayerState& state,Scratch& s,std::size_t pos) const {
    // Routed expert shortcut is from the pre-attention residual.
    if(l.block.ffn==Ffn::kMoe)
      Read(l.device,s,l.f+"shortcut_moe_reader.read_logit",l.f+"shortcut_moe_pre_norm",s.shortcut.ptr());
    Read(l.device,s,l.p+"attention_connection.reader.read_logit",l.p+"attention_norm",s.x.ptr());
    if(l.block.mixer==Mixer::kGdp)Gdp(l,state,s);else SparseMqa(l,state,s,pos);
    Write(l.device,s,l.p+"attention_connection");
    if(l.block.ffn==Ffn::kNone)return;
    Read(l.device,s,l.f+"ffn_connection.reader.read_logit",l.f+"ffn_norm",s.x.ptr());
    if(l.block.ffn==Ffn::kDense)Dense(l,s,l.f+"ffn.ffn.",c.dense_dim);else Moe(l,s);
    Write(l.device,s,l.f+"ffn_connection");
  }
  void GdpBatch(const Layer& l,LayerState& state,Scratch& s,std::size_t B) const {
    const auto d=l.device;const auto& g=GpuFor(d);const auto a=l.p+"attention.";
    const auto q=c.gdp_qk_heads*c.gdp_qk_dim,v=c.gdp_v_heads*c.gdp_v_dim,h=c.householder;
    Gemm(d,s,a+"wq",s.x.ptr(),s.q.ptr(),B);
    Gemm(d,s,a+"wk",s.x.ptr(),s.k.ptr(),B);
    Gemm(d,s,a+"wv",s.x.ptr(),s.v.ptr(),B);
    Gemm(d,s,a+"wo_gate",s.x.ptr(),s.gate.ptr(),B);
    Gemm(d,s,a+"w_decay",s.x.ptr(),s.decay.ptr(),B);
    Gemm(d,s,a+"w_beta",s.x.ptr(),s.beta.ptr(),B);
    for(std::size_t t=0;t<B;++t) {
      auto* qp=FloatAt(s.q.ptr(),t*q);
      auto* kp=FloatAt(s.k.ptr(),t*q*h);
      auto* vp=FloatAt(s.v.ptr(),t*v*h);
      auto* gp=FloatAt(s.gate.ptr(),t*v);
      auto* dp=FloatAt(s.decay.ptr(),t*c.gdp_v_heads);
      auto* bp=FloatAt(s.beta.ptr(),t*c.gdp_v_heads*h);
      auto* mp=FloatAt(s.mix.ptr(),t*v);
      g.Run(Op::kConv,{qp,W(a+"q_conv1d.weight",d),state.history_q.ptr()},
          {std::int64_t(q),std::int64_t(c.conv)});
      g.Run(Op::kConv,{kp,W(a+"k_conv1d.weight",d),state.history_k.ptr()},
          {std::int64_t(q*h),std::int64_t(c.conv)});
      g.Run(Op::kConv,{vp,W(a+"v_conv1d.weight",d),state.history_v.ptr()},
          {std::int64_t(v*h),std::int64_t(c.conv)});
      g.Run(Op::kNorm,{qp,qp},{std::int64_t(c.gdp_qk_dim),std::int64_t(c.gdp_qk_heads),2},{1e-6f});
      g.Run(Op::kNorm,{kp,kp},{std::int64_t(c.gdp_qk_dim),std::int64_t(c.gdp_qk_heads*h),2},{1e-6f});
      g.Run(Op::kGdp,{qp,kp,vp,bp,dp,mp,state.gdp.ptr(),
          W(a+"decay.A_log",d),W(a+"decay.dt_bias",d)},
          {std::int64_t(c.gdp_qk_dim),std::int64_t(c.gdp_v_dim),std::int64_t(h),
           std::int64_t(c.gdp_v_heads)});
      g.Run(Op::kGatedRms,{mp,gp,W(a+"o_norm.weight",d)},
          {std::int64_t(c.gdp_v_dim),std::int64_t(c.gdp_v_heads)},{float(c.norm_eps)});
    }
    Gemm(d,s,a+"wo",s.mix.ptr(),s.update.ptr(),B);
  }
  void SparseMqaBatch(const Layer& l,LayerState& state,Scratch& s,
                      std::size_t pos,std::size_t B) const {
    const auto d=l.device;const auto& g=GpuFor(d);const auto a=l.p+"attention.";
    const auto ix=a+"indexer.";
    const auto attn_q=c.heads*c.head_dim;
    const auto kv=c.kv_heads*c.head_dim;
    Gemm(d,s,a+"wq",s.x.ptr(),s.q.ptr(),B);
    Gemm(d,s,a+"wk",s.x.ptr(),s.k.ptr(),B);
    Gemm(d,s,a+"wv",s.x.ptr(),s.v.ptr(),B);
    Norm(d,s.x.ptr(),s.ik.ptr(),c.dim,ix+"q_input_norm",true,1e-6f,B);
    Gemm(d,s,ix+"wq_b",s.ik.ptr(),s.iq.ptr(),B);
    Gemm(d,s,ix+"wk",s.x.ptr(),s.ik.ptr(),B);
    Gemm(d,s,ix+"weights_proj",s.x.ptr(),s.iw.ptr(),B);
    Norm(d,s.ik.ptr(),s.ik.ptr(),c.index_dim,ix+"k_norm",true,1e-6f,B);
    Quant(g,s.iq.ptr(),s.iq.ptr(),B*c.index_heads*c.index_dim,128,1e-10f);
    for(std::size_t t=0;t<B;++t) {
      const auto position=pos+t;
      const auto len=position+1,selected=std::min(len,c.topk);
      g.Run(Op::kCacheWrite,{FloatAt(s.k.ptr(),t*kv),FloatAt(s.v.ptr(),t*kv),state.kv.ptr()},
          {std::int64_t(c.head_dim),2,kKvRow,std::int64_t(position)});
      g.Run(Op::kCacheWrite,{FloatAt(s.ik.ptr(),t*c.index_dim),nullptr,state.index.ptr()},
          {std::int64_t(c.index_dim),1,kIndexRow,std::int64_t(position)},{1e-10f});
      g.Run(Op::kIndexScore,{FloatAt(s.iq.ptr(),t*c.index_heads*c.index_dim),
          FloatAt(s.iw.ptr(),t*c.index_heads),state.index.ptr(),s.scores.ptr(),s.ids.ptr()},
          {std::int64_t(c.index_heads),std::int64_t(c.index_dim),kIndexRow,std::int64_t(len)});
      const Buffer* indices=&s.ids;
      if(len>c.topk) {
        g.Sort(len,s.sort_work,s.scores,s.sorted,s.ids,s.sorted_ids);indices=&s.sorted_ids;
      }
      g.Run(Op::kAttentionScore,{FloatAt(s.q.ptr(),t*attn_q),state.kv.ptr(),
          indices->ptr(),s.attn_scores.ptr()},
          {std::int64_t(c.head_dim),std::int64_t(selected),kKvRow,std::int64_t(c.heads)});
      g.Run(Op::kSoftmax,{s.attn_scores.ptr()},
          {std::int64_t(selected),std::int64_t(c.heads)});
      g.Run(Op::kAttentionValue,{s.attn_scores.ptr(),state.kv.ptr(),indices->ptr(),
          FloatAt(s.mix.ptr(),t*attn_q)},
          {std::int64_t(c.head_dim),std::int64_t(selected),kKvRow,std::int64_t(c.heads)});
    }
    Gemm(d,s,a+"wo",s.mix.ptr(),s.update.ptr(),B);
  }
  void DenseBatch(const Layer& l,Scratch& s,const std::string& p,
                  std::size_t width,std::size_t B) const {
    Gemm(l.device,s,p+"w1",s.x.ptr(),s.hidden.ptr(),B);
    GpuFor(l.device).Run(Op::kRelu2,{s.hidden.ptr()},
        {std::int64_t(width*B)},{float(c.relu_clamp)});
    Gemm(l.device,s,p+"w2",s.hidden.ptr(),s.update.ptr(),B);
  }
  void MoeBatch(const Layer& l,Scratch& s,std::size_t B) const {
    const auto d=l.device;const auto& g=GpuFor(d);const auto& p=l.f;
    Gemm(d,s,p+"gate",s.shortcut.ptr(),s.route_logits.ptr(),B);
    g.Run(Op::kRoute,{s.route_logits.ptr(),W(p+"router_biases",d),
        s.route_ids.ptr(),s.route_weights.ptr()},
        {std::int64_t(c.experts),std::int64_t(c.active_experts),std::int64_t(B)},
        {float(c.routed_scale)});
    Gemm(d,s,p+"routed_expert_down_proj",s.shortcut.ptr(),s.latent.ptr(),B);
    auto* latent=s.latent.ptr();
    if(options.mxfp8_rounding) {
      Quant(g,latent,s.quant.ptr(),B*c.latent);
      latent=s.quant.ptr();
    }
    for(std::size_t t=0;t<B;++t) {
      auto* ids=IntAt(s.route_ids.ptr(),t*c.active_experts);
      auto* weights=FloatAt(s.route_weights.ptr(),t*c.active_experts);
      auto* lat_in=FloatAt(latent,t*c.latent);
      auto* lat_out=FloatAt(s.latent.ptr(),t*c.latent);
      g.Run(Op::kExpertUp,{l.experts.ptr(),ids,lat_in,s.hidden.ptr()},
          {std::int64_t(c.expert_dim),std::int64_t(c.latent),
           std::int64_t(c.active_experts)},{float(c.relu_clamp)});
      if(options.mxfp8_rounding)
        Quant(g,s.hidden.ptr(),s.hidden.ptr(),c.expert_dim*c.active_experts);
      g.Run(Op::kExpertDown,{l.experts.ptr(),ids,s.hidden.ptr(),s.expert_result.ptr()},
          {std::int64_t(c.latent),std::int64_t(c.expert_dim),
           std::int64_t(c.active_experts)});
      g.Run(Op::kExpertReduce,{s.expert_result.ptr(),weights,lat_out},
          {std::int64_t(c.latent),std::int64_t(c.active_experts)});
    }
    Norm(d,s.latent.ptr(),s.latent.ptr(),c.latent,p+"routed_expert_norm",false,0.f,B);
    Gemm(d,s,p+"routed_expert_up_proj",s.latent.ptr(),s.routed.ptr(),B);
    DenseBatch(l,s,p+"shared_experts.",c.expert_dim,B);
    g.Run(Op::kAdd,{s.update.ptr(),s.routed.ptr()},{std::int64_t(c.dim*B)});
  }
  void StepLayerBatch(const Layer& l,LayerState& state,Scratch& s,
                      std::size_t pos,std::size_t B) const {
    if(l.block.ffn==Ffn::kMoe)
      ReadBatch(l.device,s,l.f+"shortcut_moe_reader.read_logit",
                l.f+"shortcut_moe_pre_norm",s.shortcut.ptr(),B);
    ReadBatch(l.device,s,l.p+"attention_connection.reader.read_logit",
              l.p+"attention_norm",s.x.ptr(),B);
    if(l.block.mixer==Mixer::kGdp)GdpBatch(l,state,s,B);
    else SparseMqaBatch(l,state,s,pos,B);
    WriteBatch(l.device,s,l.p+"attention_connection",B);
    if(l.block.ffn==Ffn::kNone)return;
    ReadBatch(l.device,s,l.f+"ffn_connection.reader.read_logit",
              l.f+"ffn_norm",s.x.ptr(),B);
    if(l.block.ffn==Ffn::kDense)DenseBatch(l,s,l.f+"ffn.ffn.",c.dense_dim,B);
    else MoeBatch(l,s,B);
    WriteBatch(l.device,s,l.f+"ffn_connection",B);
  }
};

struct ForwardSession::Impl {
  std::shared_ptr<ForwardModel> parent;
  std::array<std::unique_ptr<Scratch>,2> scratch;
  std::vector<LayerState> states;
  std::vector<std::uint8_t> boundary;
  std::size_t pos{};
  bool valid=true;
  std::unique_ptr<MtpSession> mtp;
  std::vector<float> final_hidden;
  std::vector<float> pending_hidden;
  std::vector<float> hidden_batch;
  std::size_t pending_position{};
  bool pending_valid{false};
  bool pending_written{false};
  std::uint32_t pending_written_token{};
  std::size_t pending_written_position{};
  bool mtp_prefix_valid{true};
  explicit Impl(std::shared_ptr<ForwardModel> m):parent(std::move(m)) {
    auto& model=*parent->impl_;
    const auto& c=model.c;
    boundary.resize(kPrefillChunkTokens*c.dim*c.residuals*sizeof(float));
    final_hidden.assign(c.dim,0.f);
    pending_hidden.assign(c.dim,0.f);
    hidden_batch.resize(kPrefillChunkTokens*c.dim);
    if(model.mtp) mtp=model.mtp->NewSession();
    for(unsigned i=0;i<2;++i)if(model.gpu[i]) {
      auto d=i==0?Device::kRocm:Device::kCuda;
      scratch[i]=std::make_unique<Scratch>(*model.gpu[i],c,model.options.context,model.Sparse(d),model.output==d);
    }
    for(const auto& l:model.layers) {
      const auto& g=model.GpuFor(l.device);
      LayerState state;
      if(l.block.mixer==Mixer::kGdp) {
        auto floats=[&](std::size_t n){return g.Alloc(n*sizeof(float));};
        const auto qdim=c.gdp_qk_heads*c.gdp_qk_dim;
        const auto vdim=c.gdp_v_heads*c.gdp_v_dim;
        state.history_q=floats(qdim*(c.conv-1));
        state.history_k=floats(qdim*c.householder*(c.conv-1));
        state.history_v=floats(vdim*c.householder*(c.conv-1));
        state.gdp=floats(c.gdp_v_heads*c.gdp_v_dim*c.gdp_qk_dim);
      } else {
        state.kv=g.Alloc(model.options.context*kKvRow);
        state.index=g.Alloc(model.options.context*kIndexRow);
      }
      states.push_back(std::move(state));
    }
    Reset();
  }
  Scratch& S(Device d) { return *scratch[DeviceIndex(d)]; }
  void Transfer(Device from,Device to,std::size_t batch=1) {
    if(from==to)return;
    auto& model=*parent->impl_;
    const auto bytes=batch*model.c.dim*model.c.residuals*sizeof(float);
    Require(bytes<=boundary.size(),"boundary buffer overflow");
    const std::span<std::uint8_t> span(boundary.data(),bytes);
    model.GpuFor(from).Sync();
    model.GpuFor(from).Download(S(from).residual,span);
    model.GpuFor(to).Upload(S(to).residual,span);
  }
  void FillPendingMtp(std::uint32_t next_token,std::size_t next_position) {
    if(!mtp||!mtp_prefix_valid||!pending_valid)return;
    Require(pending_position+1==next_position,"MTP pending row mismatch");
    if(pending_written&&pending_written_position==pending_position&&
       pending_written_token==next_token) {
      pending_valid=false;
      pending_written=false;
      return;
    }
    mtp->Step(std::span<const float>(pending_hidden),next_token,
              pending_position,false,false,false);
    pending_valid=false;
    pending_written=false;
  }
  std::size_t SnapshotBytes() const {
    std::size_t total=16;
    for(const auto& state:states) {
      if(state.gdp.owner) {
        total+=state.history_q.size+state.history_k.size+state.history_v.size+state.gdp.size;
      } else {
        total+=state.kv.size+state.index.size;
      }
    }
    if(mtp) total+=mtp->StateBytes()+64+2*parent->impl_->c.dim*sizeof(float);
    return total;
  }
  void CaptureSnapshot(std::uint8_t* data,std::size_t size) {
    auto& model=*parent->impl_;
    std::scoped_lock lock(model.mutex);
    const auto expected=SnapshotBytes();
    Require(size==expected,"snapshot buffer size mismatch");
    for(const auto& g:model.gpu)if(g)g->Sync();
    const std::uint64_t position=pos;
    const std::uint64_t total=expected;
    std::memcpy(data,&position,8);
    std::memcpy(data+8,&total,8);
    std::size_t offset=16;
    for(std::size_t i=0;i<states.size();++i) {
      auto& state=states[i];
      const auto& gpu=model.GpuFor(model.layers[i].device);
      const auto copy=[&](const Buffer& buffer) {
        Require(buffer.owner && buffer.size<=size-offset,"snapshot overflow");
        gpu.Download(buffer,std::span<std::uint8_t>(data+offset,buffer.size));
        offset+=buffer.size;
      };
      if(state.gdp.owner) {
        copy(state.history_q);copy(state.history_k);copy(state.history_v);copy(state.gdp);
      } else {
        copy(state.kv);copy(state.index);
      }
    }
    if(mtp) {
      const auto mtp_bytes=mtp->StateBytes();
      Require(mtp_bytes<=size-offset,"snapshot MTP overflow");
      mtp->CaptureSnapshot(std::span<std::uint8_t>(data+offset,mtp_bytes));
      offset+=mtp_bytes;
      auto write=[&](std::uint64_t value) {
        Require(sizeof(value)<=size-offset,"snapshot metadata overflow");
        std::memcpy(data+offset,&value,sizeof(value));
        offset+=sizeof(value);
      };
      write(0x4d54504d45544131ull);
      write(static_cast<std::uint64_t>(pending_position));
      write(static_cast<std::uint64_t>(pending_valid?1:0));
      write(static_cast<std::uint64_t>(pending_written?1:0));
      write(static_cast<std::uint64_t>(pending_written_token));
      write(static_cast<std::uint64_t>(pending_written_position));
      write(static_cast<std::uint64_t>(mtp_prefix_valid?1:0));
      write(static_cast<std::uint64_t>(final_hidden.size()));
      auto write_hidden=[&](const std::vector<float>& values) {
        const auto bytes=values.size()*sizeof(float);
        Require(bytes<=size-offset,"snapshot hidden overflow");
        std::memcpy(data+offset,values.data(),bytes);
        offset+=bytes;
      };
      write_hidden(final_hidden);
      write_hidden(pending_hidden);
    }
    Require(offset==size,"snapshot incomplete");
  }
  void RestoreSnapshot(const std::uint8_t* data,std::size_t size) {
    auto& model=*parent->impl_;
    std::scoped_lock lock(model.mutex);
    auto& c=model.c;
    std::uint64_t restored_position{};
    std::uint64_t total{};
    Require(size>=16,"snapshot too small");
    std::memcpy(&restored_position,data,8);
    std::memcpy(&total,data+8,8);
    Require(total==size && size==SnapshotBytes(),"invalid snapshot header");
    Require(restored_position<=model.options.context,"snapshot position outside context");
    std::size_t offset=16;
    for(std::size_t i=0;i<states.size();++i) {
      auto& state=states[i];
      const auto& gpu=model.GpuFor(model.layers[i].device);
      const auto copy=[&](const Buffer& buffer) {
        Require(buffer.owner && buffer.size<=size-offset,"snapshot overflow");
        gpu.Upload(buffer,std::span<const std::uint8_t>(data+offset,buffer.size));
        offset+=buffer.size;
      };
      if(state.gdp.owner) {
        copy(state.history_q);copy(state.history_k);copy(state.history_v);copy(state.gdp);
      } else {
        copy(state.kv);copy(state.index);
      }
    }
    if(mtp) {
      const auto mtp_bytes=mtp->StateBytes();
      Require(mtp_bytes<=size-offset,"snapshot MTP overflow");
      mtp->RestoreSnapshot(std::span<const std::uint8_t>(data+offset,mtp_bytes));
      offset+=mtp_bytes;
      auto read=[&](std::uint64_t& value) {
        Require(sizeof(value)<=size-offset,"snapshot metadata overflow");
        std::memcpy(&value,data+offset,sizeof(value));
        offset+=sizeof(value);
      };
      std::uint64_t magic{},ppos{},pvalid{},pwritten{},pwtoken{},pwpos{},prefix{},hidden_size{};
      read(magic);
      Require(magic==0x4d54504d45544131ull,"invalid snapshot MTP metadata");
      read(ppos);read(pvalid);read(pwritten);read(pwtoken);
      read(pwpos);read(prefix);read(hidden_size);
      Require(hidden_size==c.dim,"snapshot hidden size mismatch");
      auto read_hidden=[&](std::vector<float>& values) {
        const auto bytes=values.size()*sizeof(float);
        Require(bytes<=size-offset,"snapshot hidden overflow");
        std::memcpy(values.data(),data+offset,bytes);
        offset+=bytes;
      };
      read_hidden(final_hidden);
      read_hidden(pending_hidden);
      pending_position=static_cast<std::size_t>(ppos);
      pending_valid=pvalid!=0;
      pending_written=pwritten!=0;
      pending_written_token=static_cast<std::uint32_t>(pwtoken);
      pending_written_position=static_cast<std::size_t>(pwpos);
      mtp_prefix_valid=prefix!=0;
      if(pending_valid)
        Require(pending_position<restored_position,"snapshot pending position invalid");
      if(pending_written)
        Require(pending_written_position<restored_position,"snapshot written position invalid");
    } else {
      final_hidden.assign(c.dim,0.f);
      pending_valid=false;
      pending_written=false;
      mtp_prefix_valid=(restored_position==0);
    }
    Require(offset==size,"snapshot incomplete");
    for(const auto& g:model.gpu)if(g)g->Sync();
    pos=static_cast<std::size_t>(restored_position);
    valid=true;
  }
  void Reset() {
    auto& model=*parent->impl_;
    valid=false;
    for(std::size_t i=0;i<states.size();++i) {
      const auto& g=model.GpuFor(model.layers[i].device);
      auto& state=states[i];
      if(state.gdp.owner) {
        g.Zero(state.history_q);g.Zero(state.history_k);g.Zero(state.history_v);g.Zero(state.gdp);
      }
    }
    for(const auto& g:model.gpu)if(g)g->Sync();
    if(mtp)mtp->Reset();
    final_hidden.assign(model.c.dim,0.f);
    pending_valid=false;
    pending_written=false;
    pending_position=0;
    mtp_prefix_valid=true;
    pos=0;valid=true;
  }
  std::vector<float> Advance(std::uint32_t token,bool want_logits) {
    auto& model=*parent->impl_;
    std::scoped_lock lock(model.mutex);
    const auto& c=model.c;
    Require(valid&&pos<model.options.context&&token<c.vocab,"invalid token or session position");
    valid=false; // On a partial kernel failure, force Reset rather than reusing corrupt state.
    const auto current_position=pos;
    FillPendingMtp(token,current_position);
    auto current=model.input;
    auto& start=S(current);
    model.GpuFor(current).Run(Op::kEmbed,{model.W("tok_embeddings.weight",current),start.residual.ptr()},
        {std::int64_t(c.dim),std::int64_t(c.residuals),token});
    for(std::size_t i=0;i<model.layers.size();++i) {
      const auto& l=model.layers[i];
      Transfer(current,l.device);current=l.device;
      model.StepLayer(l,states[i],S(current),current_position);
    }
    Transfer(current,model.output);current=model.output;
    auto& s=S(current);
    model.Read(current,s,"wide_residual_readout.read_logit","norm",s.x.ptr());
    std::vector<float> logits;
    if(want_logits) {
      model.Gemv(current,s,"output",s.x.ptr(),s.logits.ptr());
      logits.resize(c.vocab);
      model.GpuFor(current).Download(s.logits,MutableBytes(logits.data(),logits.size()*sizeof(float)));
    }
    model.GpuFor(current).Download(s.x,
        MutableBytes(final_hidden.data(),final_hidden.size()*sizeof(float)));
    if(model.mtp&&mtp) {
      pending_hidden=final_hidden;
      pending_position=current_position;
      pending_valid=true;
      pending_written=false;
    }
    ++pos;valid=true;return logits;
  }
  std::vector<float> Prefill(std::span<const std::uint32_t> tokens,bool want_logits,
      std::span<const ForwardEmbeddingOverride> overrides={}) {
    auto& model=*parent->impl_;
    std::scoped_lock lock(model.mutex);
    const auto& c=model.c;
    Require(!tokens.empty(),"empty prefill");
    Require(valid&&pos<model.options.context,"invalid session position");
    Require(tokens.size()<=model.options.context-pos,"prefill exceeds context");
    for(const auto token:tokens)Require(token<c.vocab,"invalid token");
    const auto token_end=pos+tokens.size();
    std::size_t override_index=0;
    for(const auto& item:overrides) {
      Require(item.position>=pos&&item.position<token_end,
              "embedding override outside tokens");
      Require(item.position>=pos&&(override_index==0||item.position>overrides[override_index-1].position),
              "embedding overrides must be sorted and unique");
      Require(item.values.size()==c.dim,"embedding override width mismatch");
      Require(tokens[item.position-pos]==10,"embedding override requires image token");
      ++override_index;
    }
    override_index=0;
    valid=false;
    std::vector<float> logits;
    const bool mtp_active=model.mtp&&mtp&&mtp_prefix_valid;
    std::size_t done=0;
    while(done<tokens.size()) {
      const auto B=std::min(kPrefillChunkTokens,tokens.size()-done);
      const bool final_chunk=done+B==tokens.size();
      FillPendingMtp(tokens[done],pos+done);
      auto current=model.input;
      auto& start=S(current);
      std::vector<float> injected;
      for(std::size_t t=0;t<B;++t) {
        const auto absolute=pos+done+t;
        while(override_index<overrides.size()&&overrides[override_index].position<absolute)
          ++override_index;
        if(override_index<overrides.size()&&overrides[override_index].position==absolute) {
          const auto& values=overrides[override_index].values;
          injected.assign(c.dim*c.residuals,0.f);
          for(std::size_t stream=0;stream<c.residuals;++stream)
            std::copy(values.begin(),values.end(),injected.begin()+stream*c.dim);
          model.GpuFor(current).UploadAt(start.residual,
              t*c.dim*c.residuals*sizeof(float),
              Bytes(injected.data(),injected.size()*sizeof(float)));
          ++override_index;
          continue;
        }
        model.GpuFor(current).Run(Op::kEmbed,
            {model.W("tok_embeddings.weight",current),
             FloatAt(start.residual.ptr(),t*c.dim*c.residuals)},
            {std::int64_t(c.dim),std::int64_t(c.residuals),tokens[done+t]});
      }
      for(std::size_t i=0;i<model.layers.size();++i) {
        const auto& l=model.layers[i];
        Transfer(current,l.device,B);current=l.device;
        model.StepLayerBatch(l,states[i],S(current),pos+done,B);
      }
      if(mtp_active||final_chunk) {
        Transfer(current,model.output,B);current=model.output;
        auto& s=S(current);
        model.ReadBatch(current,s,"wide_residual_readout.read_logit","norm",s.x.ptr(),B);
        if(final_chunk&&want_logits) {
          model.Gemv(current,s,"output",FloatAt(s.x.ptr(),(B-1)*c.dim),s.logits.ptr());
          logits.resize(c.vocab);
          model.GpuFor(current).Download(s.logits,
              MutableBytes(logits.data(),logits.size()*sizeof(float)));
        }
        hidden_batch.resize(B*c.dim);
        model.GpuFor(current).Download(s.x,
            MutableBytes(hidden_batch.data(),hidden_batch.size()*sizeof(float)));
        std::copy(hidden_batch.begin()+(B-1)*c.dim,hidden_batch.end(),
                  final_hidden.begin());
        if(mtp_active) {
          for(std::size_t t=0;t+1<B;++t) {
            mtp->Step(std::span<const float>(hidden_batch.data()+t*c.dim,c.dim),
                      tokens[done+t+1],pos+done+t,false,false,false);
          }
          std::copy(hidden_batch.begin()+(B-1)*c.dim,hidden_batch.end(),
                    pending_hidden.begin());
          pending_position=pos+done+B-1;
          pending_valid=true;
          pending_written=false;
        }
      } else model.GpuFor(current).Sync();
      done+=B;
    }
    Require(override_index==overrides.size(),"embedding override not consumed");
    pos+=tokens.size();valid=true;return logits;
  }
};

ForwardModel::ForwardModel(std::unique_ptr<Impl> x):impl_(std::move(x)) {}
ForwardModel::~ForwardModel()=default;
std::shared_ptr<ForwardModel> ForwardModel::Open(const ForwardOptions& o) {
  return std::shared_ptr<ForwardModel>(new ForwardModel(std::make_unique<Impl>(o)));
}
const Config& ForwardModel::config() const{return impl_->c;}
const PlacementPlan& ForwardModel::placement() const{return impl_->plan;}
std::size_t ForwardModel::context() const{return impl_->options.context;}
bool ForwardModel::MtpEnabled() const noexcept{return impl_->mtp!=nullptr;}
std::size_t ForwardModel::MtpDepth() const noexcept{
  return impl_->mtp?impl_->mtp->depth():0;
}
StateFootprint ForwardModel::StateBytes() const {
  const auto& c=impl_->c;StateFootprint count{};
  for(const auto& l:impl_->layers) {
    auto& bytes=l.device==Device::kRocm?count.rocm:count.cuda;
    if(l.block.mixer==Mixer::kGdp)bytes+=sizeof(float)*
        ((c.gdp_qk_heads*c.gdp_qk_dim*(1+c.householder)+c.gdp_v_heads*c.gdp_v_dim*c.householder)*(c.conv-1)
        +c.gdp_v_heads*c.gdp_v_dim*c.gdp_qk_dim);
    else bytes+=impl_->options.context*(kKvRow+kIndexRow);
  }
  return count;
}
std::unique_ptr<ForwardSession> ForwardModel::NewSession() {
  std::scoped_lock lock(impl_->mutex);
  return std::unique_ptr<ForwardSession>(new ForwardSession(std::make_unique<ForwardSession::Impl>(shared_from_this())));
}
ForwardSession::ForwardSession(std::unique_ptr<Impl> p):impl_(std::move(p)){}
ForwardSession::~ForwardSession()=default;
std::vector<float> ForwardSession::Advance(std::uint32_t id,bool logits){return impl_->Advance(id,logits);}
std::vector<float> ForwardSession::Prefill(std::span<const std::uint32_t> tokens) {
  return impl_->Prefill(tokens,true);
}
std::vector<float> ForwardSession::Prefill(std::span<const std::uint32_t> tokens,bool want_logits) {
  return impl_->Prefill(tokens,want_logits);
}
std::vector<float> ForwardSession::PrefillWithEmbeddings(
    std::span<const std::uint32_t> tokens,bool want_logits,
    std::span<const ForwardEmbeddingOverride> overrides) {
  return impl_->Prefill(tokens,want_logits,overrides);
}
std::vector<float> ForwardSession::FinalHidden() const {
  std::scoped_lock lock(impl_->parent->impl_->mutex);
  return impl_->final_hidden;
}
bool ForwardSession::MtpEnabled() const noexcept{return impl_->parent->impl_->mtp!=nullptr;}
bool ForwardSession::MtpReady() const noexcept{
  return impl_->parent->impl_->mtp!=nullptr&&impl_->mtp!=nullptr&&
         impl_->mtp_prefix_valid&&impl_->pending_valid;
}
std::size_t ForwardSession::MtpDepth() const noexcept{
  return impl_->parent->impl_->mtp?impl_->parent->impl_->mtp->depth():0;
}
std::vector<std::uint32_t> ForwardSession::Draft(std::uint32_t next_token,
                                                 std::size_t depth,
                                                 std::vector<float>* last_logits) {
  auto& model=*impl_->parent->impl_;
  std::scoped_lock lock(model.mutex);
  if(!model.mtp||!impl_->mtp||!impl_->mtp_prefix_valid||!impl_->pending_valid)
    return {};
  Require(impl_->pending_position+1==impl_->pos,"MTP draft pending row mismatch");
  Require(next_token<model.c.vocab,"invalid MTP draft token");
  auto tokens=impl_->mtp->Draft(std::span<const float>(impl_->pending_hidden),
                                next_token,impl_->pending_position,
                                depth,last_logits);
  impl_->pending_written=true;
  impl_->pending_written_token=next_token;
  impl_->pending_written_position=impl_->pending_position;
  return tokens;
}
void ForwardSession::ResetMtp() {
  auto& model=*impl_->parent->impl_;
  std::scoped_lock lock(model.mutex);
  if(impl_->mtp)impl_->mtp->Reset();
  impl_->pending_valid=false;
  impl_->pending_written=false;
  impl_->pending_position=0;
  impl_->mtp_prefix_valid=(impl_->pos==0);
}
std::size_t ForwardSession::position() const noexcept{return impl_->pos;}
std::size_t ForwardSession::SnapshotBytes() const {return impl_->SnapshotBytes();}
void ForwardSession::CaptureSnapshot(std::span<std::uint8_t> output) {
  Require(output.size()==impl_->SnapshotBytes(),"snapshot span size mismatch");
  impl_->CaptureSnapshot(output.data(),output.size());
}
void ForwardSession::RestoreSnapshot(std::span<const std::uint8_t> input) {
  impl_->RestoreSnapshot(input.data(),input.size());
}
std::size_t ForwardModel::SnapshotBytes() const {
  const auto state=StateBytes();
  return 16+state.rocm+state.cuda;
}
void ForwardSession::Reset(){std::scoped_lock lock(impl_->parent->impl_->mutex);impl_->Reset();}
}  // namespace nemochonk
