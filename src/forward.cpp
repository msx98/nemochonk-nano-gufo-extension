#include "forward.hpp"
#include "device_kernels.hpp"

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
  void Upload(const Buffer& b, std::span<const std::uint8_t> bytes) const {
    Require(bytes.size() <= b.size, "upload exceeds buffer");
    allocator_.upload(b.ptr(), 0, bytes);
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
    const auto qdim=c.gdp_qk_heads*c.gdp_qk_dim;
    const auto vdim=c.gdp_v_heads*c.gdp_v_dim;
    residual=floatbuf(c.dim*c.residuals);
    x=floatbuf(c.dim);shortcut=floatbuf(c.dim);
    quant=floatbuf(std::max(c.dense_dim,c.expert_dim*c.active_experts));
    q=floatbuf(std::max(qdim,c.heads*c.head_dim));
    k=floatbuf(qdim*c.householder);v=floatbuf(vdim*c.householder);
    gate=floatbuf(vdim);decay=floatbuf(c.gdp_v_heads);
    beta=floatbuf(c.gdp_v_heads*c.householder);
    mix=floatbuf(std::max(vdim,c.heads*c.head_dim));
    update=floatbuf(c.dim);
    hidden=floatbuf(std::max(c.dense_dim,c.expert_dim*c.active_experts));
    latent=floatbuf(c.latent);route_logits=floatbuf(c.experts);
    route_ids=g.Alloc(c.active_experts*sizeof(int));route_weights=floatbuf(c.active_experts);
    expert_result=floatbuf(c.active_experts*c.latent);routed=floatbuf(c.dim);
    if(sparse) {
      ik=floatbuf(c.dim);iq=floatbuf(c.index_heads*c.index_dim);iw=floatbuf(c.index_heads);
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
  void Norm(Device d,void* x,void* y,std::size_t width,const std::string& p,
            bool layer_norm=false,float eps=0.f) const {
    auto* weight=W(p+".weight",d);
    auto* bias=layer_norm?W(p+".bias",d):nullptr;
    GpuFor(d).Run(Op::kNorm,{x,y,weight,bias},
        {std::int64_t(width),1,layer_norm?1:0},{eps?eps:float(c.norm_eps)});
  }
  void Read(Device d,Scratch& s,const std::string& reader,const std::string& norm,void* out) const {
    GpuFor(d).Run(Op::kWideRead,{s.residual.ptr(),W(reader,d),out},
        {std::int64_t(c.dim),std::int64_t(c.residuals)});
    Norm(d,out,out,c.dim,norm);
  }
  void Write(Device d,Scratch& s,const std::string& connection) const {
    GpuFor(d).Run(Op::kWideWrite,{s.residual.ptr(),s.update.ptr(),
        W(connection+".writer.write_logit",d),W(connection+".writer.discount.retention_logit",d)},
        {std::int64_t(c.dim),std::int64_t(c.residuals)},{.1f});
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
        {std::int64_t(c.experts),std::int64_t(c.active_experts)},{float(c.routed_scale)});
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
};

struct ForwardSession::Impl {
  std::shared_ptr<ForwardModel> parent;
  std::array<std::unique_ptr<Scratch>,2> scratch;
  std::vector<LayerState> states;
  std::vector<std::uint8_t> boundary;
  std::size_t pos{};
  bool valid=true;
  explicit Impl(std::shared_ptr<ForwardModel> m):parent(std::move(m)) {
    auto& model=*parent->impl_;
    const auto& c=model.c;
    boundary.resize(c.dim*c.residuals*sizeof(float));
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
  void Transfer(Device from,Device to) {
    if(from==to)return;
    auto& model=*parent->impl_;
    model.GpuFor(from).Sync();
    model.GpuFor(from).Download(S(from).residual,boundary);
    model.GpuFor(to).Upload(S(to).residual,boundary);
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
    Require(offset==size,"snapshot incomplete");
    for(const auto& g:model.gpu)if(g)g->Sync();
    pos=static_cast<std::size_t>(restored_position);
    valid=true;
    (void)c;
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
    pos=0;valid=true;
  }
  std::vector<float> Advance(std::uint32_t token,bool want_logits) {
    auto& model=*parent->impl_;
    std::scoped_lock lock(model.mutex);
    const auto& c=model.c;
    Require(valid&&pos<model.options.context&&token<c.vocab,"invalid token or session position");
    valid=false; // On a partial kernel failure, force Reset rather than reusing corrupt state.
    auto current=model.input;
    auto& start=S(current);
    model.GpuFor(current).Run(Op::kEmbed,{model.W("tok_embeddings.weight",current),start.residual.ptr()},
        {std::int64_t(c.dim),std::int64_t(c.residuals),token});
    for(std::size_t i=0;i<model.layers.size();++i) {
      const auto& l=model.layers[i];
      Transfer(current,l.device);current=l.device;
      model.StepLayer(l,states[i],S(current),pos);
    }
    std::vector<float> logits;
    if(want_logits) {
      Transfer(current,model.output);current=model.output;
      auto& s=S(current);
      model.Read(current,s,"wide_residual_readout.read_logit","norm",s.x.ptr());
      model.Gemv(current,s,"output",s.x.ptr(),s.logits.ptr());
      logits.resize(c.vocab);
      model.GpuFor(current).Download(s.logits,MutableBytes(logits.data(),logits.size()*sizeof(float)));
    } else model.GpuFor(current).Sync();
    ++pos;valid=true;return logits;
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
  Require(!tokens.empty(),"empty prefill");
  Require(tokens.size()<=impl_->parent->context()-position(),"prefill exceeds context");
  std::vector<float> logits;
  for(std::size_t i=0;i<tokens.size();++i)logits=Advance(tokens[i],i+1==tokens.size());
  return logits;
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
