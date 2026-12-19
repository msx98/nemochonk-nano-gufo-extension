#include "forward.hpp"
#include "device_kernels.hpp"
#include "grouped_moe.hpp"
#include "mtp.hpp"

#include <gufo/ext/platform/library.hpp>
#include <algorithm>
#include <array>
#include <type_traits>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <mutex>
#include <optional>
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
constexpr std::size_t kSmallGemvBatch = 8;
float* FloatAt(void* p, std::size_t i) { return static_cast<float*>(p) + i; }
int* IntAt(void* p, std::size_t i) { return static_cast<int*>(p) + i; }
enum ProfileCategory : int {
  kProfReadWrite = 0, kProfGdpGemm = 1, kProfGdpCore = 2, kProfSparse = 3,
  kProfMoeRoute = 4, kProfMoeDense = 5, kProfMoeGrouped = 6, kProfOutput = 7,
  kProfMtp = 8, kProfGdpConv = 9, kProfGdpNorm = 10, kProfGdpRecur = 11,
  kProfGdpGated = 12, kProfSparseProj = 13, kProfSparseIndex = 14,
  kProfSparseAttn = 15, kProfCount = 16
};
constexpr const char* kProfLabels[16] = {
    "read_write", "gdp_gemm", "gdp_core", "sparse_mqa", "moe_route",
    "moe_dense", "moe_grouped", "output", "mtp", "gdp_conv", "gdp_norm",
    "gdp_recur", "gdp_gated", "sparse_proj", "sparse_index", "sparse_attn"
};
using GroupedMoeFn = int (*)(int, const gpu::GroupedMoeCall*);
using GroupedMoeErrorFn = const char* (*)(int);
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
  Gpu(Device device, int ordinal, const std::filesystem::path& path,
      const std::filesystem::path& grouped_path, RocmPlacement rocm)
      : library_(path.string()), ordinal_(ordinal),
        allocator_(device == Device::kRocm ? MakeRocmAllocator(ordinal, rocm)
                                           : MakeCudaAllocator(ordinal)) {
    device_is_rocm_ = device == Device::kRocm;
    // Grouped MoE kernels load on the same ordinal as the dense kernels;
    // a deployment without them keeps the per-token MoE dispatch fallback.
    try {
      grouped_.emplace(grouped_path.string());
      auto* moe = grouped_->Symbol("nc_grouped_moe");
      auto* err = grouped_->Symbol("nc_grouped_moe_error");
      if(moe != nullptr && err != nullptr) {
        grouped_moe_ = reinterpret_cast<GroupedMoeFn>(moe);
        grouped_error_ = reinterpret_cast<GroupedMoeErrorFn>(err);
      } else grouped_.reset();
    } catch(const std::runtime_error&) {
      grouped_.reset();
      grouped_moe_ = nullptr;
      grouped_error_ = nullptr;
    }
  }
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
  void DownloadAt(const Buffer& b, std::size_t offset,
                  std::span<std::uint8_t> bytes) const {
    Require(offset <= b.size && bytes.size() <= b.size - offset,
            "download exceeds buffer");
    const auto* source = reinterpret_cast<const std::uint8_t*>(b.ptr()) + offset;
    Check(download_(ordinal_,bytes.data(),source,bytes.size()));
  }
  void Copy(const Buffer& dst,std::size_t dst_offset,const Buffer& src,
            std::size_t src_offset,std::size_t bytes) const {
    Require(dst_offset<=dst.size&&bytes<=dst.size-dst_offset&&
            src_offset<=src.size&&bytes<=src.size-src_offset,"device copy exceeds buffer");
    Check(copy_(ordinal_,dst.offset(dst_offset),src.offset(src_offset),bytes));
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
  bool HasGroupedMoe() const { return grouped_moe_ != nullptr; }
  void GroupedMoe(const gpu::GroupedMoeCall& call) const {
    Require(grouped_moe_ != nullptr, "grouped MoE kernels not loaded");
    const int status = grouped_moe_(ordinal_, &call);
    if(status)
      Fail(grouped_error_ != nullptr ? std::string(grouped_error_(status))
                                     : "grouped MoE failure " + std::to_string(status));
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
  const char* DenseBackendName() const { return dense_backend_(); }
  bool DenseWeightTransposed() const { return dense_transposed_(); }
  void ProfileBegin() const { if(!profile_enabled_) return; Check(profile_begin_(ordinal_)); }
  void ProfileMark(int category) const {
    if(!profile_enabled_) return;
    Check(profile_mark_(ordinal_, category));
  }
  void ProfileFinish(const char* label, std::size_t chunk, std::size_t tokens) const {
    if(!profile_enabled_) return;
    Check(profile_mark_(ordinal_, -1));
    double ms[kProfCount]{};
    Check(profile_report_(ordinal_, ms));
    double total=0;
    for(int i=0;i<kProfCount;++i) total+=ms[i];
    std::fprintf(stderr,"NemoChonk profile device=%s label=%s chunk=%zu tokens=%zu total_ms=%.3f",
                 ordinal_==0&&device_is_rocm_?"rocm":"cuda",label,chunk,tokens,total);
    for(int i=0;i<16;++i)
      if(ms[i]>0) std::fprintf(stderr," %s_ms=%.3f",kProfLabels[i],ms[i]);
    std::fprintf(stderr,"\n");
    std::fflush(stderr);
  }
 private:
  template<class T> T Symbol(const char* name) {
    return reinterpret_cast<T>(library_.Symbol(name));
  }
  void Check(int status) const {
    if(status)Fail(error_(status));
  }
  gufo::platform::Library library_;
  // Empty when the grouped MoE shared libraries are absent.
  std::optional<gufo::platform::Library> grouped_;
  GroupedMoeFn grouped_moe_ = nullptr;
  GroupedMoeErrorFn grouped_error_ = nullptr;
  int ordinal_;
  bool device_is_rocm_{};
  bool profile_enabled_ = std::getenv("NEMOCHONK_PROFILE") != nullptr;
  DeviceAllocator allocator_;
  gpu::Launch launch_ = Symbol<gpu::Launch>("nc_launch");
  gpu::Sync sync_ = Symbol<gpu::Sync>("nc_sync");
  gpu::Transfer download_ = Symbol<gpu::Transfer>("nc_download");
  gpu::Transfer copy_ = Symbol<gpu::Transfer>("nc_copy");
  gpu::Zero zero_ = Symbol<gpu::Zero>("nc_zero");
  gpu::SortBytes sort_bytes_ = Symbol<gpu::SortBytes>("nc_sort_bytes");
  gpu::Sort sort_ = Symbol<gpu::Sort>("nc_sort");
  gpu::Error error_ = Symbol<gpu::Error>("nc_error");
  gpu::BackendName dense_backend_ = Symbol<gpu::BackendName>("nc_dense_backend");
  int (*dense_transposed_)() = Symbol<int(*)()>("nc_dense_transposed_weights");
  gpu::ProfileBegin profile_begin_ = Symbol<gpu::ProfileBegin>("nc_profile_begin");
  gpu::ProfileMark profile_mark_ = Symbol<gpu::ProfileMark>("nc_profile_mark");
  gpu::ProfileReport profile_report_ = Symbol<gpu::ProfileReport>("nc_profile_report");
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
  Buffer residual, x, shortcut, quant, xbf16, q, k, v, gate, decay, beta, mix,
    update, hidden, latent, route_logits, route_ids, route_weights,
    expert_result, routed, ik, iq, iw, scores, sorted, ids, sorted_ids,
    scores_batch, selected_ids, attn_scores, sort_work, logits, grouped_ws, gemv_ws;
  std::size_t score_stride{};
  Scratch(const Gpu& g,const Config& c,std::size_t context,std::size_t B,
          bool sparse,bool output,bool allocate=true) {
    auto alloc=[&](std::size_t bytes) {
      return allocate?g.Alloc(bytes):Buffer{nullptr,bytes};
    };
    auto floatbuf=[&](std::size_t n){return alloc(n*sizeof(float));};
    const auto qdim=c.gdp_qk_heads*c.gdp_qk_dim;
    const auto vdim=c.gdp_v_heads*c.gdp_v_dim;
    const auto attn_q=c.heads*c.head_dim;
    residual=floatbuf(B*c.dim*c.residuals);
    x=floatbuf(B*c.dim);shortcut=floatbuf(B*c.dim);
    quant=floatbuf(std::max({B*c.dense_dim,B*c.dim,B*c.expert_dim,
        c.expert_dim*c.active_experts}));
    const auto max_in=std::max({c.dim,c.dense_dim,c.expert_dim,c.latent,
        c.kv_heads*c.head_dim,c.heads*c.head_dim,
        c.gdp_qk_heads*c.gdp_qk_dim,c.gdp_v_heads*c.gdp_v_dim});
    xbf16=alloc(B*max_in*sizeof(std::uint16_t));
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
    route_ids=alloc(B*c.active_experts*sizeof(int));
    route_weights=floatbuf(B*c.active_experts);
    expert_result=floatbuf(c.active_experts*c.latent);routed=floatbuf(B*c.dim);
    if(sparse) {
      ik=floatbuf(B*std::max(c.dim,c.index_dim));
      iq=floatbuf(B*c.index_heads*c.index_dim);
      iw=floatbuf(B*c.index_heads);
      scores=floatbuf(context);sorted=floatbuf(context);
      ids=alloc(context*sizeof(int));sorted_ids=alloc(context*sizeof(int));
      scores_batch=floatbuf(B*context);
      selected_ids=alloc(B*c.topk*sizeof(int));
      score_stride=context;
      attn_scores=floatbuf(c.heads*c.topk);
      if(context>c.topk) sort_work=alloc(std::max<std::size_t>(1,g.SortBytes(context)));
    }
    std::size_t gemv_ws_bytes=0;
    if(g.DenseWeightTransposed())
      for(const std::size_t rows:{c.dim,c.dense_dim,c.expert_dim,c.latent,
          c.heads*c.head_dim,c.kv_heads*c.head_dim,c.gdp_qk_heads*c.gdp_qk_dim,
          c.gdp_v_heads*c.gdp_v_dim,c.index_heads*c.index_dim,c.index_heads,
          c.experts,c.vocab})
        gemv_ws_bytes=std::max(gemv_ws_bytes,
            std::max(gpu::GemvTransposedWorkspaceBytes(std::int64_t(rows)),
                     gpu::GemvTransposedBatchWorkspaceBytes(std::int64_t(rows),
                         int(kSmallGemvBatch))));
    gemv_ws=alloc(std::max<std::size_t>(4,gemv_ws_bytes));
    if(output) logits=floatbuf(kMaxBatchTokens*c.vocab);
    if(g.HasGroupedMoe()&&c.experts>0&&c.latent%32==0&&c.expert_dim%32==0) {
      const auto layout=gpu::ComputeGroupedMoeLayout(int(B),int(c.active_experts),
          int(c.experts),int(c.latent),int(c.expert_dim));
      grouped_ws=alloc(layout.total_bytes);
    }
  }
  std::uint64_t Bytes() const {
    std::uint64_t total=0;
    for(auto* b:{&residual,&x,&shortcut,&quant,&xbf16,&q,&k,&v,&gate,&decay,&beta,&mix,
        &update,&hidden,&latent,&route_logits,&route_ids,&route_weights,&expert_result,
        &routed,&ik,&iq,&iw,&scores,&sorted,&ids,&sorted_ids,&scores_batch,&selected_ids,
        &attn_scores,&sort_work,&logits,&grouped_ws,&gemv_ws})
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
    Require(opt.prefill_chunk_tokens>0&&opt.prefill_chunk_tokens<=kMaxPrefillChunkTokens,
            "invalid prefill batch capacity");
    options.prefill_chunk_tokens=std::min(opt.prefill_chunk_tokens,opt.context);
    std::fprintf(stderr,"NemoChonk forward: prefill chunk=%zu tokens\n",
                 options.prefill_chunk_tokens);
    plan=PlanResident(checkpoint,opt.weights);
    if (trace) {
      std::fprintf(stderr, "NemoChonk forward: planning complete blocks=%zu ROCm=%llu MiB CUDA=%llu MiB\n",
                   c.blocks.size(), static_cast<unsigned long long>(plan.rocm_bytes >> 20),
                   static_cast<unsigned long long>(plan.cuda_bytes >> 20));
      std::fflush(stderr);
    }
    if(plan.rocm_bytes)gpu[0]=std::make_unique<Gpu>(Device::kRocm,opt.rocm_device,
        opt.kernel_directory/"libnemochonk_hip.so",
        opt.kernel_directory/"libnemochonk_grouped_hip.so",opt.rocm_placement);
    if(plan.cuda_bytes)gpu[1]=std::make_unique<Gpu>(Device::kCuda,opt.cuda_device,
        opt.kernel_directory/"libnemochonk_cuda.so",
        opt.kernel_directory/"libnemochonk_grouped_cuda.so",opt.rocm_placement);
    if (trace) {
      std::fprintf(stderr, "NemoChonk forward: kernel libraries loaded\n");
      std::fflush(stderr);
    }
    if(gpu[0]) std::fprintf(stderr,"NemoChonk forward: dense backend ROCm=%s\n",
                            gpu[0]->DenseBackendName());
    if(gpu[1]) std::fprintf(stderr,"NemoChonk forward: dense backend CUDA=%s\n",
                            gpu[1]->DenseBackendName());
    std::fflush(stderr);
    static const DeviceAllocator empty{};
    weights=std::make_unique<ResidentWeights>(checkpoint,plan,
        gpu[0]?gpu[0]->allocator():empty,gpu[1]?gpu[1]->allocator():empty,
        32u<<20,options.mxfp8_rounding);
    if (trace) {
      std::fprintf(stderr, "NemoChonk forward: resident weights ready\n");
      std::fflush(stderr);
    }
    if(options.mxfp8_rounding) {
      std::size_t prepacked=0;
      for(const auto& [name,view]:checkpoint.tensors()) {
        if(name=="tok_embeddings.weight"||
           !name.ends_with(".weight")) continue;
        if(view.type!=Dtype::kBF16||view.shape.size()!=2||view.shape[1]%32!=0) continue;
        const auto sname=name.substr(0,name.size()-7)+".qscale_weight";
        const auto* scales=weights->Find(sname);
        const auto* weight=weights->Find(name);
        if(scales==nullptr||weight==nullptr) continue;
        Require(weight->type==Dtype::kBF16&&weight->shape.size()==2&&
                weight->shape[1]%32==0,"invalid quantized weight: "+name);
        Require(scales->device==weight->device&&scales->type==Dtype::kF32&&
                scales->shape.size()==2&&scales->shape[0]==weight->shape[0]&&
                scales->shape[1]==weight->shape[1]/32,"invalid scale: "+sname);
        const bool tn=options.mxfp8_rounding&&GpuFor(weight->device).DenseWeightTransposed()&&
            DenseGemmWeightName(name);
        GpuFor(weight->device).Run(tn?Op::kPrepackMxfp8Tn:Op::kPrepackMxfp8,
            {weight->ptr,scales->ptr},
            {std::int64_t(weight->shape[0]),std::int64_t(weight->shape[1])});
        ++prepacked;
      }
      if(gpu[0]) gpu[0]->Sync();
      if(gpu[1]) gpu[1]->Sync();
      if(trace) {
        std::fprintf(stderr,"NemoChonk forward: prepacked MXFP8 BF16 matrices=%zu\n",prepacked);
        std::fflush(stderr);
      }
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
      mtp_options.dense_weights_prepacked=opt.mxfp8_rounding;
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
    if(scales&&options.mxfp8_rounding) {
      Require(scales->device==d&&scales->type==Dtype::kF32&&
              t.shape[1]%32==0&&scales->shape.size()==2&&scales->shape[0]==t.shape[0]&&
              scales->shape[1]==t.shape[1]/32,"invalid scale: "+matrix);
      Quant(GpuFor(d),x,s.quant.ptr(),t.shape[1]); x=s.quant.ptr();
    }
    const bool tn=options.mxfp8_rounding&&DenseGemmWeightName(matrix+".weight")&&
        GpuFor(d).DenseWeightTransposed();
    if(tn) {
      Require(gpu::GemvTransposedWorkspaceBytes(std::int64_t(t.shape[0]))<=s.gemv_ws.size,
          "gemv workspace overflow");
      GpuFor(d).Run(Op::kGemvTn,{t.ptr,x,out,s.gemv_ws.ptr()},
          {std::int64_t(t.shape[0]),std::int64_t(t.shape[1])});
    } else {
      GpuFor(d).Run(Op::kGemv,{t.ptr,x,out,nullptr},
          {std::int64_t(t.shape[0]),std::int64_t(t.shape[1])});
    }
  }
  void Gemm(Device d,Scratch& s,const std::string& matrix,void* x,void* out,
            std::size_t batch) const {
    const auto& t=weights->At(matrix+".weight");
    Require(t.device==d&&t.type==Dtype::kBF16&&t.shape.size()==2,"invalid matrix: "+matrix);
    const auto cols=t.shape[1];
    const auto* scales=weights->Find(matrix+".qscale_weight");
    const bool quantized=scales&&options.mxfp8_rounding;
    const bool tn=options.mxfp8_rounding&&DenseGemmWeightName(matrix+".weight")&&
        GpuFor(d).DenseWeightTransposed();
    if(quantized) {
      Require(scales->device==d&&scales->type==Dtype::kF32&&
              cols%32==0&&scales->shape.size()==2&&scales->shape[0]==t.shape[0]&&
              scales->shape[1]==cols/32,"invalid scale: "+matrix);
    }
    if(d==Device::kRocm&&batch<=kSmallGemvBatch) {
      Require(batch*cols<=s.quant.size/sizeof(float),"batch quant scratch overflow");
      if(quantized) {
        Quant(GpuFor(d),x,s.quant.ptr(),batch*cols);
        x=s.quant.ptr();
      }
      if(tn) {
        Require(gpu::GemvTransposedBatchWorkspaceBytes(std::int64_t(t.shape[0]),int(batch))<=
                    s.gemv_ws.size,"gemv batch workspace overflow");
        GpuFor(d).Run(Op::kGemvTnBatch,{t.ptr,x,out,s.gemv_ws.ptr()},
            {std::int64_t(t.shape[0]),std::int64_t(cols),std::int64_t(batch)});
      } else {
        GpuFor(d).Run(Op::kGemvBatch,{t.ptr,x,out,nullptr},
            {std::int64_t(t.shape[0]),std::int64_t(cols),std::int64_t(batch)});
      }
      return;
    }
    Require(batch*cols<=s.xbf16.size/2,"batch bf16 scratch overflow");
    if(quantized) {
      GpuFor(d).Run(Op::kQuantCastBf16,{x,s.xbf16.ptr()},
          {std::int64_t(batch*cols)});
    } else {
      GpuFor(d).Run(Op::kCastBf16,{x,s.xbf16.ptr()},{std::int64_t(batch*cols)});
    }
    GpuFor(d).Run(tn?Op::kGemmTn:Op::kGemm,
        {t.ptr,s.xbf16.ptr(),out,nullptr},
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
    GpuFor(d).Run(Op::kReadNorm,{s.residual.ptr(),W(reader,d),W(norm+".weight",d),out},
        {std::int64_t(c.dim),std::int64_t(c.residuals),std::int64_t(batch)},
        {float(c.norm_eps)});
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
    g.ProfileMark(kProfGdpGemm);
    Gemv(d,s,a+"wq",s.x.ptr(),s.q.ptr());
    Gemv(d,s,a+"wk",s.x.ptr(),s.k.ptr());
    Gemv(d,s,a+"wv",s.x.ptr(),s.v.ptr());
    Gemv(d,s,a+"wo_gate",s.x.ptr(),s.gate.ptr());
    Gemv(d,s,a+"w_decay",s.x.ptr(),s.decay.ptr());
    Gemv(d,s,a+"w_beta",s.x.ptr(),s.beta.ptr());
    g.ProfileMark(kProfGdpConv);
    g.Run(Op::kConv,{s.q.ptr(),W(a+"q_conv1d.weight",d),state.history_q.ptr()},
          {std::int64_t(q),std::int64_t(c.conv)});
    g.Run(Op::kConv,{s.k.ptr(),W(a+"k_conv1d.weight",d),state.history_k.ptr()},
          {std::int64_t(q*h),std::int64_t(c.conv)});
    g.Run(Op::kConv,{s.v.ptr(),W(a+"v_conv1d.weight",d),state.history_v.ptr()},
          {std::int64_t(v*h),std::int64_t(c.conv)});
    g.ProfileMark(kProfGdpNorm);
    g.Run(Op::kNorm,{s.q.ptr(),s.q.ptr()},{std::int64_t(c.gdp_qk_dim),std::int64_t(c.gdp_qk_heads),2},{1e-6f});
    g.Run(Op::kNorm,{s.k.ptr(),s.k.ptr()},{std::int64_t(c.gdp_qk_dim),std::int64_t(c.gdp_qk_heads*h),2},{1e-6f});
    g.ProfileMark(kProfGdpRecur);
    g.Run(Op::kGdp,{s.q.ptr(),s.k.ptr(),s.v.ptr(),s.beta.ptr(),s.decay.ptr(),
        s.mix.ptr(),state.gdp.ptr(),W(a+"decay.A_log",d),W(a+"decay.dt_bias",d)},
        {std::int64_t(c.gdp_qk_dim),std::int64_t(c.gdp_v_dim),std::int64_t(h),std::int64_t(c.gdp_v_heads)});
    g.ProfileMark(kProfGdpGated);
    g.Run(Op::kGatedRms,{s.mix.ptr(),s.gate.ptr(),W(a+"o_norm.weight",d)},
        {std::int64_t(c.gdp_v_dim),std::int64_t(c.gdp_v_heads)},{float(c.norm_eps)});
    g.ProfileMark(kProfGdpGemm);
    Gemv(d,s,a+"wo",s.mix.ptr(),s.update.ptr());
  }
  void SparseMqa(const Layer& l,LayerState& state,Scratch& s,std::size_t position) const {
    const auto d=l.device;const auto& g=GpuFor(d);const auto a=l.p+"attention.";
    const auto ix=a+"indexer.";
    const auto len=position+1, selected=std::min(len,c.topk);
    g.ProfileMark(kProfSparseProj);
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
    g.ProfileMark(kProfSparseIndex);
    g.Run(Op::kIndexScore,{s.iq.ptr(),s.iw.ptr(),state.index.ptr(),s.scores.ptr(),s.ids.ptr()},
        {std::int64_t(c.index_heads),std::int64_t(c.index_dim),kIndexRow,std::int64_t(len)});
    const Buffer* indices=&s.ids;
    if(len>c.topk) {
      g.Sort(len,s.sort_work,s.scores,s.sorted,s.ids,s.sorted_ids);indices=&s.sorted_ids;
    }
    g.ProfileMark(kProfSparseAttn);
    g.Run(Op::kAttentionScore,{s.q.ptr(),state.kv.ptr(),indices->ptr(),s.attn_scores.ptr()},
        {std::int64_t(c.head_dim),std::int64_t(selected),kKvRow,std::int64_t(c.heads)});
    g.Run(Op::kSoftmax,{s.attn_scores.ptr()},{std::int64_t(selected),std::int64_t(c.heads)});
    g.Run(Op::kAttentionValue,{s.attn_scores.ptr(),state.kv.ptr(),indices->ptr(),s.mix.ptr()},
        {std::int64_t(c.head_dim),std::int64_t(selected),kKvRow,std::int64_t(c.heads)});
    g.ProfileMark(kProfSparseProj);
    Gemv(d,s,a+"wo",s.mix.ptr(),s.update.ptr());
  }
  void Dense(const Layer& l,Scratch& s,const std::string& p,std::size_t width) const {
    GpuFor(l.device).ProfileMark(kProfMoeDense);
    Gemv(l.device,s,p+"w1",s.x.ptr(),s.hidden.ptr());
    GpuFor(l.device).Run(Op::kRelu2,{s.hidden.ptr()},{std::int64_t(width)},{float(c.relu_clamp)});
    Gemv(l.device,s,p+"w2",s.hidden.ptr(),s.update.ptr());
  }
  void Moe(const Layer& l,Scratch& s) const {
    const auto d=l.device;const auto& g=GpuFor(d);const auto& p=l.f;
    g.ProfileMark(kProfMoeRoute);
    Gemv(d,s,p+"gate",s.shortcut.ptr(),s.route_logits.ptr());
    g.Run(Op::kRoute,{s.route_logits.ptr(),W(p+"router_biases",d),
        s.route_ids.ptr(),s.route_weights.ptr()},
        {std::int64_t(c.experts),std::int64_t(c.active_experts),1},{float(c.routed_scale)});
    g.ProfileMark(kProfMoeDense);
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
    const auto& pg=GpuFor(l.device);
    pg.ProfileMark(kProfReadWrite);
    if(l.block.ffn==Ffn::kMoe)
      Read(l.device,s,l.f+"shortcut_moe_reader.read_logit",l.f+"shortcut_moe_pre_norm",s.shortcut.ptr());
    Read(l.device,s,l.p+"attention_connection.reader.read_logit",l.p+"attention_norm",s.x.ptr());
    if(l.block.mixer==Mixer::kGdp)Gdp(l,state,s);else SparseMqa(l,state,s,pos);
    pg.ProfileMark(kProfReadWrite);
    Write(l.device,s,l.p+"attention_connection");
    if(l.block.ffn==Ffn::kNone)return;
    pg.ProfileMark(kProfReadWrite);
    Read(l.device,s,l.f+"ffn_connection.reader.read_logit",l.f+"ffn_norm",s.x.ptr());
    if(l.block.ffn==Ffn::kDense)Dense(l,s,l.f+"ffn.ffn.",c.dense_dim);else Moe(l,s);
    pg.ProfileMark(kProfReadWrite);
    Write(l.device,s,l.f+"ffn_connection");
  }
  void GdpBatch(const Layer& l,LayerState& state,Scratch& s,std::size_t B) const {
    const auto d=l.device;const auto& g=GpuFor(d);const auto a=l.p+"attention.";
    const auto q=c.gdp_qk_heads*c.gdp_qk_dim,v=c.gdp_v_heads*c.gdp_v_dim,h=c.householder;
    g.ProfileMark(kProfGdpGemm);
    Gemm(d,s,a+"wq",s.x.ptr(),s.q.ptr(),B);
    Gemm(d,s,a+"wk",s.x.ptr(),s.k.ptr(),B);
    Gemm(d,s,a+"wv",s.x.ptr(),s.v.ptr(),B);
    Gemm(d,s,a+"wo_gate",s.x.ptr(),s.gate.ptr(),B);
    Gemm(d,s,a+"w_decay",s.x.ptr(),s.decay.ptr(),B);
    Gemm(d,s,a+"w_beta",s.x.ptr(),s.beta.ptr(),B);
    g.ProfileMark(kProfGdpConv);
    g.Run(Op::kConvBatch,{s.q.ptr(),W(a+"q_conv1d.weight",d),state.history_q.ptr()},
        {std::int64_t(q),std::int64_t(c.conv),std::int64_t(B)});
    g.Run(Op::kConvBatch,{s.k.ptr(),W(a+"k_conv1d.weight",d),state.history_k.ptr()},
        {std::int64_t(q*h),std::int64_t(c.conv),std::int64_t(B)});
    g.Run(Op::kConvBatch,{s.v.ptr(),W(a+"v_conv1d.weight",d),state.history_v.ptr()},
        {std::int64_t(v*h),std::int64_t(c.conv),std::int64_t(B)});
    g.ProfileMark(kProfGdpNorm);
    g.Run(Op::kNorm,{s.q.ptr(),s.q.ptr()},
        {std::int64_t(c.gdp_qk_dim),std::int64_t(B*c.gdp_qk_heads),2},{1e-6f});
    g.Run(Op::kNorm,{s.k.ptr(),s.k.ptr()},
        {std::int64_t(c.gdp_qk_dim),std::int64_t(B*c.gdp_qk_heads*h),2},{1e-6f});
    g.ProfileMark(kProfGdpRecur);
    g.Run(Op::kGdpChunk,{s.q.ptr(),s.k.ptr(),s.v.ptr(),s.beta.ptr(),s.decay.ptr(),
        s.mix.ptr(),state.gdp.ptr(),W(a+"decay.A_log",d),W(a+"decay.dt_bias",d)},
        {std::int64_t(c.gdp_qk_dim),std::int64_t(c.gdp_v_dim),std::int64_t(h),
         std::int64_t(c.gdp_v_heads),std::int64_t(B)});
    g.ProfileMark(kProfGdpGated);
    g.Run(Op::kGatedRmsBatch,{s.mix.ptr(),s.gate.ptr(),W(a+"o_norm.weight",d)},
        {std::int64_t(c.gdp_v_dim),std::int64_t(c.gdp_v_heads),std::int64_t(B)},
        {float(c.norm_eps)});
    g.ProfileMark(kProfGdpGemm);
    Gemm(d,s,a+"wo",s.mix.ptr(),s.update.ptr(),B);
  }
  void SparseMqaBatch(const Layer& l,LayerState& state,Scratch& s,
                      std::size_t pos,std::size_t B) const {
    const auto d=l.device;const auto& g=GpuFor(d);const auto a=l.p+"attention.";
    const auto ix=a+"indexer.";
    g.ProfileMark(kProfSparseProj);
    Gemm(d,s,a+"wq",s.x.ptr(),s.q.ptr(),B);
    Gemm(d,s,a+"wk",s.x.ptr(),s.k.ptr(),B);
    Gemm(d,s,a+"wv",s.x.ptr(),s.v.ptr(),B);
    Norm(d,s.x.ptr(),s.ik.ptr(),c.dim,ix+"q_input_norm",true,1e-6f,B);
    Gemm(d,s,ix+"wq_b",s.ik.ptr(),s.iq.ptr(),B);
    Gemm(d,s,ix+"wk",s.x.ptr(),s.ik.ptr(),B);
    Gemm(d,s,ix+"weights_proj",s.x.ptr(),s.iw.ptr(),B);
    Norm(d,s.ik.ptr(),s.ik.ptr(),c.index_dim,ix+"k_norm",true,1e-6f,B);
    Quant(g,s.iq.ptr(),s.iq.ptr(),B*c.index_heads*c.index_dim,128,1e-10f);
    g.ProfileMark(kProfSparseIndex);
    g.Run(Op::kCacheWrite,{s.k.ptr(),s.v.ptr(),state.kv.ptr()},
        {std::int64_t(c.head_dim),2,kKvRow,0,std::int64_t(B),std::int64_t(pos)});
    g.Run(Op::kCacheWrite,{s.ik.ptr(),nullptr,state.index.ptr()},
        {std::int64_t(c.index_dim),1,kIndexRow,0,std::int64_t(B),std::int64_t(pos)},
        {1e-10f});
    g.Run(Op::kIndexScoreBatch,
        {s.iq.ptr(),s.iw.ptr(),state.index.ptr(),s.scores_batch.ptr()},
        {std::int64_t(c.index_heads),std::int64_t(c.index_dim),kIndexRow,
         std::int64_t(s.score_stride),std::int64_t(B),std::int64_t(pos)});
    if(pos+B>c.topk) {
      g.Run(Op::kTopKBatch,{s.scores_batch.ptr(),s.selected_ids.ptr()},
          {std::int64_t(c.topk),std::int64_t(s.score_stride),std::int64_t(B),
           std::int64_t(pos)});
    }
    g.ProfileMark(kProfSparseAttn);
    g.Run(Op::kAttentionBatch,
        {s.q.ptr(),state.kv.ptr(),s.selected_ids.ptr(),s.mix.ptr()},
        {std::int64_t(c.head_dim),kKvRow,std::int64_t(c.heads),std::int64_t(B),
         std::int64_t(pos),std::int64_t(c.topk)});
    g.ProfileMark(kProfSparseProj);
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
    g.ProfileMark(kProfMoeRoute);
    Gemm(d,s,p+"gate",s.shortcut.ptr(),s.route_logits.ptr(),B);
    g.Run(Op::kRoute,{s.route_logits.ptr(),W(p+"router_biases",d),
        s.route_ids.ptr(),s.route_weights.ptr()},
        {std::int64_t(c.experts),std::int64_t(c.active_experts),std::int64_t(B)},
        {float(c.routed_scale)});
    g.ProfileMark(kProfMoeDense);
    Gemm(d,s,p+"routed_expert_down_proj",s.shortcut.ptr(),s.latent.ptr(),B);
    auto* latent=s.latent.ptr();
    if(options.mxfp8_rounding) {
      Quant(g,latent,s.quant.ptr(),B*c.latent);
      latent=s.quant.ptr();
    }
    const bool use_grouped=s.grouped_ws.owner&&
        ((d==Device::kRocm&&B>kMaxBatchTokens)||(d==Device::kCuda&&B>1));
    if(use_grouped) {
      g.ProfileMark(kProfMoeGrouped);
      gpu::GroupedMoeCall call{};
      call.experts=static_cast<const gpu::ExpertPtrs*>(l.experts.ptr());
      call.route_ids=static_cast<const int*>(s.route_ids.ptr());
      call.route_weights=static_cast<const float*>(s.route_weights.ptr());
      call.latent_in=static_cast<const float*>(latent);
      call.latent_out=static_cast<float*>(s.latent.ptr());
      call.workspace=s.grouped_ws.ptr();
      call.B=std::int64_t(B);
      call.topk=std::int64_t(c.active_experts);
      call.expert_count=std::int64_t(c.experts);
      call.latent=std::int64_t(c.latent);
      call.expert_dim=std::int64_t(c.expert_dim);
      call.relu_clamp=float(c.relu_clamp);
      call.mxfp8_rounding=options.mxfp8_rounding?1:0;
      g.GroupedMoe(call);
      g.ProfileMark(kProfMoeDense);
    } else {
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
    }
    Norm(d,s.latent.ptr(),s.latent.ptr(),c.latent,p+"routed_expert_norm",false,0.f,B);
    Gemm(d,s,p+"routed_expert_up_proj",s.latent.ptr(),s.routed.ptr(),B);
    DenseBatch(l,s,p+"shared_experts.",c.expert_dim,B);
    g.Run(Op::kAdd,{s.update.ptr(),s.routed.ptr()},{std::int64_t(c.dim*B)});
  }
  void StepLayerBatch(const Layer& l,LayerState& state,Scratch& s,
                      std::size_t pos,std::size_t B) const {
    const auto& pg=GpuFor(l.device);
    pg.ProfileMark(kProfReadWrite);
    if(l.block.ffn==Ffn::kMoe)
      ReadBatch(l.device,s,l.f+"shortcut_moe_reader.read_logit",
                l.f+"shortcut_moe_pre_norm",s.shortcut.ptr(),B);
    ReadBatch(l.device,s,l.p+"attention_connection.reader.read_logit",
              l.p+"attention_norm",s.x.ptr(),B);
    pg.ProfileMark(l.block.mixer==Mixer::kGdp?kProfGdpGemm:kProfSparse);
    if(l.block.mixer==Mixer::kGdp)GdpBatch(l,state,s,B);
    else SparseMqaBatch(l,state,s,pos,B);
    pg.ProfileMark(kProfReadWrite);
    WriteBatch(l.device,s,l.p+"attention_connection",B);
    if(l.block.ffn==Ffn::kNone)return;
    pg.ProfileMark(kProfReadWrite);
    ReadBatch(l.device,s,l.f+"ffn_connection.reader.read_logit",
              l.f+"ffn_norm",s.x.ptr(),B);
    if(l.block.ffn==Ffn::kDense) {
      pg.ProfileMark(kProfMoeDense);
      DenseBatch(l,s,l.f+"ffn.ffn.",c.dense_dim,B);
    } else MoeBatch(l,s,B);
    pg.ProfileMark(kProfReadWrite);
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
  struct BatchTx {
    bool active=false;
    std::size_t start{};
    std::vector<std::uint32_t> tokens;
    std::vector<float> hidden;
    std::vector<float> saved_pending_hidden;
    std::size_t saved_pending_position{};
    bool saved_pending_valid{false};
    bool saved_pending_written{false};
    std::uint32_t saved_pending_written_token{};
    std::size_t saved_pending_written_position{};
    bool saved_mtp_prefix_valid{true};
    bool mtp_row_saved{false};
    std::vector<std::uint8_t> mtp_row;
    std::vector<Buffer> gdp_snap;
    std::vector<Buffer> kv_snap;
    std::vector<Buffer> index_snap;
  };
  BatchTx tx;
  explicit Impl(std::shared_ptr<ForwardModel> m):parent(std::move(m)) {
    auto& model=*parent->impl_;
    const auto& c=model.c;
    const auto batch_capacity=std::max(model.options.prefill_chunk_tokens,kMaxBatchTokens);
    boundary.resize(batch_capacity*c.dim*c.residuals*sizeof(float));
    final_hidden.assign(c.dim,0.f);
    pending_hidden.assign(c.dim,0.f);
    hidden_batch.resize(batch_capacity*c.dim);
    if(model.mtp) mtp=model.mtp->NewSession();
    for(unsigned i=0;i<2;++i)if(model.gpu[i]) {
      auto d=i==0?Device::kRocm:Device::kCuda;
      scratch[i]=std::make_unique<Scratch>(*model.gpu[i],c,model.options.context,batch_capacity,model.Sparse(d),model.output==d);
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
    tx.gdp_snap.resize(states.size());
    tx.kv_snap.resize(states.size());
    tx.index_snap.resize(states.size());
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
  std::size_t SnapshotBytes(bool private_only=false) const {
    std::size_t total=16;
    for(const auto& state:states) {
      if(state.gdp.owner) {
        total+=state.history_q.size+state.history_k.size+state.history_v.size+state.gdp.size;
      } else if(!private_only) {
        total+=state.kv.size+state.index.size;
      }
    }
    if(mtp) total+=(private_only?MtpSession::kRowBytes:mtp->StateBytes())+64+2*parent->impl_->c.dim*sizeof(float);
    return total;
  }
  void CaptureSnapshotPiece(std::size_t start, std::span<std::uint8_t> output, bool private_only=false) {
    auto& model=*parent->impl_;
    std::scoped_lock lock(model.mutex);
    const auto expected=SnapshotBytes(private_only);
    Require(!tx.active&&valid,"cannot capture tentative state");
    Require(start<=expected && output.size()<=expected-start,"snapshot piece outside state");
    for(const auto& g:model.gpu)if(g)g->Sync();
    const std::size_t end=start+output.size();
    std::size_t offset=0;
    const auto piece=[&](std::size_t bytes,auto&& copy) {
      const auto lo=std::max(start,offset),hi=std::min(end,offset+bytes);
      if(lo<hi) copy(lo-offset,output.subspan(lo-start,hi-lo));
      offset+=bytes;
    };
    const auto write=[&](const void* data,std::size_t bytes) {
      piece(bytes,[&](std::size_t at,std::span<std::uint8_t> out) {
        std::memcpy(out.data(),static_cast<const std::uint8_t*>(data)+at,out.size());
      });
    };
    const std::uint64_t header[2]={pos,expected};
    write(header,sizeof header);
    for(std::size_t i=0;i<states.size();++i) {
      auto& state=states[i];
      const auto& gpu=model.GpuFor(model.layers[i].device);
      const auto copy=[&](const Buffer& buffer) {
        Require(bool(buffer.owner),"missing snapshot buffer");
        piece(buffer.size,[&](std::size_t at,std::span<std::uint8_t> out) {
          gpu.DownloadAt(buffer,at,out);
        });
      };
      if(state.gdp.owner) {
        copy(state.history_q);copy(state.history_k);copy(state.history_v);copy(state.gdp);
      } else if(!private_only) {
        copy(state.kv);copy(state.index);
      }
    }
    if(mtp) {
      if(private_only) {
        // The row for the next token is mutable until the token is committed.
        // Keep it private only if a draft has already written it.
        piece(MtpSession::kRowBytes,[&](std::size_t at,std::span<std::uint8_t> out) {
          std::array<std::uint8_t,MtpSession::kRowBytes> row{};
          if(pending_written) mtp->CaptureRow(pending_written_position,row);
          std::memcpy(out.data(),row.data()+at,out.size());
        });
      } else {
        piece(mtp->StateBytes(),[&](std::size_t at,std::span<std::uint8_t> out) {
          mtp->CaptureSnapshotPiece(at,out);
        });
      }
      const std::uint64_t meta[8]={
          0x4d54504d45544131ull,pending_position,pending_valid?1ull:0ull,
          pending_written?1ull:0ull,pending_written_token,pending_written_position,
          mtp_prefix_valid?1ull:0ull,final_hidden.size()};
      write(meta,sizeof meta);
      write(final_hidden.data(),final_hidden.size()*sizeof(float));
      write(pending_hidden.data(),pending_hidden.size()*sizeof(float));
    }
    Require(offset==expected,"snapshot incomplete");
  }
  void RestoreSnapshot(const std::uint8_t* data,std::size_t size, bool private_only=false) {
    auto& model=*parent->impl_;
    std::scoped_lock lock(model.mutex);
    auto& c=model.c;
    std::uint64_t restored_position{};
    std::uint64_t total{};
    Require(size>=16,"snapshot too small");
    std::memcpy(&restored_position,data,8);
    std::memcpy(&total,data+8,8);
    Require(total==size && size==SnapshotBytes(private_only),"invalid snapshot header");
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
      } else if(!private_only) {
        copy(state.kv);copy(state.index);
      }
    }
    if(mtp) {
      const auto mtp_bytes=private_only?MtpSession::kRowBytes:mtp->StateBytes();
      Require(mtp_bytes<=size-offset,"snapshot MTP overflow");
      const auto mtp_data=std::span<const std::uint8_t>(data+offset,mtp_bytes);
      if(!private_only) mtp->RestoreSnapshot(mtp_data);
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
      if(pending_written) {
        Require(pending_written_position<restored_position,"snapshot written position invalid");
        if(private_only) {
          Require(pending_written_position+1==restored_position,"invalid MTP frontier");
          mtp->RestoreRow(pending_written_position,mtp_data);
        }
      }
    } else {
      final_hidden.assign(c.dim,0.f);
      pending_valid=false;
      pending_written=false;
      mtp_prefix_valid=(restored_position==0);
    }
    Require(offset==size,"snapshot incomplete");
    for(const auto& g:model.gpu)if(g)g->Sync();
    pos=static_cast<std::size_t>(restored_position);
    tx.active=false;
    valid=true;
  }
  struct RowBuffer {
    std::size_t layer, row_bytes;
    bool index;
  };
  RowBuffer FindRowBuffer(std::size_t component) const {
    for(std::size_t i=0;i<states.size();++i) {
      if(!states[i].kv.owner) continue;
      if(component<2) return {i,component?kIndexRow:kKvRow,component!=0};
      component-=2;
    }
    if(mtp&&component<2)
      return {states.size(),component?kIndexRow:kKvRow,component!=0};
    throw std::out_of_range("unknown cache row component");
  }
  std::size_t CacheRows(std::size_t component) const {
    const auto row=FindRowBuffer(component);
    // MTP row P consumes token P+1, so the final target row is not immutable.
    return row.layer<states.size()?pos:(mtp_prefix_valid&&pos?pos-1:0);
  }
  template<class Byte>
  void TransferCacheRows(std::size_t component,std::size_t first,std::span<Byte> bytes) {
    auto& model=*parent->impl_;
    std::scoped_lock lock(model.mutex);
    const auto row=FindRowBuffer(component);
    const auto limit=std::is_const_v<Byte>?model.options.context:CacheRows(component);
    Require(bytes.size()%row.row_bytes==0&&first<=limit&&
            bytes.size()/row.row_bytes<=limit-first,"cache rows outside frontier");
    if constexpr(!std::is_const_v<Byte>)
      Require(valid&&!tx.active,"cannot capture tentative rows");
    const auto offset=first*row.row_bytes;
    if(row.layer==states.size()) {
      const auto at=offset+(row.index?model.options.context*kKvRow:0);
      if constexpr(std::is_const_v<Byte>) mtp->RestoreSnapshotPiece(at,bytes);
      else mtp->CaptureSnapshotPiece(at,bytes);
    } else {
      const auto& gpu=model.GpuFor(model.layers[row.layer].device);
      const auto& state=states[row.layer];
      const auto& buffer=row.index?state.index:state.kv;
      if constexpr(std::is_const_v<Byte>) gpu.UploadAt(buffer,offset,bytes);
      else {
        gpu.Sync();
        gpu.DownloadAt(buffer,offset,bytes);
      }
      gpu.Sync();
    }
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
    pos=0;tx.active=false;valid=true;
  }
  void RunBatchCore(std::span<const std::uint32_t> tokens, std::size_t start,
                    bool want_logits, ForwardBatchResult& out) {
    auto& model=*parent->impl_;
    const auto& c=model.c;
    const auto B=tokens.size();
    auto current=model.input;
    auto& start_scratch=S(current);
    if(B==1) {
      model.GpuFor(current).Run(Op::kEmbed,
          {model.W("tok_embeddings.weight",current),start_scratch.residual.ptr()},
          {std::int64_t(c.dim),std::int64_t(c.residuals),tokens[0]});
      for(std::size_t i=0;i<model.layers.size();++i) {
        const auto& l=model.layers[i];
        Transfer(current,l.device);current=l.device;
        model.StepLayer(l,states[i],S(current),start);
      }
      Transfer(current,model.output);current=model.output;
      auto& s=S(current);
      model.Read(current,s,"wide_residual_readout.read_logit","norm",s.x.ptr());
      out.tokens.assign(tokens.begin(),tokens.end());
      out.hidden.resize(c.dim);
      model.GpuFor(current).Download(s.x,
          MutableBytes(out.hidden.data(),out.hidden.size()*sizeof(float)));
      if(want_logits) {
        model.Gemv(current,s,"output",s.x.ptr(),s.logits.ptr());
        out.logits.resize(c.vocab);
        model.GpuFor(current).Download(s.logits,
            MutableBytes(out.logits.data(),out.logits.size()*sizeof(float)));
      } else out.logits.clear();
      return;
    }
    for(std::size_t t=0;t<B;++t) {
      model.GpuFor(current).Run(Op::kEmbed,
          {model.W("tok_embeddings.weight",current),
           FloatAt(start_scratch.residual.ptr(),t*c.dim*c.residuals)},
          {std::int64_t(c.dim),std::int64_t(c.residuals),tokens[t]});
    }
    for(std::size_t i=0;i<model.layers.size();++i) {
      const auto& l=model.layers[i];
      Transfer(current,l.device,B);current=l.device;
      model.StepLayerBatch(l,states[i],S(current),start,B);
    }
    Transfer(current,model.output,B);current=model.output;
    auto& s=S(current);
    model.ReadBatch(current,s,"wide_residual_readout.read_logit","norm",
                    s.x.ptr(),B);
    out.tokens.assign(tokens.begin(),tokens.end());
    out.hidden.resize(B*c.dim);
    model.GpuFor(current).Download(s.x,
        MutableBytes(out.hidden.data(),out.hidden.size()*sizeof(float)));
    if(want_logits) {
      model.Gemm(current,s,"output",s.x.ptr(),s.logits.ptr(),B);
      out.logits.resize(B*c.vocab);
      model.GpuFor(current).Download(s.logits,
          MutableBytes(out.logits.data(),out.logits.size()*sizeof(float)));
    } else out.logits.clear();
  }
  void SaveTargetCheckpoint(std::size_t start, std::size_t B) {
    auto& model=*parent->impl_;
    for(const auto& g:model.gpu) if(g) g->Sync();
    for(std::size_t i=0;i<states.size();++i) {
      auto& state=states[i];
      const auto& gpu=model.GpuFor(model.layers[i].device);
      if(state.gdp.owner) {
        const std::array<const Buffer*,4> buffers={
            &state.history_q,&state.history_k,&state.history_v,&state.gdp};
        std::size_t total=0;
        for(const auto* b:buffers) total+=b->size;
        auto& snap=tx.gdp_snap[i];
        if(!snap.owner) snap=gpu.Alloc(total);
        std::size_t offset=0;
        for(const auto* b:buffers) {
          gpu.Copy(snap,offset,*b,0,b->size);
          offset+=b->size;
        }
      } else {
        auto& kv=tx.kv_snap[i];
        if(!kv.owner) kv=gpu.Alloc(kMaxBatchTokens*kKvRow);
        gpu.Copy(kv,0,state.kv,start*kKvRow,B*kKvRow);
        auto& ix=tx.index_snap[i];
        if(!ix.owner) ix=gpu.Alloc(kMaxBatchTokens*kIndexRow);
        gpu.Copy(ix,0,state.index,start*kIndexRow,B*kIndexRow);
      }
    }
  }
  void RestoreTargetCheckpoint(std::size_t start, std::size_t B) {
    auto& model=*parent->impl_;
    for(std::size_t i=0;i<states.size();++i) {
      auto& state=states[i];
      const auto& gpu=model.GpuFor(model.layers[i].device);
      if(state.gdp.owner) {
        const std::array<const Buffer*,4> buffers={
            &state.history_q,&state.history_k,&state.history_v,&state.gdp};
        const auto& snap=tx.gdp_snap[i];
        std::size_t offset=0;
        for(const auto* b:buffers) {
          gpu.Copy(*b,0,snap,offset,b->size);
          offset+=b->size;
        }
      } else {
        const auto& kv=tx.kv_snap[i];
        gpu.Copy(state.kv,start*kKvRow,kv,0,B*kKvRow);
        gpu.Copy(state.index,start*kIndexRow,tx.index_snap[i],0,B*kIndexRow);
      }
    }
    for(const auto& g:model.gpu) if(g) g->Sync();
  }
  void SavePendingMtp(std::size_t first_token) {
    auto& model=*parent->impl_;
    tx.saved_pending_hidden=pending_hidden;
    tx.saved_pending_position=pending_position;
    tx.saved_pending_valid=pending_valid;
    tx.saved_pending_written=pending_written;
    tx.saved_pending_written_token=pending_written_token;
    tx.saved_pending_written_position=pending_written_position;
    tx.saved_mtp_prefix_valid=mtp_prefix_valid;
    tx.mtp_row_saved=false;
    if(!(model.mtp&&mtp&&mtp_prefix_valid&&pending_valid)) return;
    Require(pending_position+1==pos,"MTP pending row mismatch");
    const bool cancels=pending_written&&pending_written_position==pending_position&&
        pending_written_token==first_token;
    if(cancels) return;
    Require(pending_position<model.options.context,
            "MTP pending row outside context");
    tx.mtp_row.resize(MtpSession::kRowBytes);
    mtp->CaptureRow(pending_position,tx.mtp_row);
    tx.mtp_row_saved=true;
  }
  void RestorePendingMtp() {
    auto& model=*parent->impl_;
    if(!(model.mtp&&mtp)) return;
    pending_hidden=tx.saved_pending_hidden;
    pending_position=tx.saved_pending_position;
    pending_valid=tx.saved_pending_valid;
    pending_written=tx.saved_pending_written;
    pending_written_token=tx.saved_pending_written_token;
    pending_written_position=tx.saved_pending_written_position;
    mtp_prefix_valid=tx.saved_mtp_prefix_valid;
    if(tx.mtp_row_saved)
      mtp->RestoreRow(tx.saved_pending_position,tx.mtp_row);
  }
  void SyncMtpCommit(std::size_t keep, std::size_t start) {
    auto& model=*parent->impl_;
    const auto& c=model.c;
    if(!(model.mtp&&mtp)) return;
    if(mtp_prefix_valid) {
      static_assert(kMaxBatchTokens <= MtpSession::kMaxPrefillBatch);
      if(keep>1) mtp->PrefillBatch(
          std::span<const float>(tx.hidden.data(),(keep-1)*c.dim),
          std::span<const std::uint32_t>(tx.tokens).subspan(1,keep-1),
          start,keep-1);
    }
    pending_hidden.assign(tx.hidden.begin()+(keep-1)*c.dim,
                          tx.hidden.begin()+keep*c.dim);
    pending_position=start+keep-1;
    pending_valid=true;
    pending_written=false;
  }
  ForwardBatchResult ForwardBatchAllLogits(
      std::span<const std::uint32_t> tokens, bool want_logits) {
    auto& model=*parent->impl_;
    std::scoped_lock lock(model.mutex);
    const auto& c=model.c;
    const bool prof=std::getenv("NEMOCHONK_PROFILE")!=nullptr;
    const auto prof_start=std::chrono::steady_clock::now();
    Require(!tx.active,"forward batch transaction already active");
    Require(valid&&pos<model.options.context,"invalid session position");
    Require(!tokens.empty()&&tokens.size()<=kMaxBatchTokens,
            "invalid forward batch size");
    Require(tokens.size()<=model.options.context-pos,"forward batch exceeds context");
    for(const auto token:tokens) Require(token<c.vocab,"invalid token");
    valid=false;
    tx.start=pos;
    tx.tokens.assign(tokens.begin(),tokens.end());
    if(prof) for(const auto& g:model.gpu) if(g) g->ProfileBegin();
    SavePendingMtp(tokens[0]);
    const auto after_pending=std::chrono::steady_clock::now();
    FillPendingMtp(tokens[0],tx.start);
    const auto after_fill=std::chrono::steady_clock::now();
    SaveTargetCheckpoint(tx.start,tokens.size());
    const auto after_checkpoint=std::chrono::steady_clock::now();
    ForwardBatchResult result;
    RunBatchCore(tokens,tx.start,want_logits,result);
    const auto after_core=std::chrono::steady_clock::now();
    if(prof) {
      const auto ms=[](auto a,auto b){
        return std::chrono::duration<double,std::milli>(b-a).count();
      };
      for(const auto& g:model.gpu) if(g) g->ProfileFinish("verify",tokens.size(),tokens.size());
      std::fprintf(stderr,
          "NemoChonk batch profile label=verify tokens=%zu pending_ms=%.3f fill_ms=%.3f checkpoint_ms=%.3f core_ms=%.3f total_ms=%.3f\n",
          tokens.size(),ms(prof_start,after_pending),ms(after_pending,after_fill),
          ms(after_fill,after_checkpoint),ms(after_checkpoint,after_core),
          ms(prof_start,after_core));
      std::fflush(stderr);
    }
    tx.hidden=result.hidden;
    tx.active=true;
    return result;
  }
  void CommitPrefix(std::size_t keep) {
    auto& model=*parent->impl_;
    std::scoped_lock lock(model.mutex);
    const auto& c=model.c;
    const bool prof=std::getenv("NEMOCHONK_PROFILE")!=nullptr;
    const auto prof_start=std::chrono::steady_clock::now();
    Require(tx.active,"no active forward batch transaction");
    Require(keep<=tx.tokens.size(),"commit prefix exceeds batch");
    const auto start=tx.start;
    const auto B=tx.tokens.size();
    if(keep==0) {
      RestoreTargetCheckpoint(start,B);
      RestorePendingMtp();
      pos=start;
      valid=true;
      tx.active=false;
      return;
    }
    auto after_restore=prof_start;
    auto after_replay=prof_start;
    if(keep<B) {
      RestoreTargetCheckpoint(start,B);
      after_restore=std::chrono::steady_clock::now();
      if(prof) for(const auto& g:model.gpu) if(g) g->ProfileBegin();
      ForwardBatchResult replay;
      RunBatchCore(std::span<const std::uint32_t>(tx.tokens.data(),keep),
                   start,false,replay);
      after_replay=std::chrono::steady_clock::now();
      if(prof) {
        const auto ms=[](auto a,auto b){
          return std::chrono::duration<double,std::milli>(b-a).count();
        };
        for(const auto& g:model.gpu) if(g) g->ProfileFinish("replay",keep,B);
        std::fprintf(stderr,
            "NemoChonk batch profile label=replay keep=%zu batch=%zu restore_ms=%.3f replay_ms=%.3f\n",
            keep,B,ms(prof_start,after_restore),ms(after_restore,after_replay));
        std::fflush(stderr);
      }
      tx.hidden=std::move(replay.hidden);
    }
    SyncMtpCommit(keep,start);
    final_hidden.assign(tx.hidden.begin()+(keep-1)*c.dim,
                        tx.hidden.begin()+keep*c.dim);
    pos=start+keep;
    valid=true;
    tx.active=false;
    if(prof) {
      const auto ms=std::chrono::duration<double,std::milli>(
          std::chrono::steady_clock::now()-prof_start).count();
      std::fprintf(stderr,
          "NemoChonk batch profile label=commit keep=%zu batch=%zu total_ms=%.3f\n",
          keep,B,ms);
      std::fflush(stderr);
    }
  }
  void RollbackBatch() {
    auto& model=*parent->impl_;
    std::scoped_lock lock(model.mutex);
    Require(tx.active,"no active forward batch transaction");
    const auto start=tx.start;
    RestoreTargetCheckpoint(start,tx.tokens.size());
    RestorePendingMtp();
    pos=start;
    valid=true;
    tx.active=false;
  }
  std::vector<float> Advance(std::uint32_t token,bool want_logits) {
    auto& model=*parent->impl_;
    std::scoped_lock lock(model.mutex);
    const auto& c=model.c;
    const bool prof=std::getenv("NEMOCHONK_PROFILE")!=nullptr;
    const auto profile_start=std::chrono::steady_clock::now();
    if(prof) for(const auto& g:model.gpu) if(g) g->ProfileBegin();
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
    ++pos;valid=true;
    if(prof) {
      for(const auto& g:model.gpu) if(g) g->ProfileFinish("advance",current_position,1);
      const auto ms=std::chrono::duration<double,std::milli>(
          std::chrono::steady_clock::now()-profile_start).count();
      std::fprintf(stderr,"NemoChonk decode profile advance position=%zu ms=%.3f\n",
                   current_position,ms);
      std::fflush(stderr);
    }
    return logits;
  }
  std::vector<float> Prefill(std::span<const std::uint32_t> tokens,bool want_logits,
      std::span<const ForwardEmbeddingOverride> overrides={},
      const ForwardSession::PrefillProgress& progress={}) {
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
    std::size_t chunk_index=0;
    if(progress)progress(0);
    while(done<tokens.size()) {
      const auto B=std::min(model.options.prefill_chunk_tokens,tokens.size()-done);
      const bool final_chunk=done+B==tokens.size();
      for(const auto& g:model.gpu) if(g) g->ProfileBegin();
      const auto chunk_start=std::chrono::steady_clock::now();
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
        model.GpuFor(current).ProfileMark(kProfOutput);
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
          model.GpuFor(current).ProfileMark(kProfMtp);
          // The MTP cache-only workspace is bounded independently of trunk
          // chunk size; all but the final trunk row have known shifted tokens.
          for(std::size_t t=0;t+1<B;) {
            const auto rows=std::min(MtpSession::kMaxPrefillBatch,B-1-t);
            mtp->PrefillBatch(
                std::span<const float>(hidden_batch.data()+t*c.dim,rows*c.dim),
                tokens.subspan(done+t+1,rows),pos+done+t,rows);
            t+=rows;
          }
          std::copy(hidden_batch.begin()+(B-1)*c.dim,hidden_batch.end(),
                    pending_hidden.begin());
          pending_position=pos+done+B-1;
          pending_valid=true;
          pending_written=false;
        }
      } else model.GpuFor(current).Sync();
      const auto chunk_ms=std::chrono::duration<double,std::milli>(
          std::chrono::steady_clock::now()-chunk_start).count();
      for(const auto& g:model.gpu) if(g) g->ProfileFinish("prefill",chunk_index,B);
      if(std::getenv("NEMOCHONK_PROFILE")!=nullptr)
        std::fprintf(stderr,"NemoChonk profile chunk=%zu tokens=%zu chunk_wall_ms=%.3f tok_s=%.2f\n",
                     chunk_index,B,chunk_ms,chunk_ms>0?B*1000.0/chunk_ms:0.0);
      ++chunk_index;
      done+=B;
      if(progress)progress(done);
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
std::size_t ForwardModel::PrefillChunkTokens() const noexcept{
  return impl_->options.prefill_chunk_tokens;
}
StateFootprint ForwardModel::ScratchBytes() const {
  const auto& m=*impl_;
  const auto B=std::max(m.options.prefill_chunk_tokens,kMaxBatchTokens);
  StateFootprint count{};
  for(unsigned i=0;i<2;++i)if(m.gpu[i]) {
    const auto d=i==0?Device::kRocm:Device::kCuda;
    Scratch sized(*m.gpu[i],m.c,m.options.context,B,m.Sparse(d),m.output==d,false);
    (i==0?count.rocm:count.cuda)=sized.Bytes();
  }
  return count;
}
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
  if(impl_->mtp) {
    auto& bytes=impl_->mtp->device()==Device::kRocm?count.rocm:count.cuda;
    bytes+=impl_->options.context*MtpSession::kRowBytes;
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
std::vector<float> ForwardSession::Prefill(std::span<const std::uint32_t> tokens,bool want_logits,
    const PrefillProgress& progress) {
  return impl_->Prefill(tokens,want_logits,{},progress);
}
std::vector<float> ForwardSession::PrefillWithEmbeddings(
    std::span<const std::uint32_t> tokens,bool want_logits,
    std::span<const ForwardEmbeddingOverride> overrides,const PrefillProgress& progress) {
  return impl_->Prefill(tokens,want_logits,overrides,progress);
}
ForwardBatchResult ForwardSession::ForwardBatchAllLogits(
    std::span<const std::uint32_t> tokens, bool want_logits) {
  return impl_->ForwardBatchAllLogits(tokens,want_logits);
}
void ForwardSession::CommitPrefix(std::size_t keep) {
  impl_->CommitPrefix(keep);
}
void ForwardSession::RollbackBatch() { impl_->RollbackBatch(); }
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
  impl_->CaptureSnapshotPiece(0,output);
}
void ForwardSession::CaptureSnapshotPiece(std::size_t offset,std::span<std::uint8_t> output) {
  impl_->CaptureSnapshotPiece(offset,output);
}
void ForwardSession::RestoreSnapshot(std::span<const std::uint8_t> input) {
  impl_->RestoreSnapshot(input.data(),input.size());
}
std::size_t ForwardModel::SnapshotBytes() const {
  const auto state=StateBytes();
  return 16+state.rocm+state.cuda+(impl_->mtp?64+2*impl_->c.dim*sizeof(float):0);
}
std::size_t ForwardModel::PrivateStateBytes() const {
  const auto rows=CacheRowSizes();
  std::size_t bytes=SnapshotBytes();
  for(auto row:rows) bytes-=impl_->options.context*row;
  return bytes+(impl_->mtp?MtpSession::kRowBytes:0);
}
std::vector<std::size_t> ForwardModel::CacheRowSizes() const {
  std::vector<std::size_t> result;
  for(const auto& layer:impl_->layers) {
    if(layer.block.mixer!=Mixer::kGdp) {
      result.push_back(kKvRow);
      result.push_back(kIndexRow);
    }
  }
  if(impl_->mtp) {
    result.push_back(kKvRow);
    result.push_back(kIndexRow);
  }
  return result;
}
std::size_t ForwardSession::PrivateStateBytes() const {return impl_->SnapshotBytes(true);}
void ForwardSession::CapturePrivateStatePiece(std::size_t offset,std::span<std::uint8_t> output) {
  impl_->CaptureSnapshotPiece(offset,output,true);
}
void ForwardSession::RestorePrivateState(std::span<const std::uint8_t> input) {
  impl_->RestoreSnapshot(input.data(),input.size(),true);
}
std::size_t ForwardSession::CacheRows(std::size_t component) const {return impl_->CacheRows(component);}
void ForwardSession::CaptureCacheRows(std::size_t component,std::size_t first,std::span<std::uint8_t> output) {
  impl_->TransferCacheRows(component,first,output);
}
void ForwardSession::RestoreCacheRows(std::size_t component,std::size_t first,std::span<const std::uint8_t> input) {
  impl_->TransferCacheRows(component,first,input);
}
void ForwardSession::Reset(){std::scoped_lock lock(impl_->parent->impl_->mutex);impl_->Reset();}
}  // namespace nemochonk
