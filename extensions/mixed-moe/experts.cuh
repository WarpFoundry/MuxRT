#pragma once
#include "projection.cuh"
#include <cstring>
#include <numeric>
#include <list>
#include <future>
#include <unordered_map>
#include <array>

namespace mixed_moe {
#ifdef MUXRT_EXPERIMENTAL_MATRIX
inline constexpr bool matrix_routes=true;
#else
inline constexpr bool matrix_routes=false;
#endif
struct Expert {
    Projection gate, up, down;
    // Only the two packed byte ranges move. Dimensions, encoding and
    // global FP32 scales travel in the immutable projection descriptor.
    Expert rebase(const uint8_t* from,const uint8_t* to) const {
        auto moved=[&](Projection p) {
            p.values=to+(p.values-from);
            p.scales=to+(p.scales-from);
            return p;
        };
        return {moved(gate),moved(up),moved(down)};
    }
    template<class Source>
    static Expert load(Source& upload, const Layout& layout, const std::string& prefix,
                       unsigned hidden, unsigned width, Encoding kind) {
        return {
            upload.mixed(layout.matrix(prefix+"gate_proj.weight"),width,hidden,kind),
            upload.mixed(layout.matrix(prefix+"up_proj.weight"),width,hidden,kind),
            upload.mixed(layout.matrix(prefix+"down_proj.weight"),hidden,width,kind)
        };
    }
};
// Read-only CPU staging. All dimensions and scalar scales go through
// the same checks as a synchronous upload. No CUDA call runs here.
struct ExpertReader {
    std::vector<uint8_t>& bytes;
    size_t offset=0;
    struct Slice { const Tensor* tensor; uint8_t* dest; };
    Slice slices[6]{};
    unsigned count=0;
    // Matrix validation establishes all sizes and reads the scalar gains.
    // Keep the packed GPU order, but fetch adjacent ranges together.
    Expert load(const Layout& layout,const std::string& key,unsigned hidden,unsigned width) {
        auto result=Expert::load(*this,layout,key,hidden,width,Encoding::NVFP4);
        if (offset!=bytes.size() || count!=6) throw std::logic_error("incomplete expert read");
        std::sort(slices,slices+count,[](const Slice& a,const Slice& b) {
            if (a.tensor->source!=b.tensor->source)
                return std::less<const Shard*>{}(a.tensor->source,b.tensor->source);
            return a.tensor->offset<b.tensor->offset;
        });
        for (unsigned i=0;i<count;) {
            const Tensor& first=*slices[i].tensor;
            iovec parts[6];
            int n=0;
            size_t end=first.offset;
            do {
                const auto& slice=slices[i++];
                parts[n++]={slice.dest,slice.tensor->bytes};
                end+=slice.tensor->bytes;
            } while (i<count && slices[i].tensor->source==first.source && slices[i].tensor->offset==end);
            first.source->scatter(first.offset,parts,n);
        }
        return result;
    }
    Projection mixed(const Matrix& m,unsigned rows,unsigned cols,Encoding kind) {
        return Upload::read_mixed(m,rows,cols,kind,[this](const Tensor& t) {
            if (t.bytes>bytes.size()-offset) throw std::length_error("packed expert overflow");
            auto dest=bytes.data()+offset;
            if (count==6) throw std::length_error("too many expert slices");
            slices[count++]={&t,dest};
            offset+=t.bytes;
            return dest;
        });
    }
};


// One bounded cache per worker. No slot pointer escapes the current batch.
class ExpertCache {
    struct Slot {
        std::string key;
        bool retained=false;
        Upload upload;
        Expert projections{};
        Slot(size_t bytes, std::vector<uint8_t>& staging):upload(bytes,staging) {}
    };
    const Layout& layout_;
    const unsigned hidden_, width_;
    const size_t capacity_;
    // The transfer stream is destroyed before the backing store.
    // Allocate in small runs within the existing host grant. Once pinning
    // fails, subsequent images use ordinary memory without retrying CUDA.
    class HostPages {
        struct Release {
            void operator()(uint8_t* p) const { cudaFreeHost(p); }
        };
        std::vector<std::unique_ptr<uint8_t,Release>> blocks_;
        size_t allocated_=0;
        bool disabled_=false;
    public:
        size_t allocated() const { return allocated_; }
        uint8_t* take(size_t index,size_t slots,size_t bytes) {
            const size_t per=(32u<<20)/bytes;
            if (!per || index>=slots || disabled_) return nullptr;
            const size_t block=index/per;
            if (block==blocks_.size()) {
                const size_t size=std::min(per,slots-block*per)*bytes;
                uint8_t* raw=nullptr;
                auto status=cudaMallocHost(&raw,size);
                if (status==cudaErrorMemoryAllocation) {
                    cudaGetLastError();
                    disabled_=true;
                    return nullptr;
                }
                checked(status);
                std::unique_ptr<uint8_t,Release> owned(raw);
                blocks_.push_back(std::move(owned));
                allocated_+=size;
            }
            return blocks_.at(block).get()+index%per*bytes;
        }
    } pages_;
    struct Image {
        std::vector<uint8_t> fallback;
        uint8_t* ptr;
        size_t length;
        Expert view;
        Image(const std::vector<uint8_t>& source,Expert projections,const uint8_t* from,uint8_t* pinned)
            :ptr(pinned),length(source.size()) {
            if (pinned) std::memcpy(pinned,source.data(),length);
            else {
                fallback=source;
                ptr=fallback.data();
            }
            view=projections.rebase(from,ptr);
        }
        Image(const Image&)=delete;
        const uint8_t* data() const { return ptr; }
        size_t size() const { return length; }
    };
    const size_t fixed_per_layer_,backing_limit_,pin_limit_;
    std::list<Slot> fixed_;
    std::list<Slot> retained_;
    unsigned per_layer_=0;
    std::unordered_map<std::string,Image> backing_;
    size_t restores_=0;
    std::vector<uint8_t> reads_[2];
    std::vector<uint8_t> staging_;
    std::list<Slot> slots_;
    std::unordered_map<std::string,std::list<Slot>::iterator> resident_;
    size_t hits_=0, loads_=0;
    // Once routed, host images are immutable until cache teardown. A routed batch may
    // copy them independently after the blocking router read, provided
    // its distinct acquisitions cannot recycle a slot from this batch.
    class Transfers {
        cudaStream_t stream_=nullptr;
        cudaEvent_t ready_=nullptr;
        bool pending_=false;
    public:
        Transfers()=default;
        Transfers(const Transfers&)=delete;
        ~Transfers() {
            if (stream_) {
                cudaStreamSynchronize(stream_);
                cudaStreamDestroy(stream_);
            }
            if (ready_) cudaEventDestroy(ready_);
        }
        void restore(Upload& slot,const Image& image) {
            if (!ready_) checked(cudaEventCreateWithFlags(&ready_,cudaEventDisableTiming));
            if (!stream_) checked(cudaStreamCreateWithFlags(&stream_,cudaStreamNonBlocking));
            pending_=true;
            slot.restore(image,stream_);
        }
        void consume() {
            if (!pending_) return;
            checked(cudaEventRecord(ready_,stream_));
            checked(cudaStreamWaitEvent(cudaStreamPerThread,ready_,0));
            pending_=false;
        }
        void abandon() noexcept {
            if (pending_) cudaStreamSynchronize(stream_);
            pending_=false;
        }
    } transfers_;
public:
    ExpertCache(const Layout& layout, unsigned hidden, unsigned width, size_t capacity,
                size_t fixed_per_layer=0,size_t backing_limit=0,size_t pin_limit=0)
        : layout_(layout),hidden_(hidden),width_(width),capacity_(capacity),
          fixed_per_layer_(fixed_per_layer),backing_limit_(backing_limit),pin_limit_(pin_limit) {
        if (pin_limit>backing_limit) throw std::invalid_argument("pinned slots exceed host backing");
        if (!hidden || !width || hidden%32 || width%32 || hidden>65536 || width>65536 || !capacity)
            throw std::invalid_argument("invalid expert geometry or capacity");
        if (LoadMemory::current())
            while (slots_.size()<capacity_) slots_.emplace_back(slot_bytes(),staging_);
    }
    unsigned hidden() const { return hidden_; }
    unsigned width() const { return width_; }
    size_t replaceable() const { return capacity_-fixed_.size()-retained_.size(); }
    // After preload a layer can request at most count-fixed distinct
    // host images. Leave enough shared LRU space for that entire set.
    void finish_staging(unsigned layers,unsigned count) {
        if (!layers || count>256 || count<=fixed_per_layer_ ||
            fixed_.size()!=layers*fixed_per_layer_ || backing_.size()!=layers*(count-fixed_per_layer_) ||
            replaceable()<count) return;
        per_layer_=(replaceable()-(count-fixed_per_layer_))/layers;
    }
    unsigned retention() const { return per_layer_; }
    bool dynamic(unsigned rank) const { return rank>=fixed_per_layer_; }
    unsigned host_candidates(unsigned count) const { return count-fixed_per_layer_; }
    void retain(const std::string& key,bool keep) {
        auto pos=resident_.at(key);
        if (pos->retained==keep || !backing_.count(key))
            throw std::logic_error("invalid expert retention change");
        auto& dst=keep ? retained_ : slots_;
        dst.splice(dst.begin(),keep ? slots_ : retained_,pos);
        pos->retained=keep;
    }
    size_t hits() const { return hits_; }
    size_t loads() const { return loads_; }
    size_t restores() const { return restores_; }
    size_t pinned_bytes() const { return pages_.allocated(); }
    size_t host_bytes() const { return slot_bytes()*backing_.size(); }
    size_t slot_bytes() const { return size_t(hidden_)*width_*3/16*9; }
    size_t allocated() const { return slot_bytes()*(slots_.size()+fixed_.size()+retained_.size()); }
    // Stage the whole layer before any routing decisions. Only the
    // unobserved prefix is provisional. Other experts start on the host.
    std::vector<std::string> stage(const std::string& prefix,unsigned count) {
        if (!fixed_per_layer_ || count<=fixed_per_layer_ ||
            fixed_per_layer_>=replaceable() || slot_bytes()>(8u<<20) ||
            count-fixed_per_layer_>backing_limit_-backing_.size())
            throw std::invalid_argument("invalid expert staging grant");
        std::vector<std::string> provisional;
        for (unsigned i=0;i<count;++i) {
            auto name=prefix+std::to_string(i)+".";
            if (resident_.count(name) || backing_.count(name))
                throw std::logic_error("expert already staged");
            if (i<fixed_per_layer_) {
                acquire(name,i);
                provisional.push_back(name);
            } else {
                staging_.resize(slot_bytes());
                ExpertReader reader{staging_};
                auto view=reader.load(layout_,name,hidden_,width_);
                backing_.try_emplace(name,staging_,view,staging_.data(),
                                     pages_.take(backing_.size(),pin_limit_,slot_bytes()));
                ++loads_;
            }
        }
        return provisional;
    }

    // Called exactly once for each of the first distinct experts, in
    // token/rank order. Neither image has been submitted to an expert
    // kernel or to the nonblocking restore stream yet.
    void promote(const std::string& key,std::vector<std::string>& pending) {
        if (pending.empty()) throw std::logic_error("no provisional slot");
        auto hit=std::find(pending.begin(),pending.end(),key);
        if (hit!=pending.end()) {
            std::iter_swap(hit,pending.end()-1);
        } else {
            auto& victim=pending.back();
            auto slot=resident_.at(victim);
            auto& image=backing_.at(key);
            auto gpu=slot->upload.base();
            auto incoming=image.view.rebase(image.data(),gpu);
            auto outgoing=slot->projections.rebase(gpu,image.data());
            if (!uniform_matrix || !image.fallback.empty() || !slot->upload.exchange_pinned(image.ptr,image.size())) {
                staging_.resize(slot_bytes());
                checked(cudaMemcpy(staging_.data(),gpu,slot_bytes(),cudaMemcpyDeviceToHost));
                slot->upload.restore(image);
                std::memcpy(image.ptr,staging_.data(),slot_bytes());
            }
            image.view=outgoing;
            slot->projections=incoming;
            slot->key=key;
            auto host=backing_.extract(key);
            host.key()=victim;
            backing_.insert(std::move(host));
            auto device=resident_.extract(victim);
            device.key()=key;
            resident_.insert(std::move(device));
        }
        pending.pop_back();
    }
    // A pending read owns its staging vector until consumption. Its
    // future is destroyed first, joining any running read on unwind.
    class Pending {
        friend class ExpertCache;
        const ExpertCache* owner=nullptr;
        unsigned lane=0;
        std::string key;
        std::vector<uint8_t> bytes;
        std::future<Expert> ready;
    public:
        Pending()=default;
        Pending(const Pending&)=delete;
        const std::string& name() const { return key; }
    };
    bool can_read_ahead() const { return backing_limit_ && slot_bytes()<=(8u<<20); }
    bool prepare(Pending& job,unsigned lane,const std::string& key) {
        if (!can_read_ahead() || resident_.count(key) || backing_.count(key)) return false;
        if (job.ready.valid() || lane>=2) throw std::logic_error("busy expert reader");
        job.owner=this;
        job.lane=lane;
        job.bytes.swap(reads_[lane]);
        job.bytes.resize(slot_bytes());
        job.key=key;
        job.ready=std::async(std::launch::async|std::launch::deferred,
                            [&layout=layout_,hidden=hidden_,width=width_,&bytes=job.bytes,key] {
            ExpertReader reader{bytes};
            return reader.load(layout,key,hidden,width);
        });
        return true;
    }
    const Layout& layout() const { return layout_; }
    class Batch {
        friend class ExpertCache;
        ExpertCache& owner_;
        bool independent_;
    public:
        Batch(ExpertCache& owner,unsigned distinct_limit)
            :owner_(owner),independent_(owner.backing_limit_ && owner.replaceable()>=distinct_limit) {}
        Batch(const Batch&)=delete;
        ~Batch() { owner_.transfers_.abandon(); }
        void consume() { owner_.transfers_.consume(); }
    };

    Expert acquire(const std::string& key, unsigned placement_rank,Pending* job=nullptr,Batch* batch=nullptr) {
        if (batch && &batch->owner_!=this) throw std::logic_error("incorrect expert batch owner");
        Expert prepared{};
        if (job) {
            if (job->owner!=this || job->key!=key || !job->ready.valid())
                throw std::logic_error("incorrect expert read order");
            // Propagate failed reads before evicting any valid slot.
            prepared=job->ready.get();
        }
        const bool fixed=placement_rank<fixed_per_layer_;
        if (auto hit=resident_.find(key);hit!=resident_.end()) {
            if (!fixed && !hit->second->retained) slots_.splice(slots_.begin(),slots_,hit->second);
            ++hits_;
            return hit->second->projections;
        }
        if (slots_.size()<replaceable()) slots_.emplace_back(slot_bytes(),staging_);
        if (slots_.empty()) throw std::logic_error("no replaceable expert slot");
        auto pos=std::prev(slots_.end());
        auto& victim=*pos;
        if (!victim.key.empty()) resident_.erase(victim.key);
        victim.key.clear();
        if (auto it=backing_.find(key);it!=backing_.end()) {
            const auto& image=it->second;
            if (batch && batch->independent_) transfers_.restore(victim.upload,image);
            else victim.upload.restore(image);
            victim.projections=image.view.rebase(image.data(),victim.upload.base());
            ++restores_;
        } else {
            if (slot_bytes()<=(8u<<20)) {
                if (job) {
                    staging_.swap(job->bytes);
                    reads_[job->lane].swap(job->bytes);
                } else {
                    staging_.resize(slot_bytes());
                    ExpertReader reader{staging_};
                    prepared=reader.load(layout_,key,hidden_,width_);
                }
                victim.upload.restore(staging_);
                victim.projections=prepared.rebase(staging_.data(),victim.upload.base());
            } else {
                victim.upload.begin_slot();
                victim.projections=Expert::load(victim.upload,layout_,key,hidden_,width_,Encoding::NVFP4);
                victim.upload.finish_slot();
            }
            if (!fixed && backing_limit_) {
                if (backing_.size()>=backing_limit_ || staging_.size()!=slot_bytes())
                    throw std::logic_error("expert backing capacity exceeded");
                backing_.try_emplace(key,staging_,victim.projections,victim.upload.base(),pages_.take(backing_.size(),pin_limit_,slot_bytes()));
            }
            ++loads_;
        }
        victim.key=key;
        resident_.emplace(key,pos);
        auto& list=fixed ? fixed_ : slots_;
        list.splice(list.begin(),slots_,pos);
        return victim.projections;
    }
};

__global__ void swiglu(const float* gate, const float* up, __nv_bfloat16* mid, unsigned width,bool rounded,bool routed=false) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=width) return;
    if (matrix_routes && routed && !rounded) {
        float g=float(__float2bfloat16(gate[i]));
        float u=float(__float2bfloat16(up[i]));
        float a=g*(1.f/(1.f+expf(-g)));
        mid[i]=__float2bfloat16(float(__float2bfloat16(a))*u);
        return;
    }
    float act=gate[i]/(1.f+expf(-gate[i]));
    mid[i]=__float2bfloat16(rounded ? float(__float2bfloat16(act))*float(__float2bfloat16(up[i])) : act*up[i]);
}
__global__ void accumulate(const float* value, float coefficient, float* result, unsigned n) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) result[i]=fmaf(coefficient,value[i],result[i]);
}

struct Route {
    unsigned expert;
    float probability;
};

// BF16 score in the upper half. Matrix routing favors larger IDs on ties,
// default routing favors smaller IDs. Both signed zeros compare equal.
__host__ __device__ constexpr unsigned route_id(unsigned id) {
    return matrix_routes ? id : 0xffff-id;
}
__device__ inline unsigned rank_key(float value,unsigned expert) {
    unsigned bits=__float_as_uint(float(__float2bfloat16(value)))>>16;
    if ((bits&0x7fff)>=0x7f80) return UINT32_MAX;
    if (bits==0x8000) bits=0;
    unsigned ordered=bits^((bits&0x8000) ? 0xffff : 0x8000);
    return (ordered<<16)|route_id(expert);
}

inline float rank_score(unsigned key) {
    if (key==UINT32_MAX) throw std::runtime_error("nonfinite router logit");
    unsigned ordered=key>>16;
    unsigned bits=(ordered^((ordered&0x8000) ? 0x8000 : 0xffff))<<16;
    float value;
    std::memcpy(&value,&bits,sizeof(value));
    return value;
}

// One warp per row. Return k packed winners and the shared gate, using
// the reduction-weight buffer before it receives normalized coefficients.
__global__ void rank_rows(const float* scores,float* result,unsigned count,unsigned k) {
    unsigned row=blockIdx.x,lane=threadIdx.x;
    unsigned keys[8];
    #pragma unroll
    for (unsigned j=0;j<8;++j) {
        unsigned id=lane+32*j;
        keys[j]=id<count ? rank_key(scores[row*count+id],id) : 0;
    }
    for (unsigned rank=0;rank<k;++rank) {
        unsigned winner=0;
        #pragma unroll
        for (unsigned j=0;j<8;++j) winner=max(winner,keys[j]);
#if __CUDA_ARCH__ >= 800
        winner=__reduce_max_sync(0xffffffff,winner);
#else
        for (unsigned d=16;d;d/=2)
            winner=max(winner,__shfl_xor_sync(0xffffffff,winner,d));
#endif
        if (!lane) result[row*(k+1)+rank]=__uint_as_float(winner);
        #pragma unroll
        for (unsigned j=0;j<8;++j) if (winner==keys[j]) keys[j]=0;
    }
    if (!lane) result[row*(k+1)+k]=__uint_as_float(rank_key(scores[gridDim.x*count+row],0));
}

// A wave travels in kernel arguments. Its slot references stay valid
// until the down projections are enqueued on the cache upload stream.
template<unsigned N>
struct Wave {
    static constexpr unsigned limit=N;
    struct Job { Expert expert; size_t row,slot; };
    Job jobs[limit];
};
using ExpertWave=Wave<16>;
using PrefillWave=Wave<64>;
using SlabWave=Wave<224>;
static_assert(SlabWave::limit<=UINT8_MAX && sizeof(SlabWave)<32000);
static_assert(sizeof(ExpertWave)<3584);
static_assert(sizeof(PrefillWave)<32000);

template<bool down>
__global__ void round_wave(ExpertWave wave,const __nv_bfloat16* x,float* rounded) {
    const auto& job=wave.jobs[blockIdx.y];
    auto p=down ? job.expert.down : (blockIdx.z ? job.expert.up : job.expert.gate);
    unsigned j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=p.cols) return;
    size_t row=down ? blockIdx.y : job.row;
    rounded[(blockIdx.z*gridDim.y+blockIdx.y)*p.cols+j]=nv_round(float(x[row*p.cols+j]),p.input_gain);
}

template<bool down,bool a4,unsigned N>
__global__ void project_wave(const __grid_constant__ Wave<N> wave,const __nv_bfloat16* x,const float* rounded,float* target) {
    const auto& job=wave.jobs[blockIdx.y];
    auto p=down ? job.expert.down : (blockIdx.z ? job.expert.up : job.expert.gate);
    size_t index=blockIdx.z*gridDim.y+blockIdx.y;
    size_t row=down ? blockIdx.y : job.row;
    auto out=target+(down ? job.slot : index)*p.rows;
    dot_quad<Encoding::NVFP4,a4>(p,x+row*p.cols,a4 ? rounded+index*p.cols : nullptr,out);
}

// Consecutive jobs for a single resident expert can consume one decoded
// weight vector together. Never merge across a wave or a cache lifetime.
struct RouteGroups {
    static constexpr unsigned width=4;
    unsigned count=0;
    bool aligned=true;
    uint8_t start[SlabWave::limit+1]{};
    template<unsigned N>
#if defined(MUXRT_EXPERIMENTAL_GATE_REPLAY) || defined(MUXRT_EXPERIMENTAL_MATRIX)
    RouteGroups(const Wave<N>& wave,unsigned n,unsigned max_jobs=width) {
#else
    RouteGroups(const Wave<N>& wave,unsigned n) {
        constexpr unsigned max_jobs=width;
#endif
        for (unsigned i=0;i<n;) {
            unsigned end=i+1;
            const auto& e=wave.jobs[i].expert;
            // NVFP4 rows have a whole number of 16-code blocks. Check
            // the three base pointers once for the entire group.
            aligned&=((reinterpret_cast<uintptr_t>(e.gate.values) | reinterpret_cast<uintptr_t>(e.up.values) |
                       reinterpret_cast<uintptr_t>(e.down.values))&1)==0;
            while (end<n && end-i<max_jobs &&
                   wave.jobs[end].expert.gate.values==wave.jobs[i].expert.gate.values) ++end;
            start[++count]=end;
            i=end;
        }
    }
};

// A partial group only reads live jobs. The same reduction tree produces
// one result per job, including nonadjacent inputs and scattered outputs.
template<unsigned jobs,bool down,bool a4,unsigned iterations,unsigned N>
__device__ __forceinline__ void route_group(const Wave<N>& wave,unsigned start,unsigned index,
                                           Projection p,const __nv_bfloat16* input,
                                           const float* x,float* target) {
    static_assert(jobs>=1 && jobs<=RouteGroups::width);
    unsigned row=(blockIdx.x*warps_per_block+threadIdx.x/32)*2;
    if (row>=p.rows) return;
    unsigned lane=threadIdx.x%32;
    float4 sum[2*RouteGroups::width]={};
    #pragma unroll (iterations)
    for (unsigned j=lane*4;j<p.cols;j+=128) {
        float4 weights[2];
        #pragma unroll
        for (unsigned c=0;c<2;++c)
            weights[c]=weight_quad<Encoding::NVFP4,true>(p,size_t(row+c)*p.cols+j);
        #pragma unroll
        for (unsigned b=0;b<jobs;++b) {
            float4 a;
            if constexpr (a4) a=*reinterpret_cast<const float4*>(x+b*p.cols+j);
            else {
                // Unrounded inputs stay in token order until the gate and up
                // projections. The intermediate rows are already in wave order.
                auto src=down ? start+b : wave.jobs[start+b].row;
                a=aligned_bf_quad(input+src*p.cols+j);
            }
            #pragma unroll
            for (unsigned c=0;c<2;++c) {
                auto w=weights[c];
                auto& s=sum[2*b+c];
                s.x=fmaf(w.x,a.x,s.x);
                s.y=fmaf(w.y,a.y,s.y);
                s.z=fmaf(w.z,a.z,s.z);
                s.w=fmaf(w.w,a.w,s.w);
            }
        }
    }
    // Share each activation across adjacent output channels. The low
    // lane bit selects the channel, the next two select the job. Keep
    // the original 4,2,1 reduction order within every octet.
    static_assert(RouteGroups::width==4);
    #pragma unroll
    for (unsigned d=4;d;d/=2) {
        #pragma unroll
        for (unsigned j=0;j<d;++j) {
            float4 lo=sum[j],hi=sum[j+d];
            float4 send=(lane&d) ? lo : hi;
            float4 keep=(lane&d) ? hi : lo;
            sum[j]={keep.x+__shfl_xor_sync(0xffffffff,send.x,d),
                    keep.y+__shfl_xor_sync(0xffffffff,send.y,d),
                    keep.z+__shfl_xor_sync(0xffffffff,send.z,d),
                    keep.w+__shfl_xor_sync(0xffffffff,send.w,d)};
        }
    }
    float total=quad_total(sum[0],0);
    if (lane<2*jobs) {
        unsigned b=lane/2;
        auto slot=down ? wave.jobs[start+b].slot : index+b;
        target[slot*p.rows+row+(lane&1)]=total*p.global;
    }
}

template<bool down,bool a4,unsigned N,unsigned hidden=0,unsigned width=0>
__global__ void grouped_wave(const __grid_constant__ Wave<N> wave,RouteGroups groups,unsigned count,
                             const __nv_bfloat16* input,const float* rounded,float* target) {
    unsigned start=groups.start[blockIdx.y];
    const auto& e=wave.jobs[start].expert;
    auto p=down ? e.down : (blockIdx.z ? e.up : e.gate);
    // Resolve row and scale offsets at compile time on the common
    // prefill shape. Each FMA chain still advances by 128 columns.
    static_assert((hidden==0)==(width==0));
    if constexpr (hidden) {
        p.cols=down ? width : hidden;
        p.rows=down ? hidden : width;
    }
    constexpr unsigned steps=hidden ? (down ? 4 : 2) : 1;
    unsigned index=blockIdx.z*count+start;
    auto x=a4 ? rounded+index*p.cols : nullptr;
    switch (groups.start[blockIdx.y+1]-start) {
    case 1: route_group<1,down,a4,steps>(wave,start,index,p,input,x,target); break;
    case 2: route_group<2,down,a4,steps>(wave,start,index,p,input,x,target); break;
    case 3: route_group<3,down,a4,steps>(wave,start,index,p,input,x,target); break;
    default: route_group<4,down,a4,steps>(wave,start,index,p,input,x,target); break;
    }
}

#if defined(MUXRT_EXPERIMENTAL_GATE_REPLAY) || defined(MUXRT_EXPERIMENTAL_MATRIX)
template<unsigned N> inline constexpr unsigned tensor_jobs=
    matrix_routes && !(uniform_matrix && N==ExpertWave::limit) ? 32 : 8;
#include "gate_replay.cuh"
#endif

// One maximum grant of eight routed coefficients and a shared gain per row.
struct BatchWeights {
    static constexpr size_t capacity=512*9;
    float data[capacity];
};
struct RowWeights {
    float data[ExpertWave::limit+1];
};
template<bool embedded=false, class Local=RowWeights>
__global__ void reduce_routes(const float* values,const float* weights,float* out,unsigned hidden,unsigned k,
                              const __grid_constant__ Local local={}) {
    if constexpr (embedded) weights=local.data;
    unsigned j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=hidden) return;
    size_t row=blockIdx.y;
    float sum=0;
    for (size_t i=row*k;i<(row+1)*k;++i) {
        if constexpr (matrix_routes) {
            float w=float(__float2bfloat16(weights[i]));
            float v=float(__float2bfloat16(values[i*hidden+j]));
            sum+=float(__float2bfloat16(w*v));
        } else sum=fmaf(weights[i],values[i*hidden+j],sum);
    }
    if constexpr (matrix_routes) sum=float(__float2bfloat16(sum));
    out[row*hidden+j]=fmaf(weights[size_t(gridDim.y)*k+row],out[row*hidden+j],sum);
}

// Each routed slot belongs to exactly one expert. Link slots in insertion
// order so the worker can reuse one host allocation across layers without
// reserving the maximum prompt length separately for every expert.
struct RouteQueues {
    static constexpr size_t end=SIZE_MAX;
    struct Queue { size_t first=end,last=end; };
    std::vector<Queue> queues;
    std::vector<size_t> next;

    void reset(unsigned experts,size_t slots) {
        queues.assign(experts,Queue{});
        next.resize(slots);
    }
    void append(unsigned id,size_t slot) {
        auto& q=queues[id];
        if (q.first==end) q.first=slot;
        else next[q.last]=slot;
        next[slot]=end;
        q.last=slot;
    }
    bool empty(unsigned id) const { return queues[id].first==end; }
};

// Caller owns one reusable prefill workspace, shared across layers.
struct RoutedRows {
    RouteQueues routes;
    std::vector<float> host_weights;
    std::vector<unsigned> host_winners;
    const unsigned capacity, hidden, k;
    const unsigned width;
    Buffer<float> values, weights, pair, rounded;
    Buffer<__nv_bfloat16> mid;
    float* borrowed=nullptr;
    RoutedRows(unsigned rows, unsigned n, unsigned topk,unsigned intermediate)
        : capacity(rows),hidden(n),k(topk),width(intermediate),values(elements(rows,n,topk)),
          weights(size_t(rows)*(size_t(k)+1)),pair(2ull*ExpertWave::limit*width),
          rounded(ExpertWave::limit*std::max(2ull*hidden,1ull*width)),mid(ExpertWave::limit*width) {}

    // The readout runs after all routed layers on the same stream. Its
    // unused storage can hold the two projection matrices while rounded
    // holds the BF16 intermediate. No increase in the worker memory grant.
    void borrow_readout(float* buffer,size_t floats) {
        const size_t needed=size_t(SlabWave::limit)*width;
        const size_t available=ExpertWave::limit*std::max(2ull*hidden,1ull*width);
        borrowed=(floats>=2*needed && 2*available>=needed) ? buffer : nullptr;
    }

    // BF16 projections never read rounded activations. In a wide wave,
    // reuse that space for both FP32 projections and the old pair storage
    // for the BF16 intermediate. The shared branch uses the same stream.
    bool fits_prefill() const {
        return 2ull*PrefillWave::limit*width<=ExpertWave::limit*std::max(2ull*hidden,1ull*width);
    }

    // Larger launch arguments pay off only on dense route lists. Keep
    // the short path below one full group per expert on average.
    bool prefer_wide(unsigned rows,unsigned experts,bool a4) const {
        return !a4 && rows>1 && size_t(rows)*k>=size_t(experts)*RouteGroups::width && fits_prefill();
    }

    template<bool down,bool a4,unsigned N>
    void project_groups(const Wave<N>& wave,const RouteGroups& groups,unsigned count,
                        const __nv_bfloat16* input,float* output) {
        dim3 grid(quad_grid((down ? hidden : width)/2),groups.count,down ? 1 : 2);
        if constexpr (!a4) {
            constexpr unsigned h=2048,w=512;
            if (hidden==h && width==w) {
                grouped_wave<down,false,N,h,w><<<grid,128>>>(wave,groups,count,input,nullptr,output);
                return;
            }
        }
        grouped_wave<down,a4><<<grid,128>>>(wave,groups,count,input,rounded.data(),output);
    }

    template<bool a4,unsigned N>
    void run(const Wave<N>& wave,unsigned count,const __nv_bfloat16* x) {
        constexpr bool wide=N==PrefillWave::limit;
        constexpr bool slab=N==SlabWave::limit;
        static_assert(N==ExpertWave::limit || ((wide || slab) && !a4));
        static_assert(PrefillWave::limit*sizeof(__nv_bfloat16)<=2*ExpertWave::limit*sizeof(float));
        if (!count || count>N || (slab && !borrowed) || (wide && !fits_prefill()))
            throw std::invalid_argument("invalid routed wave size");
        auto projections=slab ? borrowed : wide ? rounded.data() : pair.data();
        auto intermediate=slab ? reinterpret_cast<__nv_bfloat16*>(rounded.data()) :
                          wide ? reinterpret_cast<__nv_bfloat16*>(pair.data()) : mid.data();
        const unsigned size=count*width;
        RouteGroups groups(wave,count);
#if defined(MUXRT_EXPERIMENTAL_GATE_REPLAY) || defined(MUXRT_EXPERIMENTAL_MATRIX)
        const bool tensor=groups.aligned && (slab || uniform_matrix) && !a4 && hidden%16==0 && width%128==0 && reinterpret_cast<uintptr_t>(x)%8==0;
#endif
        // All jobs share the input base. Check vector alignment once
        // per wave and use the scalar-safe path for shifted BF16 views.
        const bool grouped=groups.aligned && groups.count<count && (a4 || (reinterpret_cast<uintptr_t>(x)%8==0 &&
            reinterpret_cast<uintptr_t>(intermediate)%8==0 && hidden%4==0 && width%4==0));
        if constexpr (a4)
            round_wave<false><<<dim3((hidden+127)/128,count,2),128>>>(wave,x,rounded.data());
#if defined(MUXRT_EXPERIMENTAL_GATE_REPLAY) || defined(MUXRT_EXPERIMENTAL_MATRIX)
        if (tensor) {
            RouteGroups tiles(wave,count,tensor_jobs<N>);
            tensor_wave<false><<<dim3((width+63)/64,tiles.count,2),128>>>(wave,tiles,count,x,projections);
        }
        else
#endif
        if (grouped)
            project_groups<false,a4>(wave,groups,count,x,projections);
        else project_wave<false,a4><<<dim3(quad_grid(width),count,2),128>>>(wave,x,rounded.data(),projections);
#ifdef MUXRT_EXPERIMENTAL_GATE_REPLAY
        if (tensor) repair_gate<<<dim3(width/128,count),128>>>(wave,x,projections,intermediate,width,count);
        else
#endif
        swiglu<<<(size+127)/128,128>>>(projections,projections+size,intermediate,size,a4,true);
        if constexpr (a4)
            round_wave<true><<<dim3((width+127)/128,count),128>>>(wave,intermediate,rounded.data());
#ifdef MUXRT_EXPERIMENTAL_MATRIX
        if (tensor) {
            RouteGroups tiles(wave,count,tensor_jobs<N>);
            tensor_wave<true><<<dim3((hidden+63)/64,tiles.count),128>>>(wave,tiles,count,intermediate,values.data());
        } else
#endif
        if (grouped)
            project_groups<true,a4>(wave,groups,count,intermediate,values.data());
        else project_wave<true,a4><<<dim3(quad_grid(hidden),count),128>>>(wave,intermediate,rounded.data(),values.data());
        checked(cudaGetLastError());
    }
private:
    static size_t elements(unsigned rows, unsigned width, unsigned topk) {
        if (!rows || !width || !topk || size_t(rows)*width > SIZE_MAX/topk)
            throw std::length_error("invalid routed workspace");
        return size_t(rows)*width*topk;
    }
};

// Placement only. Record first use in token and router rank order before
// batching the work by ID. Ranks never change during the layer's lifetime.
class ExpertOrder {
    std::vector<unsigned> ranks_;
    unsigned next_=0;
public:
    ExpertOrder(unsigned count,bool first_route):ranks_(first_route ? count : 0,count) {}
    unsigned observe(unsigned id) {
        if (ranks_.empty()) return id;
        auto& rank=ranks_.at(id);
        if (rank==ranks_.size()) rank=next_++;
        return rank;
    }
};

// Keep router and shared weights resident per layer.
// The input is already rounded to BF16 by the layer's residual mixer.
class SparseLayer {
    ExpertCache& cache_;
    std::string prefix_;
    unsigned hidden_, count_, k_;
    ExpertOrder placement_;
    std::array<uint8_t,256> frequency_{};
    std::array<bool,256> retained_{};
    // One vote per dispatch, independent of how many tokens route to
    // an expert. A retained image stays host-backed and can rejoin LRU.
    void update_retention(const std::array<bool,256>& used) {
        std::array<unsigned,256> ids;
        unsigned n=0;
        for (unsigned id=0;id<count_;++id) {
            frequency_[id]=frequency_[id]*7/8+(used[id] ? 8 : 0);
            if (used[id] || retained_[id]) ids[n++]=id;
        }
        unsigned keep=std::min(n,cache_.retention());
        std::partial_sort(ids.begin(),ids.begin()+keep,ids.begin()+n,[&](unsigned a,unsigned b) {
            if (frequency_[a]!=frequency_[b]) return frequency_[a]>frequency_[b];
            if (retained_[a]!=retained_[b]) return retained_[a];
            return a<b;
        });
        for (unsigned i=0;i<n;++i) {
            unsigned id=ids[i];
            if (retained_[id]==(i<keep)) continue;
            cache_.retain(prefix_+"experts."+std::to_string(id)+".",i<keep);
            retained_[id]=i<keep;
        }
    }
    std::vector<std::string> pending_;
    unsigned assigned_=0;
    unsigned observe(unsigned id) {
        unsigned rank=placement_.observe(id);
        if (!pending_.empty() && rank==assigned_) {
            cache_.promote(prefix_+"experts."+std::to_string(id)+".",pending_);
            ++assigned_;
        }
        return rank;
    }
    std::vector<uint8_t> staging_;
    Upload resident_;
    Projection router_, shared_gate_;
    Expert shared_;
    Buffer<float> scores_, gate_, up_, down_, scratch_;
    Buffer<__nv_bfloat16> mid_;

    void evaluate(Expert e, const __nv_bfloat16* x, float* target,bool a4=false) {
        auto run=a4 ? project_a4 : project;
        run(e.gate,x,gate_.data(),scratch_.data());
        run(e.up,x,up_.data(),scratch_.data());
        const auto width=e.gate.rows;
        swiglu<<<(width+127)/128,128>>>(gate_.data(),up_.data(),mid_.data(),width,a4);
        run(e.down,mid_.data(),target,scratch_.data());
    }
    void add(const float* value, float gain, float* out) {
        accumulate<<<(hidden_+127)/128,128>>>(value,gain,out,hidden_);
        checked(cudaGetLastError());
    }
    // The shared branch is independent of the router. Submit it before
    // preparing the CPU cache schedule, then reuse the same stream-ordered
    // workspace for routed waves. No new allocation scales with the chunk.
    void shared_rows(const __nv_bfloat16* x,float* out,unsigned rows,RoutedRows& scratch) {
        const unsigned width=shared_.gate.rows;
        if (width>scratch.width) {
            for (size_t i=0;i<rows;++i) evaluate(shared_,x+i*hidden_,out+i*hidden_);
            return;
        }
        static_assert(tile_rows<=ExpertWave::limit);
        auto gate=scratch.pair.data();
        auto rounded=scratch.rounded.data();
        auto mid=scratch.mid.data();
        // Ranking has finished and routed outputs have not been written yet.
        // Both branches run on the same stream, so the next wave can reuse values.
        const size_t stride=2ull*width+std::max(hidden_,width)+width/2;
        unsigned capacity=ExpertWave::limit;
        auto available=grid_capacity(size_t(scratch.capacity)*hidden_*k_/stride);
        if (rows>capacity && available>capacity) {
            capacity=available;
            gate=scratch.values.data();
            rounded=gate+2*capacity*width;
            mid=reinterpret_cast<__nv_bfloat16*>(rounded+capacity*std::max(hidden_,width));
        }
        for (unsigned row=0,n=0;row<rows;row+=n) {
            n=projection_span(rows-row,capacity);
            auto in=x+size_t(row)*hidden_;
            auto up=gate+n*width;
            fanout<Encoding::MXFP8>(in,rounded,n,{{shared_.gate,gate},{shared_.up,up}});
            swiglu<<<(n*width+127)/128,128>>>(gate,up,mid,n*width,false);
            tile_project<Encoding::MXFP8>(shared_.down,mid,out+size_t(row)*hidden_,rounded,n);
        }
    }
    static size_t bytes(unsigned hidden,unsigned shared,unsigned count,unsigned k) {
        if (!shared || shared%32 || shared>65536 || !k || k>count || count>65536)
            throw std::invalid_argument("invalid router or shared expert");
        return size_t(hidden)*(count+1)*2 + size_t(hidden)*shared*3/32*33;
    }
public:
    void stage() { pending_=cache_.stage(prefix_+"experts.",count_); }
    SparseLayer(ExpertCache& cache, const std::string& prefix, unsigned count, unsigned k,
                unsigned shared_width,bool first_route=false)
        : cache_(cache),prefix_(prefix),hidden_(cache.hidden()),count_(count),k_(k),
          placement_(count,first_route),
          resident_(bytes(hidden_,shared_width,count,k),staging_),
          scores_(count+1),gate_(std::max(cache.width(),shared_width)),
          up_(std::max(cache.width(),shared_width)),down_(hidden_),
          scratch_(std::max({hidden_,shared_width,cache.width()})),mid_(std::max(cache.width(),shared_width)) {
        const auto& layout=cache.layout();
        router_=resident_.dense(layout.tensor(prefix+"gate.weight"),count,hidden_);
        shared_gate_=resident_.dense(layout.tensor(prefix+"shared_expert_gate.weight"),1,hidden_);
        shared_=Expert::load(resident_,layout,prefix+"shared_expert.",hidden_,shared_width,Encoding::MXFP8);
        std::vector<uint8_t>().swap(staging_);
    }
private:
    std::vector<Route> route(const __nv_bfloat16* x, float& shared_gain) {
        project(router_,x,scores_.data(),nullptr);
        project(shared_gate_,x,scores_.data()+count_,nullptr);
        std::vector<float> logits(count_+1);
        checked(cudaMemcpy(logits.data(),scores_.data(),logits.size()*sizeof(float),cudaMemcpyDeviceToHost));
        return select(logits.data(),logits.back(),shared_gain);
    }
    std::vector<Route> select(float* logits,float shared,float& shared_gain) {
        auto round_logit=[](float& logit) {
            logit=float(__float2bfloat16(logit));
            if (!std::isfinite(logit)) throw std::runtime_error("nonfinite router logit");
        };
        std::for_each_n(logits,count_,round_logit);
        round_logit(shared);
        std::vector<unsigned> order(count_);
        std::iota(order.begin(),order.end(),0);
        std::partial_sort(order.begin(),order.begin()+k_,order.end(),[&](unsigned a,unsigned b) {
            return logits[a]==logits[b] ? route_id(a)>route_id(b) : logits[a]>logits[b];
        });
        std::vector<Route> routes;
        float total=0;
        for (unsigned i=0;i<k_;++i) {
            float p=std::exp(logits[order[i]]-logits[order.front()]);
            routes.push_back({order[i],p});
            total+=p;
        }
        for (auto& r : routes) r.probability=matrix_routes ? r.probability/total : float(__float2bfloat16(r.probability/total));
        shared_gain=1.f/(1.f+std::exp(-shared));
        return routes;
    }
    Expert get(unsigned id) {
        return cache_.acquire(prefix_+"experts."+std::to_string(id)+".",observe(id));
    }
public:
    std::vector<Route> decode(const __nv_bfloat16* x, float* out) {
        float gain;
        auto routes=route(x,gain);
        checked(cudaMemsetAsync(out,0,hidden_*sizeof(float)));
        for (auto r : routes) {
            evaluate(get(r.expert),x,down_.data());
            add(down_.data(),r.probability,out);
        }
        evaluate(shared_,x,down_.data());
        add(down_.data(),gain,out);
        return routes;
    }

    // Gather each expert at most once per chunk. Preserve per-token rank
    // order in the final reduction even if execution order differs.
    void prefill(const __nv_bfloat16* x, float* out, unsigned rows, RoutedRows& scratch,bool a4=false) {
        if (!rows || rows>scratch.capacity || hidden_!=scratch.hidden || k_!=scratch.k ||
            scratch.width!=cache_.width() || rows>65535)
            throw std::invalid_argument("incompatible routed workspace");
        const bool single=rows==1 && k_<=ExpertWave::limit && count_<=256 && count_+1<=size_t(hidden_)*k_;
        auto& work=scratch.routes;
        if (!single) work.reset(count_,size_t(rows)*k_);
        std::pair<unsigned,unsigned> order[ExpertWave::limit];
        auto& weights=scratch.host_weights;
        weights.resize(size_t(rows)*(k_+1));
        auto gains=weights.data()+size_t(rows)*k_;
        // Reuse the unfilled output slots for the two score matrices.
        auto& winners=scratch.host_winners;
        if (count_<=256 && count_+1<=size_t(hidden_)*k_) {
            winners.resize(weights.size());
            auto p=scratch.values.data();
            for (unsigned start=0;start<rows;) {
                unsigned n=projection_span(rows-start,grid_rows);
                fanout<Encoding::BF16>(x+size_t(start)*hidden_,nullptr,n,
                    {{router_,p+size_t(start)*count_},{shared_gate_,p+size_t(rows)*count_+start}});
                start+=n;
            }
            rank_rows<<<rows,32>>>(p,scratch.weights.data(),count_,k_);
            checked(cudaGetLastError());
            checked(cudaMemcpy(winners.data(),scratch.weights.data(),winners.size()*sizeof(unsigned),cudaMemcpyDeviceToHost));
        } else winners.clear();
        shared_rows(x,out,rows,scratch);
        size_t slot_index=0;
        for (size_t i=0;i<rows;++i) {
            if (winners.empty()) {
                for (auto r : route(x+i*hidden_,gains[i])) {
                    observe(r.expert);
                    work.append(r.expert,slot_index);
                    weights[slot_index++]=r.probability;
                }
                continue;
            }
            // Retain the original host exp and summation order, including
            // the shared gate. The cache only needs the selected IDs.
            const auto* keys=winners.data()+i*(k_+1);
            const float peak=rank_score(keys[0]);
            float total=0;
            for (unsigned rank=0;rank<k_;++rank) {
                float p=std::exp(rank_score(keys[rank])-peak);
                unsigned id=route_id(keys[rank]&0xffff);
                observe(id);
                if (single) order[rank]={id,rank};
                else work.append(id,slot_index);
                weights[slot_index++]=p;
                total+=p;
            }
            for (size_t j=i*k_;j<slot_index;++j)
                weights[j]=matrix_routes ? weights[j]/total : float(__float2bfloat16(weights[j]/total));
            gains[i]=1.f/(1.f+std::exp(-rank_score(keys[k_])));
        }
        if (single) std::sort(order,order+k_);
        // Pass bounded weights with the reduction launch so dispatch can overlap
        // the shared branch. Larger shapes keep the workspace transfer.
        const bool inline_weights=weights.size()<=BatchWeights::capacity;
        if (!matrix_routes && !inline_weights)
            checked(cudaMemcpy(scratch.weights.data(),weights.data(),weights.size()*sizeof(float),cudaMemcpyHostToDevice));
        const bool retain=cache_.retention()!=0;
        auto dispatch=[&](auto wave) {
            using Batch=decltype(wave);
            std::array<bool,256> used{};
            ExpertCache::Batch uploads(cache_,single ? k_ : retain ? cache_.host_candidates(count_) : count_);
            unsigned pending=0;
            auto flush=[&] {
                if (!pending) return;
                uploads.consume();
                if constexpr (Batch::limit==ExpertWave::limit) {
                    if (a4) scratch.run<true>(wave,pending,x);
                    else scratch.run<false>(wave,pending,x);
                } else scratch.run<false>(wave,pending,x);
                pending=0;
            };
            ExpertCache::Pending reads[2];
            unsigned next=0,head=0,ids[2]={count_,count_};
            auto fill=[&](unsigned lane) {
                ids[lane]=count_;
                while (next<count_) {
                    unsigned id=next++;
                    if (work.empty(id)) continue;
                    if (cache_.prepare(reads[lane],lane,prefix_+"experts."+std::to_string(id)+".")) {
                        ids[lane]=id;
                        return;
                    }
                }
            };
            if (!single && rows>=tile_rows && cache_.can_read_ahead()) {
                fill(0);
                fill(1);
            }
            for (unsigned j=0;j<(single ? k_ : count_);++j) {
                unsigned id=single ? order[j].first : j;
                if (!single && work.empty(id)) continue;
                // Each outstanding job can pin at most one LRU entry. A new
                // acquisition can only evict the least recently used entry.
                if (!retain && pending>=cache_.replaceable()) flush();
                const bool queued=ids[head]==id;
                auto rank=observe(id);
                if (retain && cache_.dynamic(rank)) used[id]=true;
                auto expert=cache_.acquire(queued ? reads[head].name() : prefix_+"experts."+std::to_string(id)+".",
                                           rank,queued ? &reads[head] : nullptr,&uploads);
                if (queued) {
                    fill(head);
                    head^=1;
                }
                if (a4 && (!(expert.gate.input_gain>0) || !(expert.up.input_gain>0) || !(expert.down.input_gain>0)))
                    throw std::invalid_argument("A4 requires calibrated NVFP4");
                if (a4) for (auto p : {&expert.gate,&expert.up,&expert.down}) p->global/=p->input_gain;
                // Only the transient launch descriptor changes. Combine the original
                // down scale with the probability before rounding the route product.
                const float scale=expert.down.global;
                if constexpr (matrix_routes) expert.down.global=1.f;
                if (single) {
                    if constexpr (matrix_routes) weights[order[j].second]*=scale;
                    wave.jobs[pending++]={expert,0,order[j].second};
                    continue;
                }
                for (size_t slot=work.queues[id].first;slot!=RouteQueues::end;slot=work.next[slot]) {
                    if constexpr (matrix_routes) weights[slot]*=scale;
                    wave.jobs[pending++]={expert,slot/k_,slot};
                    if (pending==Batch::limit) flush();
                }
            }
            flush();
            if (retain) update_retention(used);
        };
        if (!scratch.prefer_wide(rows,count_,a4)) dispatch(ExpertWave{});
        else if (scratch.borrowed && (retain || cache_.replaceable()>=SlabWave::limit)) dispatch(SlabWave{});
        else dispatch(PrefillWave{});
        if (matrix_routes && !inline_weights)
            checked(cudaMemcpy(scratch.weights.data(),weights.data(),weights.size()*sizeof(float),cudaMemcpyHostToDevice));
        if (single) {
            // Launch arguments carry one row directly, avoiding a blocking
            // H2D between the independent shared and routed branches.
            RowWeights local{};
            std::copy(weights.begin(),weights.end(),local.data);
            reduce_routes<true><<<(hidden_+127)/128,128>>>(scratch.values.data(),nullptr,out,hidden_,k_,local);
        } else if (inline_weights) {
            BatchWeights local{};
            std::copy(weights.begin(),weights.end(),local.data);
            reduce_routes<true><<<dim3((hidden_+127)/128,rows),128>>>(
                scratch.values.data(),nullptr,out,hidden_,k_,local);
        } else reduce_routes<false><<<dim3((hidden_+127)/128,rows),128>>>(
            scratch.values.data(),scratch.weights.data(),out,hidden_,k_);
        checked(cudaGetLastError());
    }
};
} // namespace mixed_moe
