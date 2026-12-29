#pragma once
#include "projection.cuh"
#include <numeric>
#include <list>
#include <unordered_map>

namespace mixed_moe {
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
    static Expert load(Upload& upload, const Layout& layout, const std::string& prefix,
                       unsigned hidden, unsigned width, Encoding kind) {
        return {
            upload.mixed(layout.matrix(prefix+"gate_proj.weight"),width,hidden,kind),
            upload.mixed(layout.matrix(prefix+"up_proj.weight"),width,hidden,kind),
            upload.mixed(layout.matrix(prefix+"down_proj.weight"),hidden,width,kind)
        };
    }
};

// One bounded cache per worker. Queued projections and replacements use
// the same CUDA stream. No slot pointer escapes the current launch.
class ExpertCache {
    struct Slot {
        std::string key;
        Upload upload;
        Expert projections{};
        Slot(size_t bytes, std::vector<uint8_t>& staging):upload(bytes,staging) {}
    };
    const Layout& layout_;
    const unsigned hidden_, width_;
    const size_t capacity_;
    struct Image {
        std::vector<uint8_t> bytes;
        Expert view;
        Image(const std::vector<uint8_t>& source,const Slot& slot)
            :bytes(source),view(slot.projections.rebase(slot.upload.base(),bytes.data())) {}
        Image(const Image&)=delete;
    };
    const size_t fixed_per_layer_,backing_limit_;
    std::list<Slot> fixed_;
    std::unordered_map<std::string,Image> backing_;
    size_t restores_=0;
    std::vector<uint8_t> staging_;
    std::list<Slot> slots_;
    std::unordered_map<std::string,std::list<Slot>::iterator> resident_;
    size_t hits_=0, loads_=0;
public:
    ExpertCache(const Layout& layout, unsigned hidden, unsigned width, size_t capacity,
                size_t fixed_per_layer=0,size_t backing_limit=0)
        : layout_(layout),hidden_(hidden),width_(width),capacity_(capacity),
          fixed_per_layer_(fixed_per_layer),backing_limit_(backing_limit) {
        if (!hidden || !width || hidden%32 || width%32 || hidden>65536 || width>65536 || !capacity)
            throw std::invalid_argument("invalid expert geometry or capacity");
        if (LoadMemory::current())
            while (slots_.size()<capacity_) slots_.emplace_back(slot_bytes(),staging_);
    }
    unsigned hidden() const { return hidden_; }
    unsigned width() const { return width_; }
    size_t replaceable() const { return capacity_-fixed_.size(); }
    size_t hits() const { return hits_; }
    size_t loads() const { return loads_; }
    size_t restores() const { return restores_; }
    size_t host_bytes() const { return slot_bytes()*backing_.size(); }
    size_t slot_bytes() const { return size_t(hidden_)*width_*3/16*9; }
    size_t allocated() const { return slot_bytes()*(slots_.size()+fixed_.size()); }
    const Layout& layout() const { return layout_; }

    Expert acquire(const std::string& key, unsigned id) {
        const bool fixed=id<fixed_per_layer_;
        if (auto hit=resident_.find(key);hit!=resident_.end()) {
            if (!fixed) slots_.splice(slots_.begin(),slots_,hit->second);
            ++hits_;
            return hit->second->projections;
        }
        if (slots_.size()+fixed_.size()<capacity_) slots_.emplace_back(slot_bytes(),staging_);
        if (slots_.empty()) throw std::logic_error("no replaceable expert slot");
        auto pos=std::prev(slots_.end());
        auto& victim=*pos;
        if (!victim.key.empty()) resident_.erase(victim.key);
        victim.key.clear();
        if (auto it=backing_.find(key);it!=backing_.end()) {
            const auto& image=it->second;
            victim.upload.restore(image.bytes);
            victim.projections=image.view.rebase(image.bytes.data(),victim.upload.base());
            ++restores_;
        } else {
            victim.upload.begin_slot();
            victim.projections=Expert::load(victim.upload,layout_,key,hidden_,width_,Encoding::NVFP4);
            victim.upload.finish_slot();
            if (!fixed && backing_limit_) {
                if (backing_.size()>=backing_limit_ || staging_.size()!=slot_bytes())
                    throw std::logic_error("expert backing capacity exceeded");
                backing_.try_emplace(key,staging_,victim);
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

__global__ void swiglu(const float* gate, const float* up, __nv_bfloat16* mid, unsigned width,bool rounded) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=width) return;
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

// A wave travels in kernel arguments. Its slot references stay valid
// until the down projections are enqueued on the cache upload stream.
struct ExpertWave {
    static constexpr unsigned limit=16;
    struct Job { Expert expert; size_t row,slot; };
    Job jobs[limit];
};
static_assert(sizeof(ExpertWave)<3584);

template<bool down>
__global__ void round_wave(ExpertWave wave,const __nv_bfloat16* x,float* rounded) {
    const auto& job=wave.jobs[blockIdx.y];
    auto p=down ? job.expert.down : (blockIdx.z ? job.expert.up : job.expert.gate);
    unsigned j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=p.cols) return;
    size_t row=down ? blockIdx.y : job.row;
    rounded[(blockIdx.z*gridDim.y+blockIdx.y)*p.cols+j]=nv_round(float(x[row*p.cols+j]),p.input_gain);
}

template<bool down,bool a4>
__global__ void project_wave(ExpertWave wave,const __nv_bfloat16* x,const float* rounded,float* target) {
    const auto& job=wave.jobs[blockIdx.y];
    auto p=down ? job.expert.down : (blockIdx.z ? job.expert.up : job.expert.gate);
    size_t index=blockIdx.z*gridDim.y+blockIdx.y;
    size_t row=down ? blockIdx.y : job.row;
    auto out=target+(down ? job.slot : index)*p.rows;
    dot_quad<Encoding::NVFP4,a4>(p,x+row*p.cols,rounded+index*p.cols,out);
}

__global__ void reduce_routes(const float* values,const float* weights,float* out,unsigned hidden,unsigned k) {
    unsigned j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=hidden) return;
    size_t row=blockIdx.y;
    float sum=0;
    for (size_t i=row*k;i<(row+1)*k;++i)
        sum=fmaf(weights[i],values[i*hidden+j],sum);
    out[row*hidden+j]=fmaf(weights[size_t(gridDim.y)*k+row],out[row*hidden+j],sum);
}

// Caller owns one reusable prefill workspace, shared across layers.
struct RoutedRows {
    const unsigned capacity, hidden, k;
    const unsigned width;
    Buffer<float> values, weights, pair, rounded;
    Buffer<__nv_bfloat16> mid;
    RoutedRows(unsigned rows, unsigned n, unsigned topk,unsigned intermediate)
        : capacity(rows),hidden(n),k(topk),width(intermediate),values(elements(rows,n,topk)),
          weights(size_t(rows)*(size_t(k)+1)),pair(2ull*ExpertWave::limit*width),
          rounded(ExpertWave::limit*std::max(2ull*hidden,1ull*width)),mid(ExpertWave::limit*width) {}

    template<bool a4>
    void run(const ExpertWave& wave,unsigned count,const __nv_bfloat16* x) {
        const unsigned size=count*width;
        if constexpr (a4)
            round_wave<false><<<dim3((hidden+127)/128,count,2),128>>>(wave,x,rounded.data());
        project_wave<false,a4><<<dim3(quad_grid(width),count,2),128>>>(wave,x,rounded.data(),pair.data());
        swiglu<<<(size+127)/128,128>>>(pair.data(),pair.data()+size,mid.data(),size,a4);
        if constexpr (a4)
            round_wave<true><<<dim3((width+127)/128,count),128>>>(wave,mid.data(),rounded.data());
        project_wave<true,a4><<<dim3(quad_grid(hidden),count),128>>>(wave,mid.data(),rounded.data(),values.data());
        checked(cudaGetLastError());
    }
private:
    static size_t elements(unsigned rows, unsigned width, unsigned topk) {
        if (!rows || !width || !topk || size_t(rows)*width > SIZE_MAX/topk)
            throw std::length_error("invalid routed workspace");
        return size_t(rows)*width*topk;
    }
};

// Keep router and shared weights resident per layer.
// The input is already rounded to BF16 by the layer's residual mixer.
class SparseLayer {
    ExpertCache& cache_;
    std::string prefix_;
    unsigned hidden_, count_, k_;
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
    static size_t bytes(unsigned hidden,unsigned shared,unsigned count,unsigned k) {
        if (!shared || shared%32 || shared>65536 || !k || k>count || count>65536)
            throw std::invalid_argument("invalid router or shared expert");
        return size_t(hidden)*(count+1)*2 + size_t(hidden)*shared*3/32*33;
    }
public:
    SparseLayer(ExpertCache& cache, const std::string& prefix, unsigned count, unsigned k,
                unsigned shared_width)
        : cache_(cache),prefix_(prefix),hidden_(cache.hidden()),count_(count),k_(k),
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
            return logits[a]==logits[b] ? a<b : logits[a]>logits[b];
        });
        std::vector<Route> routes;
        float total=0;
        for (unsigned i=0;i<k_;++i) {
            float p=std::exp(logits[order[i]]-logits[order.front()]);
            routes.push_back({order[i],p});
            total+=p;
        }
        for (auto& r : routes) r.probability=float(__float2bfloat16(r.probability/total));
        shared_gain=1.f/(1.f+std::exp(-shared));
        return routes;
    }
    Expert get(unsigned id) {
        return cache_.acquire(prefix_+"experts."+std::to_string(id)+".",id);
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
        std::vector<std::vector<size_t>> work(count_);
        std::vector<float> weights(size_t(rows)*(k_+1));
        auto gains=weights.data()+size_t(rows)*k_;
        // Reuse the unfilled output slots for the two score matrices.
        std::vector<float> scores;
        if (count_+1<=size_t(hidden_)*k_) {
            scores.resize(size_t(rows)*(count_+1));
            auto p=scratch.values.data();
            matvec<Encoding::BF16><<<dim3(count_,rows),128>>>(router_,x,nullptr,p);
            matvec<Encoding::BF16><<<dim3(1,rows),128>>>(shared_gate_,x,nullptr,p+size_t(rows)*count_);
            checked(cudaGetLastError());
            checked(cudaMemcpy(scores.data(),p,scores.size()*sizeof(float),cudaMemcpyDeviceToHost));
        }
        size_t slot_index=0;
        for (size_t i=0;i<rows;++i) {
            std::vector<Route> routes;
            if (scores.empty()) routes=route(x+i*hidden_,gains[i]);
            else routes=select(scores.data()+i*count_,scores[size_t(rows)*count_+i],gains[i]);
            for (auto r : routes) {
                work[r.expert].push_back(slot_index);
                weights[slot_index++]=r.probability;
            }
        }
        checked(cudaMemcpy(scratch.weights.data(),weights.data(),weights.size()*sizeof(float),cudaMemcpyHostToDevice));
        ExpertWave wave{};
        unsigned pending=0;
        auto flush=[&] {
            if (!pending) return;
            if (a4) scratch.run<true>(wave,pending,x);
            else scratch.run<false>(wave,pending,x);
            pending=0;
        };
        for (unsigned id=0;id<count_;++id) {
            if (work[id].empty()) continue;
            // Each outstanding job can pin at most one LRU entry. A new
            // acquisition can only evict the least recently used entry.
            if (pending>=cache_.replaceable()) flush();
            auto expert=get(id);
            if (a4 && (!(expert.gate.input_gain>0) || !(expert.up.input_gain>0) || !(expert.down.input_gain>0)))
                throw std::invalid_argument("A4 requires calibrated NVFP4");
            if (a4) for (auto p : {&expert.gate,&expert.up,&expert.down}) p->global/=p->input_gain;
            for (auto slot : work[id]) {
                wave.jobs[pending++]={expert,slot/k_,slot};
                if (pending==ExpertWave::limit) flush();
            }
        }
        flush();
        for (size_t i=0;i<rows;++i) evaluate(shared_,x+i*hidden_,out+i*hidden_);
        reduce_routes<<<dim3((hidden_+127)/128,rows),128>>>(scratch.values.data(),scratch.weights.data(),out,hidden_,k_);
        checked(cudaGetLastError());
    }
};
} // namespace mixed_moe
