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

// Caller owns one reusable prefill workspace, shared across layers.
struct RoutedRows {
    const unsigned capacity, hidden, k;
    Buffer<float> values;
    RoutedRows(unsigned rows, unsigned width, unsigned topk)
        : capacity(rows), hidden(width), k(topk), values(elements(rows,width,topk)) {}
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
        for (auto& logit : logits) {
            logit=float(__float2bfloat16(logit));
            if (!std::isfinite(logit)) throw std::runtime_error("nonfinite router logit");
        }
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
        shared_gain=1.f/(1.f+std::exp(-logits.back()));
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
        if (!rows || rows>scratch.capacity || hidden_!=scratch.hidden || k_!=scratch.k)
            throw std::invalid_argument("incompatible routed workspace");
        std::vector<std::vector<size_t>> work(count_);
        std::vector<float> gains(rows), probabilities;
        for (size_t i=0;i<rows;++i) {
            for (auto r : route(x+i*hidden_,gains[i])) {
                work[r.expert].push_back(probabilities.size());
                probabilities.push_back(r.probability);
            }
        }
        for (unsigned id=0;id<count_;++id) {
            if (work[id].empty()) continue;
            auto expert=get(id);
            for (auto slot : work[id])
                evaluate(expert,x+(slot/k_)*hidden_,scratch.values.data()+slot*hidden_,a4);
        }
        checked(cudaMemsetAsync(out,0,size_t(rows)*hidden_*sizeof(float)));
        for (size_t i=0;i<rows;++i) {
            for (size_t slot=i*k_;slot<(i+1)*k_;++slot)
                add(scratch.values.data()+slot*hidden_,probabilities[slot],out+i*hidden_);
            evaluate(shared_,x+i*hidden_,down_.data());
            add(down_.data(),gains[i],out+i*hidden_);
        }
    }
};
} // namespace mixed_moe
