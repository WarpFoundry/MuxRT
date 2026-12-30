// Sparse causal lookup. The immutable table belongs to the worker and the
// caller owns history, so cancellation cannot advance another sequence.
#pragma once
#include "layout.hpp"
#include <cmath>
#include <algorithm>
#include <functional>
#include <future>

namespace mixed_moe {
class Lookup {
    std::vector<const Matrix*> parts_;
    std::vector<uint64_t> factors_, sizes_, offsets_;
    size_t rows_, packed_, blocks_, heads_per_order_;
    uint32_t stop_, vocabulary_;
    float scale_;

    static void check(bool ok) {
        if (!ok) throw std::invalid_argument("invalid causal lookup geometry");
    }
    static std::vector<uint64_t> vector(const Tensor& tensor) {
        check(tensor.dtype=="I64" && tensor.shape.size()==1 && tensor.shape[0]<=1024);
        std::vector<uint64_t> values(tensor.shape[0]);
        tensor.read(values.data(),0,tensor.bytes);
        return values;
    }
public:
    struct History {
        std::vector<uint32_t> previous;
    };
    struct Batch {
        std::vector<size_t> indices;
        std::vector<uint8_t> weights, scales;
        History next;
    };

    Lookup(const Layout& layout, const std::string& prefix, const Json& text) {
        factors_ = vector(layout.tensor(prefix+".layer_multipliers"));
        sizes_ = vector(layout.tensor(prefix+".ngram_heads_vocab_sizes"));
        offsets_ = vector(layout.tensor(prefix+".ngram_heads_offsets"));
        stop_ = text.at("eos_token_id").get<uint32_t>();
        vocabulary_ = text.at("vocab_size").get<uint32_t>();
        heads_per_order_ = text.at("heads_per_ngram").get<size_t>();
        check(factors_.size()>=2 && factors_.size()==text.at("ngram_size") &&
              stop_<vocabulary_ && heads_per_order_>0 && heads_per_order_<=1024 &&
              sizes_.size()==(factors_.size()-1)*heads_per_order_ && sizes_.size()==offsets_.size());
        for (auto factor : factors_)
            check(factor && factor<=uint64_t(INT64_MAX)/vocabulary_);
        const auto count = text.at("split_ngram_parts").get<size_t>();
        check(count && count<=65536);
        for (size_t i=0; i<count; ++i) {
            const auto& part = layout.matrix(prefix+".ngram_embedding.shard_"+std::to_string(i)+".weight");
            check(part.global && part.weight->dtype=="U8" && part.columns*sizes_.size()==text.at("ple_embed_dim"));
            if (i==0) {
                rows_ = part.weight->shape[0];
                packed_ = part.columns/2;
                blocks_ = part.columns/16;
                part.global->read(&scale_,0,sizeof(scale_));
                check(std::isfinite(scale_) && scale_>0 && rows_<=SIZE_MAX/count);
            } else check(part.weight->shape==parts_.front()->weight->shape &&
                         part.global==parts_.front()->global);
            parts_.push_back(&part);
        }
        size_t end=0;
        for (size_t i=0; i<sizes_.size(); ++i) {
            check(offsets_[i]==end && sizes_[i] && sizes_[i]<=rows_*count-end);
            end+=sizes_[i];
        }
    }
    float global_scale() const { return scale_; }
    History initial() const { return {std::vector<uint32_t>(factors_.size()-1,stop_)}; }

    // The caller owns the table until the future is joined. Snapshot the
    // sequence inputs so a failed or discarded read cannot advance history.
    std::future<Batch> prepare(History history, const uint32_t* ids, size_t count) const {
        check(ids && count && count<=512);
        return std::async(std::launch::async | std::launch::deferred,
            [this,history=std::move(history),tokens=std::vector<uint32_t>(ids,ids+count)] {
                return collect(history,tokens.data(),tokens.size(),true);
            });
    }

    Batch gather(const History& state, const uint32_t* ids, size_t count) const {
        return collect(state,ids,count,false);
    }
private:
    Batch collect(const History& state, const uint32_t* ids, size_t count, bool parallel) const {
        check(ids && count && state.previous.size()+1==factors_.size() &&
              count<=SIZE_MAX/sizes_.size()/packed_);
        for (auto id : state.previous) check(id<vocabulary_);
        Batch batch;
        batch.next = state;
        auto& history=batch.next.previous;
        batch.indices.reserve(count*sizes_.size());
        for (size_t t=0; t<count; ++t) {
            check(ids[t]<vocabulary_);
            uint64_t combined=factors_[0]*ids[t];
            for (size_t i=0; i<history.size(); ++i) {
                combined^=factors_[i+1]*history[i];
                for (size_t j=0; j<heads_per_order_; ++j) {
                    const size_t head=i*heads_per_order_+j;
                    batch.indices.push_back(offsets_[head]+combined%sizes_[head]);
                }
            }
            if (ids[t]==stop_) std::fill(history.begin(),history.end(),stop_);
            else {
                std::move_backward(history.begin(),history.end()-1,history.end());
                history.front()=ids[t];
            }
        }
        batch.weights.resize(batch.indices.size()*packed_);
        batch.scales.resize(batch.indices.size()*blocks_);
        // Causal history is complete. Readers now own disjoint ranges of
        // the final buffers. Small grants need only the calling thread.
        const auto total=batch.indices.size();
        const size_t lanes=parallel ? std::clamp<size_t>(total/512,1,8) : 1;
        std::vector<std::future<void>> jobs;
        for (size_t i=1;i<lanes;++i) {
            jobs.emplace_back(std::async(std::launch::async | std::launch::deferred,
                &Lookup::read_rows,this,std::ref(batch),total*i/lanes,total*(i+1)/lanes));
        }
        read_rows(batch,0,total/lanes);
        // If a read fails, outstanding async futures join before batch
        // destruction. No partial buffer or advanced history escapes.
        for (auto& job:jobs) job.get();
        return batch;
    }

    void read_rows(Batch& batch,size_t first,size_t end) const {
        constexpr size_t window=64;
        for (size_t i=first;i<end;++i) {
            if ((i-first)%window==0) {
                size_t n=std::min(window,end-i);
                for (size_t j=i;j<i+n;++j) {
                    const auto& plane=*parts_.at(batch.indices[j]/rows_);
                    size_t r=batch.indices[j]%rows_;
                    plane.weight->prefetch_row(r);
                    plane.blocks->prefetch_row(r);
                }
            }
            const auto& part=*parts_.at(batch.indices[i]/rows_);
            size_t row=batch.indices[i]%rows_;
            part.weight->row(row,batch.weights.data()+packed_*i,packed_);
            part.blocks->row(row,batch.scales.data()+blocks_*i,blocks_);
        }
    }
};
} // namespace mixed_moe
