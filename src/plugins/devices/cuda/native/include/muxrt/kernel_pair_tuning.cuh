#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
#include <cuda_runtime.h>
#include <optional>
#include <stdexcept>

namespace muxrt::cuda {
// The provider owns numerical eligibility, shape checks and scratch.
// An unqualified candidate must never be sampled, even during refresh.
struct KernelOption {
    size_t workspace_bytes=0;
    bool eligible=true;
};

// Per worker on one device. The caller defines equivalent kernels,
// independent sites and shape buckets. Event slots are reused across
// turns, so each site samples one shape per turn. Use outside capture.
template<unsigned Buckets, unsigned Sites, unsigned Variants>
class KernelTuning {
    static_assert(Buckets && Sites && Variants>=2);
    static constexpr unsigned sites=Sites, samples=3*Variants;
public:
    using Options=std::array<KernelOption,Variants>;
    // Stable bucket-major order. Never serialize CUDA handles, partial
    // comparisons, numerical qualification, addresses or workspace grants.
    struct Timing {
        std::array<float,Variants> ms;
        uint32_t reuse, reverse;
    };
    static constexpr unsigned bucket_count=Buckets, site_count=Sites, variant_count=Variants;
private:
    struct Candidates {
        std::array<unsigned,Variants> ids{};
        unsigned size=0;

        Candidates()=default;
        Candidates(const Options& options,size_t available) {
            for (unsigned i=0;i<Variants;++i)
                if (options[i].eligible && options[i].workspace_bytes<=available)
                    ids[size++]=i;
        }
        unsigned variant(unsigned sample,bool reverse) const {
            const unsigned index=sample%size;
            return ids[reverse ? size-1-index : index];
        }
    };
    struct Choice {
        // Negative means this implementation was absent from the comparison.
        std::array<float,Variants> ms;
        bool reverse=false;
        unsigned reuse=0;
        Choice() { ms.fill(-1.f); }

        unsigned best(const Candidates& active,bool& complete) const {
            unsigned winner=active.ids[0];
            complete=true;
            for (unsigned j=0;j<active.size;++j) {
                const auto v=active.ids[j];
                if (ms[v]<0) complete=false;
                else if (ms[winner]<0 || ms[v]<ms[winner]) winner=v;
            }
            return winner;
        }
    };
    std::array<std::array<Choice,sites>,Buckets> choices{};
    Candidates comparing[sites];
    struct Pair {
        cudaEvent_t start=nullptr, stop=nullptr;
        ~Pair() {
            if (start) cudaEventDestroy(start);
            if (stop) cudaEventDestroy(stop);
        }
    };
    Pair events[sites][samples];
    unsigned counts[sites]={};
    // Event slots belong to the current turn. Store only elapsed times
    // across turns so alternating shapes can share the same event slots.
    struct Prefix {
        Candidates active;
        std::array<float,samples> ms{};
        unsigned count=0;
    };
    std::vector<std::array<Prefix,sites>> partials;
    unsigned carried[sites]={};
    void discard(unsigned i,unsigned bucket) {
        if (!partials.empty()) partials[bucket][i].count=0;
    }
    unsigned pending[sites]={};
    // Count completed turns, not layers. Only the first reused bucket
    // at each site ages, so a trimmed final layer cannot drive refresh.
    static constexpr unsigned refresh_after=64;
    unsigned reused[sites]={};
    bool started=false;

    static void checked(cudaError_t rc) {
        if (rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
    }

public:
    KernelTuning() = default;
    KernelTuning(const KernelTuning&)=delete;
    KernelTuning& operator=(const KernelTuning&)=delete;

    std::vector<Timing> snapshot() const {
        std::vector<Timing> rows;
        rows.reserve(size_t(Buckets)*Sites);
        bool measured=false;
        for (const auto& bucket:choices) for (const auto& choice:bucket) {
            rows.push_back({choice.ms,choice.reuse,choice.reverse});
            for (float ms:choice.ms) measured|=ms>=0;
        }
        if (!measured) rows.clear();
        return rows;
    }

    // Restore only at worker initialization. Validate every row before
    // changing any choice, including absent variants and refresh state.
    bool restore(const std::vector<Timing>& rows) {
        if (started || rows.size()!=size_t(Buckets)*Sites) return false;
        bool measured=false;
        for (const auto& row:rows) {
            if (row.reuse>refresh_after || row.reverse>1) return false;
            unsigned present=0;
            for (float ms:row.ms) {
                if (ms==-1.f) continue;
                if (!std::isfinite(ms) || ms<0) return false;
                ++present;
            }
            if (present==1 || (!present && (row.reuse || row.reverse))) return false;
            measured|=present>0;
        }
        if (!measured) return false;
        size_t index=0;
        for (auto& bucket:choices) for (auto& choice:bucket) {
            const auto& row=rows[index++];
            choice.ms=row.ms;
            choice.reuse=row.reuse;
            choice.reverse=row.reverse;
        }
        return true;
    }

    void begin() {
        started=true;
        for (auto& n:counts) n=0;
        for (auto& b:reused) b=Buckets;
    }

    // Once primary wins, a new shape in the same timing bucket can
    // bypass even the caller's candidate validation launch.
    bool prefers_primary(unsigned i,unsigned bucket,const Options& options=Options{}) const {
        const auto& choice=choices.at(bucket).at(i);
        bool complete;
        const Candidates active(options,0);
        return active.size>1 && choice.best(active,complete)==0 && complete;
    }

    // A cached primary can skip a redundant candidate check. Count that
    // turn too, or a restored primary will never become due for refresh.
    bool reuse_primary(unsigned i,unsigned bucket,const Options& options=Options{}) {
        if (!prefers_primary(i,bucket,options) || choices[bucket][i].reuse>=refresh_after)
            return false;
        discard(i,bucket);
        if (!counts[i] && reused[i]==Buckets) reused[i]=bucket;
        return true;
    }

    // Read-only dispatch for capture or inference without calibration.
    // Cold buckets use the first eligible option in declaration order.
    std::optional<unsigned> select(unsigned i,unsigned bucket,const Options& options,
                                   size_t available) const {
        const auto& choice=choices.at(bucket).at(i);
        const Candidates active(options,available);
        if (!active.size) return std::nullopt;
        bool complete;
        return choice.best(active,complete);
    }

    template<class Launch>
    void run(unsigned i, unsigned bucket, Launch launch, cudaStream_t stream=nullptr) {
        try_run(i,bucket,Options{},0,launch,stream);
    }

    // False means no implementation fits. A change in the eligible set
    // cannot contribute samples to an in-flight comparison.
    template<class Launch>
    bool try_run(unsigned i,unsigned bucket,const Options& options,size_t available,
                 Launch&& launch,cudaStream_t stream=nullptr) {
        if (i>=sites || bucket>=Buckets) throw std::out_of_range("invalid kernel tuning key");
        const Candidates active(options,available);
        if (!active.size) return false;
        const auto& choice=choices[bucket][i];
        auto& count=counts[i];
        bool complete;
        const unsigned winner=choice.best(active,complete);
        if (active.size==1 || (complete && choice.reuse<refresh_after)) {
            discard(i,bucket);
            if (active.size>1 && !count && reused[i]==Buckets) reused[i]=bucket;
            launch(winner);
            return true;
        }
        if (!count) {
            // Consume this bucket before launching. An abandoned turn
            // invalidates its own prefix without disturbing other shapes.
            carried[i]=0;
            if (!partials.empty()) {
                auto& prefix=partials[bucket][i];
                if (prefix.active.size==active.size && prefix.active.ids==active.ids)
                    carried[i]=prefix.count;
                prefix.count=0;
            }
            pending[i]=bucket;
            comparing[i]=active;
        }
        if (bucket!=pending[i] || active.size!=comparing[i].size ||
            active.ids!=comparing[i].ids || count+carried[i]==3*active.size) {
            launch(winner);
            return true;
        }
        // Alternate over actual launches. No synthetic forward or extra sync.
        auto& pair=events[i][count];
        if (!pair.start) checked(cudaEventCreate(&pair.start));
        if (!pair.stop) checked(cudaEventCreate(&pair.stop));
        checked(cudaEventRecord(pair.start,stream));
        launch(active.variant(count+carried[i],choice.reverse));
        checked(cudaEventRecord(pair.stop,stream));
        ++count;
        return true;
    }

    // The pool orders allocation, launch and release on one stream.
    // Reserve the full comparison set only while timing. On a cache hit
    // the winner alone needs space. Failed allocations do not age a
    // choice or contribute samples, and no launch is ever retried.
    template<class Pool,class Launch>
    bool try_run_pooled(unsigned i,unsigned bucket,const Options& options,size_t ceiling,
                        Pool& pool,cudaStream_t stream,Launch&& launch) {
        const auto& choice=choices.at(bucket).at(i);
        size_t available=std::min<size_t>(ceiling,pool.grant_bytes());
        for (;;) {
            const Candidates active(options,available);
            if (!active.size) return false;
            bool complete;
            const unsigned winner=choice.best(active,complete);
            size_t bytes=options[winner].workspace_bytes;
            if (!complete || choice.reuse>=refresh_after) {
                for (unsigned j=0;j<active.size;++j)
                    bytes=std::max(bytes,options[active.ids[j]].workspace_bytes);
            }
            if (pool.with_workspace(bytes,stream,[&](void* scratch) {
                try_run(i,bucket,options,available,[&](unsigned v) {
                    launch(v,options[v].workspace_bytes ? scratch : nullptr);
                },stream);
            })) return true;
            if (!bytes) return false;
            available=bytes-1;
        }
    }

    // Call only after the caller's existing completion barrier. A short
    // or interrupted turn cannot publish a partial timing comparison.
    void finish() { complete_turn(false); }

    // For sparse sites with equivalent costs across successive turns.
    // Only a full comparison can change the published selection.
    void finish_incremental() { complete_turn(true); }

private:
    void complete_turn(bool carry) {
        for (unsigned i=0;i<sites;++i) {
            if (reused[i]!=Buckets) ++choices[reused[i]][i].reuse;
            if (!counts[i]) continue;
            const auto& active=comparing[i];
            const auto bucket=pending[i];
            const auto total=carried[i]+counts[i];
            if (!carry && total!=3*active.size) continue;
            std::array<float,samples> elapsed{};
            if (carried[i])
                std::copy_n(partials[bucket][i].ms.begin(),carried[i],elapsed.begin());
            for (unsigned j=0;j<counts[i];++j) {
                const auto& p=events[i][j];
                checked(cudaEventElapsedTime(&elapsed[carried[i]+j],p.start,p.stop));
            }
            if (total!=3*active.size) {
                if (partials.empty()) partials.resize(Buckets);
                partials[bucket][i]={active,elapsed,total};
                continue;
            }
            auto& choice=choices[bucket][i];
            Choice next;
            next.reverse=!choice.reverse;
            for (unsigned j=0;j<active.size;++j) {
                float ms[3];
                for (unsigned round=0;round<3;++round)
                    ms[round]=elapsed[j+round*active.size];
                std::sort(ms,ms+3);
                next.ms[active.variant(j,choice.reverse)]=ms[1];
            }
            choice=next;
        }
        if (!carry) partials.clear();
    }
};

// Keep the boolean callback contract for two-way comparisons.
template<unsigned Buckets,unsigned Sites>
class KernelPairTuning : public KernelTuning<Buckets,Sites,2> {
public:
    template<class Launch>
    void run(unsigned i,unsigned bucket,Launch launch,cudaStream_t stream=nullptr) {
        KernelTuning<Buckets,Sites,2>::run(i,bucket,[&](unsigned v) { launch(v==0); },stream);
    }
};
} // namespace muxrt::cuda
