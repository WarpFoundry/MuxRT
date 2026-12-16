#pragma once
#include <algorithm>
#include <array>
#include <cuda_runtime.h>
#include <stdexcept>

namespace muxrt::cuda {
// Per worker on one device. The caller defines equivalent kernels,
// independent sites and shape buckets. Event slots are reused across
// turns, so each site samples one shape per turn. Use outside capture.
template<unsigned Buckets, unsigned Sites, unsigned Variants>
class KernelTuning {
    static_assert(Buckets && Sites && Variants>=2);
    static constexpr unsigned sites=Sites, samples=3*Variants;
    struct Choice {
        bool ready=false;
        unsigned winner=0;
        bool reverse=false;
        unsigned reuse=0;
    };
    std::array<std::array<Choice,sites>,Buckets> choices{};
    static unsigned variant(unsigned sample,bool reverse) {
        unsigned i=sample%Variants;
        return reverse ? Variants-1-i : i;
    }
    struct Pair {
        cudaEvent_t start=nullptr, stop=nullptr;
        ~Pair() {
            if (start) cudaEventDestroy(start);
            if (stop) cudaEventDestroy(stop);
        }
    };
    Pair events[sites][samples];
    unsigned counts[sites]={};
    unsigned pending[sites]={};
    // Count completed turns, not layers. Only the first reused bucket
    // at each site ages, so a trimmed final layer cannot drive refresh.
    static constexpr unsigned refresh_after=64;
    unsigned reused[sites]={};

    static void checked(cudaError_t rc) {
        if (rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
    }

public:
    KernelTuning() = default;
    KernelTuning(const KernelTuning&)=delete;
    KernelTuning& operator=(const KernelTuning&)=delete;

    void begin() {
        for (auto& n:counts) n=0;
        for (auto& b:reused) b=Buckets;
    }

    // Once primary wins, a new shape in the same timing bucket can
    // bypass even the caller's candidate validation launch.
    bool prefers_primary(unsigned i,unsigned bucket) const {
        const auto& choice=choices.at(bucket).at(i);
        return choice.ready && choice.winner==0;
    }

    template<class Launch>
    void run(unsigned i, unsigned bucket, Launch launch, cudaStream_t stream=nullptr) {
        if (i>=sites || bucket>=Buckets) throw std::out_of_range("invalid kernel tuning key");
        const auto choice=choices[bucket][i];
        auto& count=counts[i];
        if (choice.ready && choice.reuse<refresh_after) {
            if (!count && reused[i]==Buckets) reused[i]=bucket;
            return launch(choice.winner);
        }
        if (!count) pending[i]=bucket;
        if (bucket!=pending[i] || count==samples) return launch(choice.winner);
        // Alternate over actual launches. No synthetic forward or extra sync.
        auto& pair=events[i][count];
        if (!pair.start) checked(cudaEventCreate(&pair.start));
        if (!pair.stop) checked(cudaEventCreate(&pair.stop));
        checked(cudaEventRecord(pair.start,stream));
        launch(variant(count,choice.reverse));
        checked(cudaEventRecord(pair.stop,stream));
        ++count;
    }

    // Call only after the caller's existing completion barrier. A short
    // or interrupted turn cannot publish a partial timing comparison.
    void finish() {
        for (unsigned i=0;i<sites;++i) {
            if (reused[i]!=Buckets) ++choices[reused[i]][i].reuse;
            if (counts[i]!=samples) continue;
            auto& choice=choices[pending[i]][i];
            float ms[Variants][3];
            for (unsigned j=0;j<samples;++j) {
                const auto& p=events[i][j];
                checked(cudaEventElapsedTime(&ms[variant(j,choice.reverse)][j/Variants],p.start,p.stop));
            }
            for (auto& group:ms) std::sort(group,group+3);
            unsigned best=0;
            for (unsigned v=1;v<Variants;++v)
                if (ms[v][1]<ms[best][1]) best=v;
            // Reverse the starting kernel on each complete comparison.
            choice={true,best,!choice.reverse,0};
        }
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
