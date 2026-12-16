#pragma once
#include <algorithm>
#include <array>
#include <cuda_runtime.h>
#include <stdexcept>

namespace muxrt::cuda {
// Per worker on one device. The caller defines equivalent kernels,
// independent sites and shape buckets. Event slots are reused across
// turns, so each site samples one shape per turn. Use outside capture.
template<unsigned Buckets, unsigned Sites>
class KernelPairTuning {
    static_assert(Buckets && Sites);
    static constexpr unsigned sites=Sites, samples=6;
    struct Choice {
        bool ready=false, primary=true, reverse=false;
        unsigned reuse=0;
    };
    std::array<std::array<Choice,sites>,Buckets> choices{};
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
    KernelPairTuning() = default;
    KernelPairTuning(const KernelPairTuning&)=delete;
    KernelPairTuning& operator=(const KernelPairTuning&)=delete;

    void begin() {
        for (auto& n:counts) n=0;
        for (auto& b:reused) b=Buckets;
    }

    // Once primary wins, a new shape in the same timing bucket can
    // bypass even the caller's candidate validation launch.
    bool prefers_primary(unsigned i,unsigned bucket) const {
        const auto& choice=choices.at(bucket).at(i);
        return choice.ready && choice.primary;
    }

    template<class Launch>
    void run(unsigned i, unsigned bucket, Launch launch, cudaStream_t stream=nullptr) {
        if (i>=sites || bucket>=Buckets) throw std::out_of_range("invalid kernel tuning key");
        const auto choice=choices[bucket][i];
        auto& count=counts[i];
        if (choice.ready && choice.reuse<refresh_after) {
            if (!count && reused[i]==Buckets) reused[i]=bucket;
            return launch(choice.primary);
        }
        if (!count) pending[i]=bucket;
        if (bucket!=pending[i] || count==samples) return launch(choice.primary);
        // Alternate over actual launches. No synthetic forward or extra sync.
        auto& pair=events[i][count];
        if (!pair.start) checked(cudaEventCreate(&pair.start));
        if (!pair.stop) checked(cudaEventCreate(&pair.stop));
        checked(cudaEventRecord(pair.start,stream));
        launch((count%2==0)!=choice.reverse);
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
            float ms[2][samples/2];
            for (unsigned j=0;j<samples;++j) {
                const auto& p=events[i][j];
                checked(cudaEventElapsedTime(&ms[(j%2)^choice.reverse][j/2],p.start,p.stop));
            }
            for (auto& group:ms) std::sort(group,group+samples/2);
            // Reverse the starting kernel on each complete comparison.
            choice={true,ms[0][1]<=ms[1][1],!choice.reverse,0};
        }
    }
};
} // namespace muxrt::cuda
