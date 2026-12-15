#pragma once
#include <algorithm>
#include <array>
#include <cuda_runtime.h>
#include <stdexcept>

namespace dense {
// Per decoder, hence per device and model. Each projection site has
// invariant matrix dimensions across layers. The grid rounds rows up to 32.
enum class Site : unsigned { Qkv, Output, GateUp, Down };

template<unsigned MaxRows>
class PrefillTuning {
    static constexpr unsigned sites=4, samples=6;
    struct Choice {
        bool ready=false, four=true;
    };
    std::array<std::array<Choice,sites>,(MaxRows+31)/32> choices{};
    struct Pair {
        cudaEvent_t start=nullptr, stop=nullptr;
        ~Pair() {
            if (start) cudaEventDestroy(start);
            if (stop) cudaEventDestroy(stop);
        }
    };
    Pair events[sites][samples];
    unsigned counts[sites]={};
    unsigned bucket=0;

    static void checked(cudaError_t rc) {
        if (rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
    }

public:
    PrefillTuning() = default;
    PrefillTuning(const PrefillTuning&)=delete;
    PrefillTuning& operator=(const PrefillTuning&)=delete;

    void begin(unsigned rows) {
        if (!rows || rows>MaxRows) throw std::out_of_range("invalid prefill row count");
        bucket=(rows-1)/32;
        for (auto& n:counts) n=0;
    }

    template<class Launch>
    void run(Site site, Launch launch) {
        const auto i=static_cast<unsigned>(site);
        const auto choice=choices[bucket][i];
        auto& count=counts[i];
        if (choice.ready || count==samples) return launch(choice.four);
        // Alternate over actual layers. No synthetic forward or extra sync.
        auto& pair=events[i][count];
        if (!pair.start) checked(cudaEventCreate(&pair.start));
        if (!pair.stop) checked(cudaEventCreate(&pair.stop));
        checked(cudaEventRecord(pair.start));
        launch(count%2==0);
        checked(cudaEventRecord(pair.stop));
        ++count;
    }

    // Call only after the decoder's existing completion barrier. A short
    // or interrupted turn cannot publish a partial timing comparison.
    void finish() {
        for (unsigned i=0;i<sites;++i) {
            if (counts[i]!=samples) continue;
            float ms[2][samples/2];
            for (unsigned j=0;j<samples;++j) {
                const auto& p=events[i][j];
                checked(cudaEventElapsedTime(&ms[j%2][j/2],p.start,p.stop));
            }
            for (auto& group:ms) std::sort(group,group+samples/2);
            choices[bucket][i]={true,ms[0][1]<=ms[1][1]};
        }
    }
};
} // namespace dense
