#pragma once
#include <muxrt/kernel_pair_tuning.cuh>

namespace dense {
// A wide block saves work only in the first half of a 32-row bucket.
// Keep the one-tile path for final-layer trimming and short requests.
inline bool half_tile(unsigned rows) {
    return rows>32 && (rows-1)%32<16;
}

enum class Site : unsigned { Qkv, Output, GateUp, Down };

// Projection dimensions are invariant across layers at each site.
// Use the actual row count after any final-layer trimming.
template<unsigned MaxRows>
class PrefillTuning {
    muxrt::cuda::KernelPairTuning<(MaxRows+31)/32,4> pairs;
public:
    void begin() { pairs.begin(); }
    void finish() { pairs.finish(); }

    template<class Launch>
    void run(Site site, unsigned rows, Launch launch) {
        if (!rows || rows>MaxRows) throw std::out_of_range("invalid prefill row count");
        pairs.run(static_cast<unsigned>(site),(rows-1)/32,launch);
    }
};
} // namespace dense
