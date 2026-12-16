#pragma once
#include "bf16_gemm.cuh"
#include "kernel_timing_file.hpp"
#include <array>

namespace muxrt::cuda {
struct ProjectionSite {
    unsigned m,k,lanes;
};

// Slot order must be independent of the first request, restoration policy
// and workspace pressure. Pin a complete site map before restoring timings.
// No numerical match flags are copied from the previous worker.
template<class Shape,size_t N>
std::string bind_projection_sites(Shape (&shapes)[N],const std::array<ProjectionSite,N>& sites,
                                  const Bf16Gemm& gemm,const std::string& provenance) {
    auto key=gemm.timing_identity();
    if (key.empty() || provenance.empty()) return {};
    for (size_t i=0;i<N;++i) {
        const auto& s=sites[i];
        if (shapes[i].m || !s.m || !s.k || !s.lanes) return {};
        for (size_t j=0;j<i;++j)
            if (s.m==sites[j].m && s.k==sites[j].k) return {};
        key+="/"+std::to_string(s.m)+"x"+std::to_string(s.k)+"x"+std::to_string(s.lanes);
    }
    for (size_t i=0;i<N;++i) {
        shapes[i].m=sites[i].m;
        shapes[i].k=sites[i].k;
        shapes[i].lanes=sites[i].lanes;
    }
    return key+"/"+provenance;
}
} // namespace muxrt::cuda
