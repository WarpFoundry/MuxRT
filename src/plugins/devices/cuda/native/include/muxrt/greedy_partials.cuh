#pragma once
#include "greedy.cuh"
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace muxrt::cuda::greedy {
// One record per block. Peak and index stay in the original score domain.
// The mass is relative to that block's peak, so no term exceeds one.
struct Partial {
    float peak;
    unsigned id;
    double mass;
};
constexpr unsigned partitions=256;
using Partials=std::array<Partial,partitions>;
static_assert(sizeof(Partials)==4096);

template<bool scored>
__global__ void partials(const float* scores,unsigned size,Partial* output) {
    __shared__ Choice winners[8];
    __shared__ double sums[8];
    unsigned lane=threadIdx.x%32,warp=threadIdx.x/32;
    unsigned first=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned stride=gridDim.x*blockDim.x;
    Choice best=0;
    for (unsigned i=first;i<size;i+=stride) {
        Choice candidate=rank<true>(scores[i],i);
        if (candidate>best) best=candidate;
    }
    best=warp_best(best);
    if (!lane) winners[warp]=best;
    __syncthreads();
    best=warp_best(lane<8 ? winners[lane] : 0);
    unsigned id=~unsigned(best);
    if (!best || best==~Choice(0)) {
        if (!threadIdx.x) output[blockIdx.x]={0.f,!best ? size : ~0u,0.};
        return;
    }
    float peak=scores[id];
    double sum=0.;
    if constexpr (scored) {
        for (unsigned i=first;i<size;i+=stride) sum+=exp(double(scores[i])-double(peak));
        for (int d=16;d;d/=2) sum+=__shfl_down_sync(0xffffffff,sum,d);
        if (!lane) sums[warp]=sum;
        __syncthreads();
        sum=lane<8 ? sums[lane] : 0.;
        for (int d=4;d;d/=2) sum+=__shfl_down_sync(0xffffffff,sum,d);
    }
    if (!threadIdx.x) output[blockIdx.x]={peak,id,sum};
}

// If a different order of FP64 additions could change the rounded FP32
// score, let the caller replay the serial score on the untouched logits.
inline bool finish(const Partials& records,unsigned size,int32_t& token,float* logprob) {
    Partial best{0.f,size,0.};
    for (const auto& p:records) {
        if (p.id==size) continue;
        if (p.id>size || !std::isfinite(p.peak)) throw std::runtime_error("nonfinite score");
        if (best.id==size || p.peak>best.peak || (p.peak==best.peak && p.id<best.id)) best=p;
    }
    if (best.id==size) throw std::runtime_error("empty selection");
    if (logprob) {
        double mass=0.;
        for (const auto& p:records)
            if (p.id!=size) mass+=p.mass*std::exp(double(p.peak)-double(best.peak));
        if (!std::isfinite(mass) || mass<1.) throw std::runtime_error("invalid greedy mass");
        double score=-std::log(mass);
        double margin=2.*size*std::numeric_limits<double>::epsilon();
        if (float(score-margin)!=float(score+margin)) return false;
        *logprob=float(score);
    }
    token=static_cast<int32_t>(best.id);
    return true;
}
} // namespace muxrt::cuda::greedy
