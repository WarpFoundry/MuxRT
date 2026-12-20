// A sortable score with the inverse token ID as a first-index tiebreaker.
#pragma once
#include <cuda_runtime.h>

namespace muxrt::cuda::greedy {
using Choice = unsigned long long;

template<bool Strict>
__device__ inline Choice rank(float score,unsigned id) {
    if constexpr (Strict) {
        if (!isfinite(score)) return ~Choice(0);
    } else {
        // Preserve the FP32 decoder's first-element NaN convention.
        if (isnan(score)) return id ? 0 : ~Choice(0);
    }
    unsigned bits=score==0.f ? 0u : __float_as_uint(score);
    unsigned key=bits ^ ((bits>>31) ? ~0u : 0x80000000u);
    return (Choice(key)<<32) | ~id;
}

__device__ inline Choice warp_best(Choice best) {
    for (int d=16;d;d/=2) {
        Choice other=__shfl_xor_sync(0xffffffff,best,d);
        if (other>best) best=other;
    }
    return best;
}

// FP32 callers provide one zeroed atomic winner per row. Strict BF16
// callers provide one overwrite-only partial per warp for a final reduction.
template<bool Strict=false,class Score>
__global__ void argmax(const Score* scores,unsigned size,Choice* winner) {
    scores+=size_t(blockIdx.y)*size;
    Choice best=0;
    unsigned start=blockIdx.x*blockDim.x+threadIdx.x;
    for (unsigned i=start;i<size;i+=gridDim.x*blockDim.x) {
        Choice candidate=rank<Strict>(float(scores[i]),i);
        if (candidate>best) best=candidate;
    }
    best=warp_best(best);
    if (!(threadIdx.x%32)) {
        if constexpr (Strict)
            winner[(blockIdx.y*gridDim.x*blockDim.x+start)/32]=best;
        else atomicMax(winner+blockIdx.y,best);
    }
}
} // namespace muxrt::cuda::greedy
