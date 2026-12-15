#pragma once
#include <cuda_runtime.h>

namespace dense {
using Choice = unsigned long long;

// Monotone float key followed by inverse vocabulary ID for first-index ties.
__global__ void argmax(const float* scores, unsigned size, Choice* winner) {
    scores+=size_t(blockIdx.y)*size;
    winner+=blockIdx.y;
    Choice best = 0;
    for (unsigned i=blockIdx.x*blockDim.x+threadIdx.x; i<size; i+=gridDim.x*blockDim.x) {
        const float score = scores[i];
        if (isnan(score) && i) continue;
        unsigned bits = score == 0.f ? 0u : __float_as_uint(score);
        unsigned key = isnan(score) ? ~0u : bits ^ ((bits >> 31) ? ~0u : 0x80000000u);
        Choice candidate = (Choice(key)<<32) | ~i;
        if (candidate > best) best = candidate;
    }
    for (int delta=16; delta; delta/=2) {
        Choice other = __shfl_xor_sync(0xffffffff, best, delta);
        if (other > best) best = other;
    }
    if (!(threadIdx.x%32)) atomicMax(winner, best);
}
} // namespace dense
