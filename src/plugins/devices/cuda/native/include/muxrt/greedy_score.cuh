#pragma once
#include "greedy.cuh"

namespace muxrt::cuda::greedy {
struct ScoredChoice {
    Choice winner;
    float logprob;
};

__device__ inline float block_sum(float x) {
    __shared__ float partial[8];
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    for(int d=16;d;d/=2) x+=__shfl_down_sync(0xffffffff,x,d);
    if(!lane) partial[warp]=x;
    __syncthreads();
    x=lane<8 ? partial[lane] : 0.f;
    for(int d=4;d;d/=2) x+=__shfl_down_sync(0xffffffff,x,d);
    return x;
}

// The greedy winner is the exact maximum. Subtract it before exponentiation
// so each contribution lies in [0,1] and at least one is exactly one.
template<class Score>
__global__ void masses(const Score* logits,unsigned n,const ScoredChoice* pick,float* sums) {
    unsigned id=~unsigned(pick->winner);
    float peak=float(logits[id]);
    float total=0.f;
    for(unsigned i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x)
        total+=expf(float(logits[i])-peak);
    total=block_sum(total);
    if(!threadIdx.x) sums[blockIdx.x]=total;
}
__global__ void logprob(const float* sums,ScoredChoice* pick) {
    float total=block_sum(sums[threadIdx.x]);
    if(!threadIdx.x) pick->logprob=-logf(total);
}
} // namespace muxrt::cuda::greedy
