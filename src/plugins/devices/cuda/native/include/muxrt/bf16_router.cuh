#pragma once
#include <math_constants.h>
#include "bf16_experts.cuh"
#include "launch_profile.hpp"

namespace muxrt::cuda {

enum class RouterScore : unsigned { softmax, sigmoid, sqrt_softplus };

// The package chooses the scoring policy. Shared experts occupy the last
// rows of the expert matrices and do not participate in top-k selection.
struct RouterPolicy {
    RouterScore score;
    unsigned shared;
    bool normalize;
    float scale;
};

namespace router_detail {
constexpr unsigned capacity=256;
constexpr unsigned mask=0xffffffff;

__device__ inline float maximum(float x) {
    #pragma unroll
    for (int i=16;i;i/=2) x=fmaxf(x,__shfl_xor_sync(mask,x,i));
    return x;
}

static __global__ void route(ExpertShape s,RouterPolicy policy,const __nv_bfloat16* x,
                             const __nv_bfloat16* router,const float* bias,
                             int* ids,float* weights) {
    __shared__ float scores[capacity],rank[capacity];
    const unsigned count=s.experts-policy.shared, k=s.slots-policy.shared;
    const unsigned lane=threadIdx.x%32;
    x+=size_t(blockIdx.x)*s.hidden;
    for (unsigned i=threadIdx.x/32;i<count;i+=blockDim.x/32) {
        float v=expert_detail::dot(x,router+size_t(i)*s.hidden,s.hidden);
        if (!lane) {
            if (policy.score==RouterScore::sigmoid) v=1.f/(1.f+expf(-v));
            if (policy.score==RouterScore::sqrt_softplus)
                v=sqrtf(fmaxf(v,0.f)+log1pf(expf(-fabsf(v))));
            scores[i]=v;
            rank[i]=v+(bias?bias[i]:0.f);
        }
    }
    __syncthreads();
    if (threadIdx.x>=32) return;
    ids+=size_t(blockIdx.x)*s.slots;
    weights+=size_t(blockIdx.x)*s.slots;
    // Rank uncorrected softmax by logits to avoid ties after underflow.
    float peak=-CUDART_INF_F;
    float denominator=0;
    if (policy.score==RouterScore::softmax) {
        for (unsigned i=lane;i<count;i+=32) peak=fmaxf(peak,scores[i]);
        peak=maximum(peak);
        if (!policy.normalize) {
            for (unsigned i=lane;i<count;i+=32) denominator+=expf(scores[i]-peak);
            for (int d=16;d;d/=2) denominator+=__shfl_xor_sync(mask,denominator,d);
        }
    }
    for (unsigned j=0;j<k;++j) {
        float best=-CUDART_INF_F;
        unsigned index=capacity;
        for (unsigned i=lane;i<count;i+=32) {
            if (rank[i]>best) {
                best=rank[i];
                index=i;
            }
        }
        const float winner=maximum(best);
        if (best!=winner) index=capacity;
        for (int d=16;d;d/=2) index=min(index,__shfl_xor_sync(mask,index,d));
        if (!lane) {
            // Nonfinite projections can exhaust the valid entries.
            float value=0;
            if (index<count) {
                rank[index]=-CUDART_INF_F;
                value=scores[index];
                if (policy.score==RouterScore::softmax) value=expf(value-peak);
            }
            ids[j]=index<count?int(index):-1;
            weights[j]=value;
            if (policy.normalize) denominator+=value;
        }
        __syncwarp();
    }
    denominator=__shfl_sync(mask,denominator,0);
    for (unsigned j=lane;j<s.slots;j+=32) {
        if (j>=k) {
            ids[j]=count+(j-k);
            weights[j]=1;
        } else {
            float value=weights[j];
            if (policy.normalize || policy.score==RouterScore::softmax)
                value=denominator>0 ? value/(denominator+1.e-20f) : 0.f;
            weights[j]=value*policy.scale;
        }
    }
}
} // namespace router_detail

// Prepare once per device before capture. Use more warps per token when
// there are too few tokens to occupy the SMs and enough experts to split.
class RouterPlan {
    unsigned wide_rows=0;
public:
    cudaError_t prepare(const muxrt_cuda_device_v1* hardware=nullptr) {
        LaunchProfile profile;
        auto rc=profile.inspect(router_detail::route,1024,0,hardware);
        if (rc!=cudaSuccess) return rc;
        wide_rows=profile.blocks_per_sm>0 && profile.sms>0 ? profile.sms : 0;
        return cudaSuccess;
    }
    unsigned threads(unsigned rows,unsigned routed) const {
        return rows<=wide_rows && routed>=32 ? 1024 : 256;
    }
};

// Finite BF16 x [tokens,hidden] and router [experts-shared,hidden].
// Optional FP32 bias affects selection only for sigmoid/sqrt_softplus.
// Caller owns the [tokens,slots] arrays consumed directly by bf16_experts.
inline cudaError_t bf16_route(ExpertShape s,RouterPolicy p,const __nv_bfloat16* x,
        const __nv_bfloat16* router,const float* bias,int* ids,float* weights,
        cudaStream_t stream,RouterPlan plan={}) {
    if (!s.scratch_bytes() || p.shared>=s.slots || s.slots>s.experts ||
        s.experts-p.shared>router_detail::capacity || s.experts>0x7fffffffu ||
        p.score>RouterScore::sqrt_softplus || !std::isfinite(p.scale) ||
        (bias && p.score==RouterScore::softmax) || !x || !router || !ids || !weights ||
        ((uintptr_t(x)|uintptr_t(router))&15)) return cudaErrorInvalidValue;
    const unsigned threads=plan.threads(s.tokens,s.experts-p.shared);
    router_detail::route<<<s.tokens,threads,0,stream>>>(s,p,x,router,bias,ids,weights);
    return cudaGetLastError();
}
} // namespace muxrt::cuda
