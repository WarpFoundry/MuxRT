#pragma once
#include "bf16_expert_storage.cuh"
#include "bf16_mma.cuh"
#include <cuda_bf16.h>

namespace muxrt::cuda::expert_detail {

// Round both linear projections at the BF16 operator boundary.
__device__ inline float activate(float value,float other,float limit) {
    value=float(__nv_bfloat16(value));
    other=float(__nv_bfloat16(other));
    if (limit>0) {
        value=fminf(limit,fmaxf(-limit,value));
        other=fminf(limit,fmaxf(-limit,other));
    }
    return value/(1.f+expf(-value))*other;
}

// Reserve at most one partial tile per expert, including the invalid-id
// bucket. The on-device count keeps the graph grid independent of routing.
static __global__ void group(const int* ids,unsigned routes,unsigned experts,
                             unsigned* used,ExpertTile* tiles,unsigned capacity) {
    __shared__ unsigned count[257],start[257],total;
    const unsigned t=threadIdx.x;
    if (!t) total=0;
    for (unsigned i=t;i<=experts;i+=blockDim.x) count[i]=0;
    for (unsigned i=t;i<capacity*8;i+=blockDim.x) tiles[i/8].rows[i%8]=-1;
    __syncthreads();
    for (unsigned i=t;i<routes;i+=blockDim.x)
        atomicAdd(count+min(unsigned(ids[i]),experts),1u);
    __syncthreads();
    for (unsigned i=t;i<=experts;i+=blockDim.x) {
        start[i]=atomicAdd(&total,(count[i]+7)/8)*8;
    }
    __syncthreads();
    if (!t) *used=total;
    for (unsigned i=t;i<routes;i+=blockDim.x) {
        const unsigned expert=min(unsigned(ids[i]),experts);
        const unsigned pos=atomicAdd(start+expert,1u);
        if (!(pos%8)) tiles[pos/8].expert=expert;
        tiles[pos/8].rows[pos%8]=i;
    }
}

__device__ inline uint4 load8(const __nv_bfloat16* p) {
    return *reinterpret_cast<const uint4*>(p);
}

// Both operands use the same permutation of 32 K elements so each lane
// loads eight adjacent BF16s for two 16x8x16 tensor core instructions.
__device__ inline void accumulate(bf16_detail::F& sum,uint4 a,uint4 b,uint4 x) {
    bf16_detail::dot(sum,{{a.x,b.x,a.y,b.y}},{{x.x,x.y}});
    bf16_detail::dot(sum,{{a.z,b.z,a.w,b.w}},{{x.z,x.w}});
}

template<bool Activate,bool Packed,class Shape>
__global__ void grouped_project(Shape s,const unsigned* used,const ExpertTile* tiles,
        const __nv_bfloat16* input,const __nv_bfloat16* matrix,
        const __nv_bfloat16* up,__nv_bfloat16* output,const unsigned* index) {
    using B=__nv_bfloat16;
    if (blockIdx.y>=*used) return;
    const ExpertTile& tile=tiles[blockIdx.y];
    const unsigned n=Activate?s.hidden:s.intermediate;
    const unsigned m=Activate?s.intermediate:s.hidden;
    const unsigned lane=threadIdx.x%32, g=lane/4, pair=lane%4;
    const unsigned col=blockIdx.x*64+threadIdx.x/32*16+g;
    const unsigned expert=tile.expert;
    bf16_detail::F sum{},other{};
    if (expert<s.experts) {
        const unsigned row=max(tile.rows[g],0);
        const B* x=input+size_t(Activate?row/s.slots:row)*n+pair*8;
        const size_t offset=(size_t(expert)*m+col)*n+pair*8;
        auto read=[&](const B* w,size_t pos,const unsigned* meta) {
            if constexpr (Packed) return unpack(w,meta,pos);
            else return load8(w+pos);
        };
        const auto* second=Packed && Activate ? index+size_t(s.experts)*m*n/256 : nullptr;
        #pragma unroll 4
        for (size_t i=0;i<n;i+=32) {
            const auto v=load8(x+i);
            const auto j=offset+i;
            accumulate(sum,read(matrix,j,index),read(matrix,j+size_t(8)*n,index),v);
            if constexpr (Activate)
                accumulate(other,read(up,j,second),read(up,j+size_t(8)*n,second),v);
        }
    }
    #pragma unroll
    for (int j=0;j<4;++j) {
        const int dst=tile.rows[pair*2+j%2];
        if (dst<0) continue;
        float value=sum.x[j];
        if constexpr (Activate) value=activate(value,other.x[j],s.limit);
        output[size_t(dst)*m+col+j/2*8]=B(value);
    }
}
} // namespace muxrt::cuda::expert_detail
