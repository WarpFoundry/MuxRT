#pragma once
#include "bf16_expert_tiles.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace muxrt::cuda {

// The package supplies [tokens, slots] routes. Append shared experts as
// ordinary slots with unit weight. A negative id denotes an unused slot.
struct ExpertShape {
    unsigned tokens, slots, experts, hidden, intermediate;
    float limit; // symmetric clamp before SiLU and multiplication, zero disables

    // Sparse batches pay more for padding than they save on weight reads.
    unsigned tile_capacity() const {
        const size_t routes=size_t(tokens)*slots;
        if (experts>256 || routes>4096 || routes<4*experts || tokens<16 ||
            hidden%64 || intermediate%64) return 0;
        return unsigned((routes+7)/8)+experts;
    }

    // The minimum grant (grouped=false) always selects the direct path.
    size_t scratch_bytes(bool grouped=true) const {
        if (!tokens || !slots || !experts || !hidden || !intermediate ||
            hidden%8 || intermediate%8 || limit<0 || !std::isfinite(limit)) return 0;
        const size_t routes=size_t(tokens)*slots;
        // Eight output rows per block. Bound both launch grids and weight offsets.
        const size_t width=hidden>intermediate ? hidden : intermediate;
        if (routes>0x7fffffffULL/(width/8) ||
            size_t(experts)>SIZE_MAX/sizeof(__nv_bfloat16)/hidden/intermediate) return 0;
        const unsigned capacity=grouped?tile_capacity():0;
        return routes*(size_t(hidden)+intermediate)*sizeof(__nv_bfloat16)+
            (capacity?sizeof(unsigned)+capacity*sizeof(expert_detail::ExpertTile):0);
    }
};

namespace expert_detail {
using B=__nv_bfloat16;

__device__ inline float dot(const B* x,const B* w,unsigned n) {
    float sum=0;
    for (size_t i=(threadIdx.x%32)*8;i<n;i+=256) {
        uint4 a=*reinterpret_cast<const uint4*>(x+i);
        uint4 b=*reinterpret_cast<const uint4*>(w+i);
        B left[8],right[8];
        memcpy(left,&a,16);
        memcpy(right,&b,16);
        #pragma unroll
        for (int j=0;j<8;++j) sum=fmaf(float(left[j]),float(right[j]),sum);
    }
    #pragma unroll
    for (int step=16;step;step/=2) sum+=__shfl_down_sync(0xffffffff,sum,step);
    return sum;
}

template<bool Activate>
__global__ void project(ExpertShape s,const int* ids,const B* input,
                        const B* matrix,const B* up,B* output) {
    const unsigned n=Activate?s.hidden:s.intermediate;
    const unsigned m=Activate?s.intermediate:s.hidden;
    const size_t row=size_t(blockIdx.x)*8+threadIdx.x/32;
    const size_t route=row/m;
    const unsigned expert=ids[route];
    float value=0;
    if (expert<s.experts) {
        const size_t offset=(size_t(expert)*m+row%m)*n;
        const B* x=input+(Activate?route/s.slots:route)*n;
        value=dot(x,matrix+offset,n);
        if constexpr (Activate) {
            float other=dot(x,up+offset,n);
            value=activate(value,other,s.limit);
        }
    }
    if (!(threadIdx.x%32)) output[row]=B(value);
}

static __global__ void combine(ExpertShape s,const B* values,const float* weights,B* output) {
    const size_t i=size_t(blockIdx.x)*256+threadIdx.x;
    if (i>=size_t(s.tokens)*s.hidden) return;
    const size_t start=i/s.hidden*s.slots;
    float sum=0;
    for (unsigned j=0;j<s.slots;++j)
        sum=fmaf(weights[start+j],float(values[(start+j)*s.hidden+i%s.hidden]),sum);
    output[i]=B(sum);
}
} // namespace expert_detail

// Contiguous BF16 input/output [tokens,hidden], gate/up [experts,intermediate,hidden],
// down [experts,hidden,intermediate]. All BF16 buffers are 16-byte aligned.
// Caller owns disjoint scratch through stream completion. Invalid ids contribute
// zero with finite weights. Shapes and pointers stay fixed during graph replay.
inline cudaError_t bf16_experts(ExpertShape s,const int* ids,const float* weights,
        const __nv_bfloat16* input,const __nv_bfloat16* gate,const __nv_bfloat16* up,
        const __nv_bfloat16* down,__nv_bfloat16* output,void* scratch,size_t bytes,
        cudaStream_t stream) {
    const size_t required=s.scratch_bytes(false);
    if (!required || bytes<required || !ids || !weights || !input || !gate ||
        !up || !down || !output || !scratch ||
        ((uintptr_t(input)|uintptr_t(gate)|uintptr_t(up)|uintptr_t(down)|
          uintptr_t(output)|uintptr_t(scratch))&15)) return cudaErrorInvalidValue;
    const size_t routes=size_t(s.tokens)*s.slots;
    auto* mid=static_cast<__nv_bfloat16*>(scratch);
    auto* values=mid+routes*s.intermediate;
    cudaError_t rc;
    if (const unsigned capacity=s.tile_capacity(); capacity && bytes>=s.scratch_bytes()) {
        auto* used=reinterpret_cast<unsigned*>(values+routes*s.hidden);
        auto* tiles=reinterpret_cast<expert_detail::ExpertTile*>(used+1);
        expert_detail::group<<<1,256,0,stream>>>(ids,unsigned(routes),s.experts,used,tiles,capacity);
        rc=cudaGetLastError();
        if (rc!=cudaSuccess) return rc;
        expert_detail::grouped_project<true><<<dim3(s.intermediate/64,capacity),128,0,stream>>>(
            s,used,tiles,input,gate,up,mid);
        rc=cudaGetLastError();
        if (rc!=cudaSuccess) return rc;
        expert_detail::grouped_project<false><<<dim3(s.hidden/64,capacity),128,0,stream>>>(
            s,used,tiles,mid,down,nullptr,values);
    } else {
        expert_detail::project<true><<<unsigned(routes*s.intermediate/8),256,0,stream>>>(
            s,ids,input,gate,up,mid);
        rc=cudaGetLastError();
        if (rc!=cudaSuccess) return rc;
        expert_detail::project<false><<<unsigned(routes*s.hidden/8),256,0,stream>>>(
            s,ids,mid,down,nullptr,values);
    }
    rc=cudaGetLastError();
    if (rc!=cudaSuccess) return rc;
    expert_detail::combine<<<unsigned((size_t(s.tokens)*s.hidden+255)/256),256,0,stream>>>(
        s,values,weights,output);
    return cudaGetLastError();
}
} // namespace muxrt::cuda
