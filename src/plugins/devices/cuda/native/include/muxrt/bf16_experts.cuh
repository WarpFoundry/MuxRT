#pragma once
#include "bf16_expert_tiles.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace muxrt::cuda {

namespace expert_detail {
using B=__nv_bfloat16;

template<bool Packed=false>
__device__ inline float dot(const B* x,const B* w,unsigned n,const unsigned* index=nullptr,size_t offset=0) {
    float sum=0;
    for (size_t i=(threadIdx.x%32)*8;i<n;i+=256) {
        uint4 a=*reinterpret_cast<const uint4*>(x+i);
        uint4 b=Packed ? unpack(w,index,offset+i) : *reinterpret_cast<const uint4*>(w+offset+i);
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

template<bool Packed,bool Activate,bool Interleaved=false>
__global__ void project(ExpertShape s,const int* ids,const B* input,
                        const B* matrix,const B* up,B* output,const unsigned* index,const float* weights=nullptr) {
    const unsigned n=Activate?s.hidden:s.intermediate;
    const unsigned m=Activate?s.intermediate:s.hidden;
    // Adjacent blocks visit the same output columns across routes so that
    // repeated experts can reuse weight lines before the next tile displaces them.
    const size_t linear=size_t(blockIdx.x)*8+threadIdx.x/32;
    const size_t route=Interleaved ? blockIdx.x : linear/m;
    const unsigned column=Interleaved ? blockIdx.y*8+threadIdx.x/32 : linear%m;
    const size_t row=Interleaved ? route*m+column : linear;
    const unsigned expert=ids[route];
    float value=0;
    if (expert<s.experts) {
        const size_t offset=(size_t(expert)*m+column)*n;
        const B* x=input+(Activate?route/s.slots:route)*n;
        value=dot<Packed>(x,matrix,n,index,offset);
        if constexpr (Activate) {
            const auto* second=Packed ? index+size_t(s.experts)*m*n/256 : nullptr;
            float other=dot<Packed>(x,up,n,second,offset);
            value=activate(value,other,s.limit);
        }
    }
    if (!(threadIdx.x%32)) {
        if constexpr (Interleaved && !Activate) {
            // Preserve the BF16 rounding boundary before the weighted sum.
            if (weights) value=fmaf(weights[route],float(B(value)),0.f);
        }
        output[row]=B(value);
    }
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
template<bool Packed>
inline cudaError_t launch_experts(ExpertShape s,const int* ids,const float* weights,
        const __nv_bfloat16* input,const __nv_bfloat16* gate,const __nv_bfloat16* up,
        const __nv_bfloat16* down,__nv_bfloat16* output,void* scratch,size_t bytes,
        cudaStream_t stream,ExpertPlan plan,const unsigned* index) {
    const size_t required=s.scratch_bytes(false);
    if (!required || bytes<required || !ids || !weights || !input || !gate ||
        !up || !down || !output || !scratch ||
        ((uintptr_t(input)|uintptr_t(gate)|uintptr_t(up)|uintptr_t(down)|
          uintptr_t(output)|uintptr_t(scratch))&15)) return cudaErrorInvalidValue;
    const size_t routes=size_t(s.tokens)*s.slots;
    auto* mid=static_cast<__nv_bfloat16*>(scratch);
    auto* values=mid+routes*s.intermediate;
    cudaError_t rc;
    const auto* last=Packed ? index+2*(size_t(s.experts)*s.hidden*s.intermediate/256) : nullptr;
    const auto path=plan.select(s,bytes);
    if (path==ExpertPath::grouped) {
        auto* used=reinterpret_cast<unsigned*>(values+routes*s.hidden);
        auto* tiles=reinterpret_cast<expert_detail::ExpertTile*>(used+1);
        auto grouped=[&](auto count) {
            constexpr unsigned tiles_per_warp=decltype(count)::value;
            constexpr unsigned rows=8*tiles_per_warp;
            const unsigned capacity=(routes+rows-1)/rows+s.experts;
            auto* indices=reinterpret_cast<uint16_t*>(tiles+capacity);
            expert_detail::group<rows><<<1,256,0,stream>>>(ids,unsigned(routes),s.experts,used,tiles,indices);
            auto status=cudaGetLastError();
            if (status!=cudaSuccess) return status;
            expert_detail::grouped_project<true,Packed,tiles_per_warp>
                <<<dim3(s.intermediate/64,capacity),128,0,stream>>>(
                    s,used,tiles,indices,input,gate,up,mid,index);
            status=cudaGetLastError();
            if (status!=cudaSuccess) return status;
            expert_detail::grouped_project<false,Packed,tiles_per_warp>
                <<<dim3(s.hidden/64,capacity),128,0,stream>>>(
                    s,used,tiles,indices,mid,down,nullptr,values,last);
            return cudaGetLastError();
        };
        rc=plan.reuse_tiles(s) ? grouped(std::integral_constant<unsigned,4>{})
                               : grouped(std::integral_constant<unsigned,1>{});
        if (rc!=cudaSuccess) return rc;
    } else if (path==ExpertPath::interleaved) {
        expert_detail::project<Packed,true,true><<<dim3(unsigned(routes),s.intermediate/8),256,0,stream>>>(
            s,ids,input,gate,up,mid,index);
        rc=cudaGetLastError();
        if (rc!=cudaSuccess) return rc;
        expert_detail::project<Packed,false,true><<<dim3(unsigned(routes),s.hidden/8),256,0,stream>>>(
            s,ids,mid,down,nullptr,s.slots==1?output:values,last,s.slots==1?weights:nullptr);
        if (s.slots==1) return cudaGetLastError();
    } else {
        expert_detail::project<Packed,true><<<unsigned(routes*s.intermediate/8),256,0,stream>>>(
            s,ids,input,gate,up,mid,index);
        rc=cudaGetLastError();
        if (rc!=cudaSuccess) return rc;
        expert_detail::project<Packed,false><<<unsigned(routes*s.hidden/8),256,0,stream>>>(
            s,ids,mid,down,nullptr,values,last);
    }
    rc=cudaGetLastError();
    if (rc!=cudaSuccess) return rc;
    expert_detail::combine<<<unsigned((size_t(s.tokens)*s.hidden+255)/256),256,0,stream>>>(
        s,values,weights,output);
    return cudaGetLastError();
}

// Caller owns disjoint scratch through stream completion. Invalid ids contribute
// zero with finite weights. Supply the index only for bf16_pack_experts stacks.
inline cudaError_t bf16_experts(ExpertShape s,const int* ids,const float* weights,
        const __nv_bfloat16* input,const __nv_bfloat16* gate,const __nv_bfloat16* up,
        const __nv_bfloat16* down,__nv_bfloat16* output,void* scratch,size_t bytes,
        cudaStream_t stream,ExpertPlan plan={},const unsigned* index=nullptr) {
    if (index && (!s.packed_index_bytes() || (uintptr_t(index)&3))) return cudaErrorInvalidValue;
    auto launch=index ? launch_experts<true> : launch_experts<false>;
    return launch(s,ids,weights,input,gate,up,down,output,scratch,bytes,stream,plan,index);
}
} // namespace muxrt::cuda
