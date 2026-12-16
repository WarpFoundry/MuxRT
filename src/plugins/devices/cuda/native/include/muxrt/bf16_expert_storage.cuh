#pragma once
#include "expert_shape.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace muxrt::cuda::expert_detail {
// In-place, one warp per 256 values. Keep a sign bit and 11 bits of
// magnitude delta. Spread the fourth pair across the high nibbles of
// three coalesced words per lane. Wide ranges retain all 512 original bytes.
static __global__ void pack(__nv_bfloat16* w,unsigned* meta) {
    unsigned lane=threadIdx.x%32;
    unsigned t=blockIdx.x*8+threadIdx.x/32;
    unsigned* base=reinterpret_cast<unsigned*>(w)+size_t(t)*128;
    unsigned a[4];
    memcpy(a,base+4*lane,16);
    unsigned lo=32767,hi=0;
    #pragma unroll
    for (int j=0;j<4;++j) {
        unsigned x=a[j]&32767,y=(a[j]>>16)&32767;
        lo=min(lo,min(x,y));
        hi=max(hi,max(x,y));
    }
    lo=__reduce_min_sync(0xffffffff,lo);
    hi=__reduce_max_sync(0xffffffff,hi);
    unsigned offset=lo|(lo<<16);
    if (!lane) meta[t]=hi-lo>2047 ? ~0u : offset;
    if (hi-lo>2047) return;
    #pragma unroll
    for(int j=0;j<4;++j)
        a[j]=((a[j]&0x7fff7fff)-offset)|((a[j]&0x80008000)>>4);
    __syncwarp();
    #pragma unroll
    for(unsigned j=0;j<3;++j)
        base[32*j+lane]=a[j]|(((a[3]>>(4*j))&0x000f000f)<<12);
}

__device__ inline uint4 unpack(const __nv_bfloat16* w,const unsigned* meta,size_t i) {
    const size_t t=i/256;
    const unsigned* base=reinterpret_cast<const unsigned*>(w)+t*128;
    const unsigned lane=(i%256)/8;
    unsigned a[4]={base[lane],base[lane+32],base[lane+64]};
    const unsigned offset=meta[t];
    if (offset==~0u) return *reinterpret_cast<const uint4*>(w+i);
    a[3]=((a[0]>>12)&0x000f000f)|((a[1]>>8)&0x00f000f0)|((a[2]>>4)&0x0f000f00);
    #pragma unroll
    for(int j=0;j<4;++j)
        a[j]=((a[j]&0x07ff07ff)+offset)|((a[j]&0x08000800)<<4);
    return {a[0],a[1],a[2],a[3]};
}

} // namespace muxrt::cuda::expert_detail

namespace muxrt::cuda {
// Encode once after upload, before any graph uses the matrices. Keep the
// disjoint index alive for the same lifetime as the mutated device stacks.
inline cudaError_t bf16_pack_experts(ExpertShape s,__nv_bfloat16* gate,
        __nv_bfloat16* up,__nv_bfloat16* down,unsigned* index,size_t bytes,
        cudaStream_t stream) {
    const size_t required=s.packed_index_bytes();
    if (!required || bytes<required || !index || (uintptr_t(index)&3) ||
        !gate || !up || !down || ((uintptr_t(gate)|uintptr_t(up)|uintptr_t(down))&15))
        return cudaErrorInvalidValue;
    const size_t tiles=required/(3*sizeof(unsigned));
    __nv_bfloat16* stacks[]={gate,up,down};
    for (unsigned i=0;i<3;++i) {
        expert_detail::pack<<<unsigned(tiles/8),256,0,stream>>>(stacks[i],index+i*tiles);
        auto rc=cudaGetLastError();
        if (rc!=cudaSuccess) return rc;
    }
    return cudaSuccess;
}
} // namespace muxrt::cuda
