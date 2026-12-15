#pragma once
#include "bf16_pair.cuh"

namespace muxrt::cuda::bf16_rows {
using B=__nv_bfloat16;

// One warp serves one or two output rows. Each step covers 256 values.
// Adjacent lanes follow contiguous input channels for a strided FP32 sum.
template<unsigned Lanes>
__global__ void encode(const B* original,unsigned* packed,unsigned tiles,unsigned k) {
    unsigned lane=threadIdx.x%32;
    unsigned tile=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    unsigned steps=k/(Lanes*8);
    unsigned row=tile/steps*(32/Lanes)+lane/Lanes;
    auto src=original+row*k+tile%steps*(Lanes*8)+lane%Lanes;
    unsigned a[4],code[4];
    bool fits=true;
    #pragma unroll
    for(unsigned j=0;j<4;++j) {
        unsigned lo=__bfloat16_as_ushort(src[2*j*Lanes]);
        unsigned hi=__bfloat16_as_ushort(src[(2*j+1)*Lanes]);
        a[j]=lo|(hi<<16);
        lo&=32767;
        hi&=32767;
        fits&=(lo>=0x3600 && lo<0x3e00 && hi>=0x3600 && hi<0x3e00);
        code[j]=((a[j]&0x7fff7fff)-0x36003600)|((a[j]&0x80008000)>>4);
    }
    bool raw=!__all_sync(0xffffffff,fits);
    if (!lane) packed[tiles*96+tile]=raw;
    #pragma unroll
    for(unsigned j=0;j<3;++j)
        packed[tile*96+lane+j*32]=raw ? a[j] : code[j]|(((code[3]>>(j*4))&0x000f000f)<<12);
}

template<unsigned K,unsigned Rows,unsigned Lanes=16,unsigned Inputs=1>
__global__ void product(const unsigned* packed,const B* original,const B* x,B* y) {
    static_assert((Lanes==16 || Lanes==32) && K%(8*Lanes)==0);
    const unsigned tid=blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned row=tid/Lanes,lane=tid%Lanes;
    constexpr unsigned steps=K/(8*Lanes);
    const unsigned base=tid/32*steps;
    static_assert(Inputs>=1 && Inputs<=4);
    float sum[Inputs]={};
    #pragma unroll 4
    for(unsigned i=0;i<steps;++i) {
        unsigned col=i*8*Lanes+lane;
        auto p=packed+(base+i)*96+tid%32;
        unsigned a[4]={p[0],p[32],p[64],0};
        if (packed[Rows*K/256*96+base+i]) {
            auto src=original+row*K+col;
            a[3]=unsigned(__bfloat16_as_ushort(src[6*Lanes]))|(unsigned(__bfloat16_as_ushort(src[7*Lanes]))<<16);
        } else {
            a[3]=((a[0]>>12)&0x000f000f)|((a[1]>>8)&0x00f000f0)|((a[2]>>4)&0x0f000f00);
            #pragma unroll
            for(unsigned j=0;j<4;++j) a[j]=bf16_pair::restore(a[j]);
        }
        #pragma unroll
        for(unsigned j=0;j<4;++j) {
            float lo=__uint_as_float(a[j]<<16),hi=__uint_as_float(a[j]&0xffff0000);
            #pragma unroll
            for(unsigned r=0;r<Inputs;++r) {
                auto v=x+r*K+col+2*j*Lanes;
                sum[r]=__fmaf_rn(lo,float(v[0]),sum[r]);
                sum[r]=__fmaf_rn(hi,float(v[Lanes]),sum[r]);
            }
        }
    }
    #pragma unroll
    for(unsigned r=0;r<Inputs;++r) {
        #pragma unroll
        for(int step=Lanes/2;step;step/=2)
            sum[r]+=__shfl_xor_sync(0xffffffff,sum[r],step);
        if(!lane) y[r*Rows+row]=B(sum[r]);
    }
}
} // namespace muxrt::cuda::bf16_rows
