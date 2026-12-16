#pragma once
#include "bf16_pair.cuh"

namespace muxrt::cuda::bf16_dual {
using B=__nv_bfloat16;

// Each group reads a weight once and keeps independent FP32 sums.
// The lane count and fold order match the single-row reductions tested
// on SM120. Launch with a multiple of 32 threads and complete rows.
template<unsigned K,unsigned Lanes,unsigned Inputs=2>
__global__ void product(const B* w,const B* x,B* y,unsigned rows) {
    static_assert((Lanes==16 || Lanes==32) && K%Lanes==0);
    const unsigned lane=threadIdx.x%Lanes;
    const unsigned row=(blockIdx.x*blockDim.x+threadIdx.x)/Lanes;
    w+=row*K;
    static_assert(Inputs>=2 && Inputs<=4);
    float sums[Inputs]={};
    // Two output rows per warp need less unrolling to hide load
    // latency. Keep the longer loop body for a full warp per row.
    constexpr unsigned Unroll=Lanes==16 ? 4 : 16;
    #pragma unroll Unroll
    for(unsigned i=lane;i<K;i+=Lanes) {
        float value=float(__ldcs(w+i));
        #pragma unroll
        for(unsigned r=0;r<Inputs;++r)
            sums[r]=__fmaf_rn(value,float(x[r*K+i]),sums[r]);
    }
    #pragma unroll
    for(unsigned r=0;r<Inputs;++r) {
        #pragma unroll
        for(int step=Lanes/2;step;step/=2)
            sums[r]+=__shfl_xor_sync(0xffffffff,sums[r],step);
        if(!lane) y[r*rows+row]=B(sums[r]);
    }
}

// Consume each cached tile once for independent gate/up vectors.
template<unsigned K,unsigned Rows,unsigned Inputs=2>
__global__ void cached_product(const unsigned* packed,const B* original,const B* x,B* y) {
    static_assert(K%16==0 && Rows%64==0);
    unsigned lane=threadIdx.x%32,c=lane%4,g=lane/4;
    unsigned warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    unsigned row=warp*16+g;
    auto source=reinterpret_cast<const unsigned*>(original);
    static_assert(Inputs>=2 && Inputs<=4);
    float acc[Inputs][4][2]={};
    #pragma unroll 8
    for(unsigned i=0;i<K/16;++i) {
        auto a=muxrt::cuda::bf16_pair::load<K,Rows>(packed,source,warp,row,lane,i);
        #pragma unroll
        for(int j=0;j<4;++j) {
            __nv_bfloat162 b;
            memcpy(&b,&a.x[j],4);
            float2 w=__bfloat1622float2(b);
            #pragma unroll
            for(int r=0;r<Inputs;++r) {
                auto v=__bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(x+r*K)[i*8+c+j/2*4]);
                acc[r][j][0]=__fmaf_rn(w.x,v.x,acc[r][j][0]);
                acc[r][j][1]=__fmaf_rn(w.y,v.y,acc[r][j][1]);
            }
        }
    }
    #pragma unroll
    for(int r=0;r<Inputs;++r) {
        #pragma unroll
        for(int j=0;j<2;++j) {
            float a=acc[r][j][0]+acc[r][j+2][0], b=acc[r][j][1]+acc[r][j+2][1];
            #pragma unroll
            for(int step=2;step;step/=2) {
                a+=__shfl_xor_sync(0xffffffff,a,step);
                b+=__shfl_xor_sync(0xffffffff,b,step);
            }
            if(!c) y[r*Rows+row+j*8]=B(a+b);
        }
    }
}
} // namespace muxrt::cuda::bf16_dual
