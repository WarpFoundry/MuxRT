#pragma once
#include "bf16_prefill.cuh"

namespace muxrt::cuda::bf16_pair {
using namespace bf16_detail;

// A 16x16 BF16 tile has four 32-bit words per lane in MMA order.
// Keep three words plus one flag per warp. The original matrix stays
// resident for GEMM and provides the fourth word on exceptional tiles.
inline constexpr size_t bytes(unsigned rows,unsigned k) {
    return size_t(rows)*k/256*97*sizeof(unsigned);
}

__global__ void encode(const B* original,unsigned* packed,unsigned tiles,unsigned k) {
    unsigned lane=threadIdx.x%32;
    unsigned tile=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    unsigned row=tile/(k/16)*16+lane/4;
    auto p=reinterpret_cast<const unsigned*>(original)+row*k/2+tile%(k/16)*8+lane%4;
    unsigned a[4]={p[0],p[k*4],p[4],p[k*4+4]},codes[4];
    bool fits=true;
    #pragma unroll
    for(int j=0;j<4;++j) {
        unsigned lo=a[j]&32767,hi=(a[j]>>16)&32767;
        fits&=(lo>=0x3600 && lo<0x3e00 && hi>=0x3600 && hi<0x3e00);
        codes[j]=((a[j]&0x7fff7fff)-0x36003600)|((a[j]&0x80008000)>>4);
    }
    bool raw=!__all_sync(0xffffffff,fits);
    if(!lane) packed[tiles*96+tile]=raw;
    // Distribute the fourth pair's two 12-bit codes over six spare nibbles.
    #pragma unroll
    for(int j=0;j<3;++j)
        packed[tile*96+lane+j*32]=raw ? a[j] : codes[j]|(((codes[3]>>(j*4))&0x000f000f)<<12);
}

__device__ inline unsigned restore(unsigned word) {
    return ((word&0x07ff07ff)+0x36003600)|((word&0x08000800)<<4);
}

template<unsigned K,unsigned Rows>
__global__ void product(const unsigned* packed,const B* original,const B* x,B* y) {
    static_assert(K%16==0 && Rows%64==0);
    unsigned lane=threadIdx.x%32,c=lane%4,g=lane/4;
    unsigned warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    unsigned row=warp*16+g;
    auto vec=reinterpret_cast<const unsigned*>(x+(g%2)*K)+c;
    auto source=reinterpret_cast<const unsigned*>(original);
    F acc={};
    #pragma unroll 8
    for(unsigned i=0;i<K/16;++i) {
        A a;
        unsigned tile=warp*(K/16)+i;
        auto p=packed+tile*96+lane;
        unsigned u=p[0],v=p[32],s=p[64];
        if(packed[Rows*K/256*96+tile]) {
            a={{u,v,s,source[(row+8)*K/2+i*8+4+c]}};
        } else {
            unsigned d=((u>>12)&0x000f000f)|((v>>8)&0x00f000f0)|((s>>4)&0x0f000f00);
            a={{restore(u),restore(v),restore(s),restore(d)}};
        }
        R b={{vec[i*8],vec[i*8+4]}};
        dot(acc,a,b);
    }
    if(!c) {
        y[row]=B(acc.x[0]);
        y[Rows+row]=B(acc.x[1]);
        y[row+8]=B(acc.x[2]);
        y[Rows+row+8]=B(acc.x[3]);
    }
}
} // namespace muxrt::cuda::bf16_pair
