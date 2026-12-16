#pragma once
#include <muxrt/bf16_prefill.cuh>

namespace phase {
using B=__nv_bfloat16;

// Diagnostic alternative for resident projections. One warp streams eight
// output rows in K order. Repeat valid inputs only inside the MMA fragment.
template<unsigned M,unsigned K,unsigned N>
__global__ void narrow(const B* w,const B* x,B* y) {
    static_assert(M%8==0 && K%16==0 && N>=1 && N<=4);
    using namespace muxrt::cuda::bf16_detail;
    unsigned warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    unsigned g=threadIdx.x%32/4,c=threadIdx.x%4;
    auto a=reinterpret_cast<const unsigned*>(x+(g%N)*K)+c;
    auto b=reinterpret_cast<const unsigned*>(w+(warp*8+g)*K)+c;
    F sum={};
    #pragma unroll 8
    for(unsigned i=0;i<K/2;i+=8) {
        A input={{a[i],a[i],a[i+4],a[i+4]}};
        R weight={{b[i],b[i+4]}};
        dot(sum,input,weight);
    }
    if(g<N)
        reinterpret_cast<unsigned*>(y+g*M)[warp*4+c]=pair(sum.x[0],sum.x[1]);
}
} // namespace phase
