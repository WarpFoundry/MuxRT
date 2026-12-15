#pragma once
#include <cuda_bf16.h>

namespace muxrt::cuda {
// A warp streams two rows, preserving the 16-lane reduction used
// for the 2560- and 4096-wide BF16 decode projections on SM120.
template<unsigned K,class T>
__global__ void bf16_vector_product(const __nv_bfloat16* w,const T* x,__nv_bfloat16* y) {
    static_assert(K%16==0);
    const unsigned lane=threadIdx.x%16;
    const unsigned row=blockIdx.x*2+threadIdx.x/16;
    w+=row*K;
    float sum=0;
    #pragma unroll 32
    for(unsigned i=lane;i<K;i+=16)
        sum=__fmaf_rn(float(__ldcs(w+i)),float(__nv_bfloat16(x[i])),sum);
    #pragma unroll
    for(int step=8;step;step/=2) sum+=__shfl_xor_sync(0xffffffff,sum,step);
    if(!lane) y[row]=__nv_bfloat16(sum);
}

} // namespace muxrt::cuda
