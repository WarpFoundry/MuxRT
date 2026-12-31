#pragma once
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace muxrt::cuda::mx_tile {
// One scale byte per consecutive 32 activation codes. Each warp owns
// a complete block. The caller supplies at least n + n/32 bytes.
__global__ void prepare(const __nv_bfloat16* x,uint8_t* packed,unsigned n) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    float value=float(x[i]),peak=fabsf(value);
    for (int d=16;d;d/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,d));
    int e=peak==0 ? 0 : max(-127,min(127,int(ceilf(log2f(peak/448.f)))));
    __nv_fp8_e4m3 code(ldexpf(value,-e));
    packed[i]=code.__x;
    if (!(i%32)) packed[n+i/32]=uint8_t(e+127);
}
}
