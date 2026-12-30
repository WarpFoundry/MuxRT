#include <cuda_fp4.h>
extern "C" __global__ void unpack(const unsigned char* code,__half2_raw* out) {
    auto i=blockDim.x*blockIdx.x+threadIdx.x;
    out[i]=__nv_cvt_fp4x2_to_halfraw2(code[i],__NV_E2M1);
}
