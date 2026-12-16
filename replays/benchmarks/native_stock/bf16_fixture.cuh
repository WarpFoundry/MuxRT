#pragma once
#include <cuda_bf16.h>
#include <stdexcept>
#include <string>

using B=__nv_bfloat16;
template<class T> void check(T status) {
    if(status) throw std::runtime_error(std::to_string(int(status)));
}
template<class T> T* alloc(unsigned n) {
    T* p;
    check(cudaMalloc(&p,n*sizeof(T)));
    return p;
}
__global__ void init(B* dest,unsigned seed) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned x=i+seed;
    x=(x^(x>>16))*0x7feb352du;
    x=(x^(x>>15))*0x846ca68bu;
    x^=x>>16;
    dest[i]=__ushort_as_bfloat16((x&0x807fu)|((120+(x>>16)%9)<<7));
}
__global__ void compare(const B* output,const B* reference,unsigned* errors) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(__bfloat16_as_ushort(output[i])!=__bfloat16_as_ushort(reference[i])) atomicAdd(errors,1u);
}
