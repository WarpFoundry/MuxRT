// Check all pairs with the experimental worker's register conversion.
#include <cstdio>
#include "channel_prefill.cuh"

__global__ void verify(int* mismatches) {
    unsigned v=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned packed=dense::expand_pair(__byte_perm(v,0x64,0x4140));
    __half2 pair;
    memcpy(&pair,&packed,4);
    float2 decoded=__half22float2(pair);
    int low=int((v&255)^128)-128, high=int((v>>8)^128)-128;
    if (decoded.x!=low || decoded.y!=high) atomicAdd(mismatches,1);
}

int main() {
    int* count;
    if (cudaMallocManaged(&count,sizeof(int))!=cudaSuccess) return 2;
    *count=0;
    verify<<<256,256>>>(count);
    if (cudaDeviceSynchronize()!=cudaSuccess) return 2;
    int errors=*count;
    cudaFree(count);
    printf("%d mismatches in 65536 byte pairs\n",errors);
    return errors!=0;
}
