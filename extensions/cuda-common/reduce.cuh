#pragma once
#include <cuda_runtime.h>

namespace muxrt_cuda {
// Fixed 256-thread tree. The final barrier allows a second reduction to
// reuse the shared array after every warp has read the previous result.
__device__ float reduce(float value,bool maximum=false) {
    __shared__ float buf[256];
    int t=threadIdx.x;
    buf[t]=value;
    __syncthreads();
    for(int k=128;k;k/=2) {
        if(t<k) buf[t]=maximum ? fmaxf(buf[t],buf[t+k]) : buf[t]+buf[t+k];
        __syncthreads();
    }
    float result=buf[0];
    __syncthreads();
    return result;
}
} // namespace muxrt_cuda
