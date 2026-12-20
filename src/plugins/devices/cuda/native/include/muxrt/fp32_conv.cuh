#pragma once
#include <cuda_runtime.h>

namespace muxrt::cuda {

// Coordinates are already checked against the logical image before
// mapping a virtual 2x nearest-neighbour image to its physical source.
template<bool Upsampled>
__device__ __forceinline__ int chw_offset(int c,int y,int x,int width) {
    if constexpr (Upsampled) {
        width>>=1;
        x>>=1;
        y>>=1;
    }
    return (c*width+y)*width+x;
}

// 128 threads per block. OIHW weights, square CHW input, 3x3 correlation.
// Stride 1 uses symmetric padding, stride 2 pads on the right and bottom.
// Output side must be a power of two. Preserve the flattened K order of
// explicit im2col, but gather only a shared 16x32 tile at a time.
template<bool Upsampled=false,class Rows>
__global__ void conv3x3(const float* w, const __grid_constant__ Rows rows, const float* bias,
                        int out, int in, int side, int stride, bool activate) {
    auto [x,y,skip]=rows.get();
    __shared__ float a[64][17], b[16][32];
    const int tid=threadIdx.x, row0=blockIdx.y*64, col0=blockIdx.x*32;
    const int pixels=side*side, width=side*stride, col=col0+tid%32;
    const int u=(col&(side-1))*stride-(stride==1);
    const int v=(col>>(__ffs(side)-1))*stride-(stride==1);
    float acc[4][4]={};
    for (int k=0;k<in;k+=16) {
        #pragma unroll
        for (int i=tid;i<1024;i+=128) {
            int r=row0+i/16, d=k+i%16;
            a[i/16][i%16]=r<out && d<in ? w[r*in+d] : 0;
        }
        #pragma unroll
        for (int i=tid/32;i<16;i+=4) {
            int d=k+i, h=v+d/3%3, l=u+d%3;
            bool valid=d<in && col<pixels && unsigned(h)<unsigned(width) && unsigned(l)<unsigned(width);
            b[i][tid%32]=valid ? x[chw_offset<Upsampled>(d/9,h,l,width)] : 0;
        }
        __syncthreads();
        #pragma unroll
        for (int d=0;d<16;++d)
            for (int i=0;i<4;++i)
                for (int j=0;j<4;++j)
                    acc[i][j]+=a[tid/8+16*i][d]*b[d][tid%8+8*j];
        __syncthreads();
    }
    #pragma unroll
    for (int i=0;i<4;++i) {
        int r=row0+tid/8+16*i;
        for (int j=0;j<4;++j) {
            int c=col0+tid%8+8*j, index=r*pixels+c;
            if (r<out && c<pixels) {
                float value=acc[i][j]+bias[r];
                if (skip) value+=skip[index];
                y[index]=activate ? value/(1.f+expf(-value)) : value;
            }
        }
    }
}
} // namespace muxrt::cuda
