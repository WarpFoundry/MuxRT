#pragma once
#include "clip.cuh"
#include "../cuda-common/spatial.cuh"

namespace sd15::ops {
using muxrt_cuda::blocks;
using muxrt_cuda::product;

// Latent projections have only four input channels.
__global__ void small(const half* a,const half* b,half* dst,const half* bias,int size,int n,int k) {
    int idx=blockIdx.x*256+threadIdx.x;
    if(idx>=size) return;
    float sum=float(bias[idx%n]);
    for(int d=0;d<k;++d) sum+=float(a[idx/n*k+d])*float(b[idx%n*k+d]);
    dst[idx]=__float2half(sum);
}

__global__ void reorder(const half* src,half* dst,int in,int size) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i<size) dst[i]=src[i/(9*in)*(9*in)+i%in*9+i/in%9];
}

template<int width>
__global__ void patches(const half* x,half* y,int c,int side,int stride,int start,int size) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=size) return;
    int step=c/width,at=i/step,p=start+at/9,d=side/stride;
    int r=(p/d%d)*stride+at/3%3-1,s=(p%d)*stride+at%3-1;
    int j=((p/(d*d)*side+r)*side+s)*step+i%step;
    using Vec=typename std::conditional<width==8,int4,int2>::type;
    reinterpret_cast<Vec*>(y)[i]=r>=0 && r<side && s>=0 && s<side ?
        reinterpret_cast<const Vec*>(x)[j] : Vec{};
}

__global__ void up(const half* x,half* y,int c,int side,int size) {
    muxrt_cuda::nearest2x(x,y,c,side,size);
}

__global__ void concat(const half* a,const half* b,half* y,int ca,int cb,int size) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=size) return;
    int p=i/(ca+cb),c=i%(ca+cb);
    y[i]=c<ca ? a[p*ca+c] : b[p*cb+c-ca];
}

__global__ void group(const half* x,half* y,const half* w,const half* b,
                      int pixels,int c,float eps,bool activate) {
    muxrt_cuda::group_norm_hwc(x,y,w,b,pixels,c,32,eps,activate);
}

using muxrt_cuda::softmax;
using muxrt_cuda::transpose;
using muxrt_cuda::add;

__global__ void silu(half* x,int size) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i<size) {float v=x[i];x[i]=__float2half(v/(1.f+expf(-v)));}
}
__global__ void geglu(const half* x,half* y,int c,int size) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=size) return;
    int j=i/c*2*c+i%c;
    float v=x[j+c];
    y[i]=__float2half(float(x[j])*v*0.5f*(1.f+erff(v*0.70710678f)));
}
}
