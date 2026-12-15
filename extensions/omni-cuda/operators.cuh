#pragma once
#include "weights.hpp"

namespace omni {
__global__ void affine(float* x, Matrix bias, int dim, int size, bool gelu) {
    int i=blockIdx.x*256+threadIdx.x;
    if (i<size) {
        float v=x[i]+__bfloat162float(bias[i%dim]);
        x[i]=gelu ? v*0.5f*(1+erff(v*0.70710678f)) : v;
    }
}

__global__ void layer_norm(const float* x, float* y, Matrix gamma, Matrix beta) {
    x+=blockIdx.x*1280; y+=blockIdx.x*1280;
    __shared__ float totals[8];
    int d=threadIdx.x;
    float mean=0;
    for (int i=d;i<1280;i+=256) mean+=x[i];
    mean=sum_warp(mean);
    if (!(d%32)) totals[d/32]=mean;
    __syncthreads();
    mean=sum_warp(d%32<8 ? totals[d%32] : 0)/1280;
    __syncthreads();
    float var=0;
    for (int i=d;i<1280;i+=256) var+=(x[i]-mean)*(x[i]-mean);
    var=sum_warp(var);
    if (!(d%32)) totals[d/32]=var;
    __syncthreads();
    float inv=rsqrtf(sum_warp(d%32<8 ? totals[d%32] : 0)/1280+1e-5f);
    for (int i=d;i<1280;i+=256)
        y[i]=(x[i]-mean)*inv*__bfloat162float(gamma[i])+__bfloat162float(beta[i]);
}

__global__ void unroll_audio(const float* x, float* out, int width, int frames, int stride) {
    int row=blockIdx.x;
    for (int i=threadIdx.x;i<width*3;i+=256) {
        int t=row*stride+i%3-1;
        out[row*width*3+i]=t<0 || t>=frames ? 0 : x[t*width+i/3];
    }
}

__global__ void audio_position(float* x) {
    for (int i=threadIdx.x;i<1280;i+=256) {
        float a=blockIdx.x*powf(10000.f,-float(i%640)/639);
        x[blockIdx.x*1280+i]+=i<640 ? sinf(a) : cosf(a);
    }
}

__global__ void pool_audio(const float* x,float* y) {
    x+=blockIdx.x*2560; y+=blockIdx.x*1280;
    for (int i=threadIdx.x;i<1280;i+=256) y[i]=(x[i]+x[i+1280])*0.5f;
}

__global__ void vision_axes(float* q,float* k) {
    int i=blockIdx.x, d=threadIdx.x;
    int pos=d<20 ? i/16*2+i%4/2 : i/4%4*2+i%2;
    float a=pos*powf(10000.f,-float(d%20)/20), s,c;
    sincosf(a,&s,&c);
    auto v=(blockIdx.z ? k : q)+i*1280+blockIdx.y*80;
    float x=v[d], y=v[d+40];
    v[d]=x*c-y*s; v[d+40]=x*s+y*c;
}

// Non-causal attention for one vision window or a two-second audio chunk.
__global__ void full_attention(const float* q,const float* k,const float* v,float* y,int n,int dim) {
    __shared__ float prob[100];
    int r=blockIdx.x, d=threadIdx.x, offset=blockIdx.y*dim;
    if (d<n) {
        float score=0;
        for (int i=0;i<dim;++i) score+=q[r*1280+offset+i]*k[d*1280+offset+i];
        prob[d]=score*rsqrtf(float(dim));
    }
    __syncthreads();
    if (d<32) {
        float peak=-CUDART_INF_F;
        for (int i=d;i<n;i+=32) peak=fmaxf(peak,prob[i]);
        for (int step=16;step;step/=2)
            peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,step));
        float sum=0;
        for (int i=d;i<n;i+=32) sum+=(prob[i]=expf(prob[i]-peak));
        sum=sum_warp(sum);
        for (int i=d;i<n;i+=32) prob[i]/=sum;
    }
    __syncthreads();
    if (d<dim) {
        float sum=0;
        for (int i=0;i<n;++i) sum+=prob[i]*v[i*1280+offset+d];
        y[r*1280+offset+d]=sum;
    }
}
} // namespace omni
