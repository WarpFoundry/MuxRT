#pragma once
#include "reduce.cuh"

namespace muxrt_cuda {
// For planar data each channel is a separate image with one component.
// For interleaved data each pixel has 'components' adjacent elements.
template<class Input,class T>
__device__ __forceinline__ void nearest2x(Input x,T* y,int components,int side,int size) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=size) return;
    int p=i/components;
    int src=(p/(4*side))*side+p%(2*side)/2;
    y[i]=x[src*components+i%components];
}

// One 256-thread block per group. Preserve each layout's original element
// order and accumulate both passes in FP32. CHW joins can be virtual and
// may carry a per-channel time bias, so stage that sum in the output.
template<bool Interleaved,class Input,class T>
__device__ __forceinline__ void group_norm(Input x,T* y,const T* time,const T* w,const T* b,
        int start,int count,int pixels,int channels,int group_width,float eps,bool activate) {
    auto index=[=](int i) {
        if constexpr (Interleaved) return start+i/group_width*channels+i%group_width;
        else return start+i;
    };
    float mean=0,inv=0;
    for (int pass=0;pass<2;++pass) {
        float sum=0;
        for (int i=threadIdx.x;i<count;i+=256) {
            int j=index(i);
            if constexpr (Interleaved) {
                // Retain the two-pass expression. Splitting the passes changes
                // FP32 contraction under native and JIT compilation.
                float v=float(x[j])-mean;
                sum+=pass ? v*v : v;
            } else if (!pass) {
                float v=x[j]+(time ? time[j/pixels] : 0.f);
                y[j]=v;
                sum+=v;
            } else {
                float v=y[j]-mean;
                sum=fmaf(v,v,sum);
            }
        }
        float value=reduce(sum)/count;
        if (pass) inv=rsqrtf(value+eps);
        else mean=value;
    }
    for (int i=threadIdx.x;i<count;i+=256) {
        int j=index(i),c=Interleaved ? j%channels : j/pixels;
        float input=Interleaved ? float(x[j]) : float(y[j]);
        float v=(input-mean)*inv*float(w[c])+float(b[c]);
        y[j]=T(activate ? v/(1.f+expf(-v)) : v);
    }
}

template<class Input>
__device__ __forceinline__ void group_norm_chw(Input x,float* y,const float* time,const float* w,
        const float* b,int count,int pixels,float eps,bool activate) {
    group_norm<false>(x,y,time,w,b,blockIdx.x*count,count,pixels,0,0,eps,activate);
}

template<class T>
__device__ __forceinline__ void group_norm_hwc(const T* x,T* y,const T* w,const T* b,
        int pixels,int channels,int groups,float eps,bool activate) {
    int width=channels/groups;
    int start=blockIdx.x/groups*pixels*channels+blockIdx.x%groups*width;
    group_norm<true>(x,y,static_cast<const T*>(nullptr),w,b,start,pixels*width,pixels,channels,width,eps,activate);
}
} // namespace muxrt_cuda
