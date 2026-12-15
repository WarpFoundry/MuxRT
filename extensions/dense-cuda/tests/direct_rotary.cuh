#pragma once
#include "../window_rotary.cuh"

namespace dense::window {
// Frozen decode arithmetic before the shared table.
__global__ void direct_decode(const B* in, float* q, float* k, float* v, Matrix q_norm, Matrix k_norm,
                       const muxrt::cuda::Position* pos, float eps, float theta) {
    const unsigned d=threadIdx.x, head=blockIdx.y*4+threadIdx.y, row=blockIdx.x;
    const bool query=head<32;
    const unsigned offset=row*(query ? 4096 : 1024)+(head%32)*128;
    Matrix weight=query ? q_norm : k_norm;
    const auto src=in+row*6144+head*128+d;
    float data[4], squares[4];
    #pragma unroll
    for(int i=0;i<4;++i) {
        data[i]=float(src[i*32]);
        float t=data[i]*data[i];
        #pragma unroll
        for(int step : {2,4,1}) t+=__shfl_xor_sync(0xffffffff,t,step);
        squares[i]=t;
    }
    float total=(squares[0]+squares[2])+(squares[1]+squares[3]);
    total+=__shfl_xor_sync(0xffffffff,total,16);
    total+=__shfl_xor_sync(0xffffffff,total,8);
    const float scale=rsqrtf(total/128.f+eps);
    #pragma unroll
    for(int i=0;i<4;++i) data[i]=data[i]*scale*float(weight[d+i*32]);
    const auto position=pos[row];
    #pragma unroll
    for(int i=0;i<2;++i) {
        unsigned j=d+i*32;
        float s,c;
        sincosf(position.index*(1.f/powf(theta,float(j)/64)),&s,&c);
        c=bf(c); s=bf(s);
        const float a=data[i],b=data[i+2];
        float lo=__fmaf_rn(c,a,-__fmul_rn(s,b)),hi=__fmaf_rn(c,b,__fmul_rn(s,a));
        if (query) {
            q[offset+j]=bf(lo);
            q[offset+j+64]=bf(hi);
        } else {
            k[offset+j]=bf(lo);
            k[offset+j+64]=bf(hi);
            v[offset+j]=float(src[1024+i*32]);
            v[offset+j+64]=float(src[1024+i*32+64]);
        }
    }
}
} // namespace dense::window
