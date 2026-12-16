#pragma once
#include <cuda_bf16.h>
#include <muxrt/paged_attention.cuh>

namespace dense::window {
using B=__nv_bfloat16;
using Matrix=const B*;
__device__ inline float bf(float x) { return float(B(x)); }

// The model owns one immutable table indexed by absolute token position.
__global__ void coefficients(float theta,float2* table) {
    unsigned d=threadIdx.x;
    float s,c;
    sincosf(blockIdx.x*(1.f/powf(theta,float(d)/64)),&s,&c);
    table[blockIdx.x*64+d]=make_float2(bf(c),bf(s));
}

// Standard 64-channel MHA. The even entries of the 128-channel
// coefficient table have the same frequencies as a 64-channel head.
__global__ void append_mha64(const B* qkv,B* query,const muxrt::cuda::Position* positions,
                             const float2* table,const uint32_t* pages,B* keys,B* values) {
    const unsigned row=blockIdx.x, d=threadIdx.x;
    const unsigned hidden=gridDim.y*64;
    const auto pos=positions[row];
    const unsigned channel=blockIdx.y*64+d;
    const unsigned slot=pages[pos.table+pos.index/16]*16+pos.index%16;
    const auto cs=table[pos.index*64+2*d];
    const auto src=qkv+row*3*hidden+channel;
    #pragma unroll
    for (unsigned i=0;i<2;++i) {
        const float a=float(src[i*hidden]), b=float(src[i*hidden+32]);
        auto dst=(i ? keys+slot*hidden : query+row*hidden)+channel;
        dst[0]=B(__fmaf_rn(cs.x,a,-__fmul_rn(cs.y,b)));
        dst[32]=B(__fmaf_rn(cs.x,b,__fmul_rn(cs.y,a)));
    }
    values[slot*hidden+channel]=src[2*hidden];
    values[slot*hidden+channel+32]=src[2*hidden+32];
}

// Four contiguous 32-channel stripes per warp. The two rows of
// rotary coefficients also cover the two halves of each KV vector.
template<unsigned Heads=32>
__global__ void rotate_decode(const B* in, float* q, float* k, float* v, Matrix q_norm, Matrix k_norm,
                       const muxrt::cuda::Position* pos, float eps, const float2* table) {
    const unsigned d=threadIdx.x, head=blockIdx.y*4+threadIdx.y, row=blockIdx.x;
    const bool query=head<Heads;
    const unsigned offset=row*(query ? Heads*128 : 1024)+(head%Heads)*128;
    Matrix weight=query ? q_norm : k_norm;
    const auto src=in+row*(Heads+16)*128+head*128+d;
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
        const auto coeff=table[position.index*64+j];
        const float c=coeff.x,s=coeff.y;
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

// Two adjacent channels and their rotary partners per lane. Preserve
// the previous sum tree by folding distance 1 locally and 32 across lanes.
template<unsigned Heads=32>
__global__ void append_rotary(const B* in,B* q,Matrix q_norm,Matrix k_norm,
                              const muxrt::cuda::Position* pos,float eps,const float2* table,
                              const uint32_t* pages,B* keys,B* values) {
    const unsigned lane=threadIdx.x,head=blockIdx.y*4+threadIdx.y,row=blockIdx.x;
    const bool query=head<Heads;
    auto src=reinterpret_cast<const __nv_bfloat162*>(in)+row*(Heads+16)*64+head*64+lane;
    auto weight=reinterpret_cast<const __nv_bfloat162*>(query ? q_norm : k_norm)+lane;
    float2 data[2];
    float sums[2];
    #pragma unroll
    for(unsigned i=0;i<2;++i) {
        float2 x=data[i]=__bfloat1622float2(src[32*i]);
        float a=x.x*x.x,b=x.y*x.y;
        #pragma unroll
        for(int step : {1,2}) {
            a+=__shfl_xor_sync(0xffffffff,a,step);
            b+=__shfl_xor_sync(0xffffffff,b,step);
        }
        sums[i]=a+b;
    }
    float total=sums[0]+sums[1];
    #pragma unroll
    for(int step : {16,8,4}) total+=__shfl_xor_sync(0xffffffff,total,step);
    const float scale=rsqrtf(total/128.f+eps);
    #pragma unroll
    for(unsigned i=0;i<2;++i) {
        float2 w=__bfloat1622float2(weight[32*i]);
        data[i].x=data[i].x*scale*w.x;
        data[i].y=data[i].y*scale*w.y;
    }
    auto coeff=reinterpret_cast<const float4*>(table)[pos[row].index*32+lane];
    auto a=data[0],b=data[1];
    auto lo=__floats2bfloat162_rn(__fmaf_rn(coeff.x,a.x,-__fmul_rn(coeff.y,b.x)),
                                  __fmaf_rn(coeff.z,a.y,-__fmul_rn(coeff.w,b.y)));
    auto hi=__floats2bfloat162_rn(__fmaf_rn(coeff.x,b.x,__fmul_rn(coeff.y,a.x)),
                                  __fmaf_rn(coeff.z,b.y,__fmul_rn(coeff.w,a.y)));
    auto dst=reinterpret_cast<__nv_bfloat162*>(q);
    size_t offset=row*Heads*64+head*64+lane;
    if (!query) {
        const auto p=pos[row];
        offset=((size_t(pages[p.table+p.index/16])*16+p.index%16)*8+head-Heads)*64+lane;
        dst=reinterpret_cast<__nv_bfloat162*>(keys);
        auto v=reinterpret_cast<__nv_bfloat162*>(values)+offset;
        v[0]=src[512];
        v[32]=src[544];
    }
    dst[offset]=lo;
    dst[offset+32]=hi;
}
} // namespace dense::window
