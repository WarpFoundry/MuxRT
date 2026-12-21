#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace muxrt::cuda {
namespace bf16_detail {

using RmsValue = __nv_bfloat16;

__device__ inline float rms_inverse(float sum,int n,float eps) {
    for (int d=16;d;d/=2) sum+=__shfl_xor_sync(0xffffffff,sum,d);
    return rsqrtf(__fmul_rn(sum,1.f/n)+eps);
}

__device__ inline RmsValue rms_scaled(RmsValue a,RmsValue b,float inv) {
    // BF16 rounding before applying the learned scale is observable.
    return RmsValue(float(RmsValue(float(a)*inv))*float(b));
}

// Only the load and store paths depend on alignment. A fixed reduction
// tree makes cached rows invariant to the size of the surrounding chunk.
template<bool Packed,bool Residual=false>
__device__ __forceinline__ void rms_block(const RmsValue* x, const RmsValue* scale, RmsValue* y,
                         int n, float eps, const RmsValue* other=nullptr,int plane_rows=0) {
    constexpr int tiles=8;
    x+=blockIdx.x*n;
    y+=blockIdx.x*n;
    ushort4 data[tiles]{}, weights[tiles]{};
    if constexpr (Packed) {
        #pragma unroll
        for (int t=0;t<tiles;++t) {
            int i=t*32+threadIdx.x;
            if (i<n/4) {
                data[t]=reinterpret_cast<const ushort4*>(x)[i];
                if constexpr (Residual) {
                    const auto b=reinterpret_cast<const ushort4*>(other+blockIdx.x*n)[i];
                    auto add=[](unsigned short x,unsigned short y) {
                        return __bfloat16_as_ushort(__hadd(__ushort_as_bfloat16(x),__ushort_as_bfloat16(y)));
                    };
                    const auto a=data[t];
                    data[t]=make_ushort4(add(a.x,b.x),add(a.y,b.y),add(a.z,b.z),add(a.w,b.w));
                    reinterpret_cast<ushort4*>(y+size_t(plane_rows)*n)[i]=data[t];
                }
                weights[t]=reinterpret_cast<const ushort4*>(scale)[i];
            }
        }
    }

    // Fix the reduction tree across full, prefill, cached and batched rows.
    // One partial accumulates successive tiles in order. Two interleave them.
#ifdef MUXRT_BF16_RMS_PARTIALS
    constexpr int partials=MUXRT_BF16_RMS_PARTIALS;
    static_assert(partials==1 || partials==2);
#else
    constexpr int partials=2;
#endif
    float sum=0;
    #pragma unroll
    for (int group=0;group<partials;++group) {
        float partial[4]{};
        const int blocks=Packed ? tiles : (n+127)/128;
        #pragma unroll
        for (int t=group;t<blocks;t+=partials) {
            int i=4*(t*32+threadIdx.x);
            ushort4 v;
            if constexpr (Packed) v=data[t];
            else {
                auto load=[&](int j) {return i+j<n ? __bfloat16_as_ushort(x[i+j]) : 0;};
                v=make_ushort4(load(0),load(1),load(2),load(3));
            }
            unsigned short bits[]={v.x,v.y,v.z,v.w};
            #pragma unroll
            for (int j=0;j<4;++j) {
                float f=float(__ushort_as_bfloat16(bits[j]));
                partial[j]=fmaf(f,f,partial[j]);
            }
        }
        sum+=partial[0]+partial[1]+partial[2]+partial[3];
    }
    float inv=rms_inverse(sum,n,eps);
    if constexpr (Packed) {
        auto pack=[&](unsigned short a,unsigned short b) {
            return __bfloat16_as_ushort(rms_scaled(__ushort_as_bfloat16(a),__ushort_as_bfloat16(b),inv));
        };
        #pragma unroll
        for (int t=0;t<tiles;++t) {
            int i=t*32+threadIdx.x;
            if (i<n/4) {
                auto v=data[t],w=weights[t];
                reinterpret_cast<ushort4*>(y)[i]=make_ushort4(
                    pack(v.x,w.x),pack(v.y,w.y),pack(v.z,w.z),pack(v.w,w.w));
            }
        }
    } else {
        for (int i=threadIdx.x;i<n;i+=32) y[i]=rms_scaled(x[i],scale[i],inv);
    }
}

template<bool Packed>
__global__ void rms_rows(const RmsValue* x,const RmsValue* scale,RmsValue* y,int n,float eps) {
    rms_block<Packed>(x,scale,y,n,eps);
}

// Contiguous planes preserve the projection layout and keep the rounded
// residual available to later adds. One warp owns both planes of a row.
__device__ __forceinline__ void residual_block(const RmsValue* x,const RmsValue* other,const RmsValue* scale,
                             RmsValue* y,int n,float eps,int plane_rows) {
    if (((uintptr_t(x)|uintptr_t(other)|uintptr_t(scale)|uintptr_t(y))&7)==0) {
        rms_block<true,true>(x,scale,y,n,eps,other,plane_rows);
        return;
    }
    auto* residual=y+size_t(plane_rows)*n;
    for (int j=threadIdx.x;j<n;j+=32) {
        size_t i=size_t(blockIdx.x)*n+j;
        residual[i]=RmsValue(float(x[i])+float(other[i]));
    }
    __syncwarp();
    rms_block<false>(residual,scale,y,n,eps);
}

__global__ void residual_rms(const RmsValue* x,const RmsValue* other,const RmsValue* scale,
                             RmsValue* y,int n,float eps) {
    residual_block(x,other,scale,y,n,eps,gridDim.x);
}
} // namespace bf16_detail

inline void bf16_rms(const __nv_bfloat16* x,const __nv_bfloat16* scale,__nv_bfloat16* y,
                     int rows,int n,float eps,cudaStream_t stream=nullptr) {
    bool aligned=((uintptr_t(x)|uintptr_t(scale)|uintptr_t(y))&7)==0;
    if (aligned && n%4==0 && n<=1024)
        bf16_detail::rms_rows<true><<<rows,32,0,stream>>>(x,scale,y,n,eps);
    else
        bf16_detail::rms_rows<false><<<rows,32,0,stream>>>(x,scale,y,n,eps);
}
} // namespace muxrt::cuda
