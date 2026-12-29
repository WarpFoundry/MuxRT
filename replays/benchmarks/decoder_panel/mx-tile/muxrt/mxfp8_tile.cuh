#pragma once
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace muxrt::cuda::mx_tile {
// One scale byte per consecutive 32 activation codes. Each warp owns
// a complete block. The caller supplies at least n + n/32 bytes.
__global__ void prepare(const __nv_bfloat16* x,uint8_t* packed,unsigned n) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    float value=float(x[i]),peak=fabsf(value);
    for (int d=16;d;d/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,d));
    int e=peak==0 ? 0 : max(-127,min(127,int(ceilf(log2f(peak/448.f)))));
    __nv_fp8_e4m3 code(ldexpf(value,-e));
    packed[i]=code.__x;
    if (!(i%32)) packed[n+i/32]=uint8_t(e+127);
}

// One CTA computes sixteen output channels. Each warp takes a disjoint
// subsequence of K blocks and the CTA combines partial sums in FP32.
template<unsigned parts>
__device__ inline void multiply(const uint8_t* w,const uint8_t* scales,const uint8_t* x,
                                float* y,unsigned n,unsigned k,unsigned rows,unsigned tile,float alpha) {
    static_assert(parts==1 || parts==4 || parts==8);
    unsigned lane=threadIdx.x%32,part=threadIdx.x/32,g=lane/4,c=lane%4;
    unsigned channel=16*tile+g, token=min(g,n-1);
    auto a=reinterpret_cast<const unsigned*>(w+channel*k)+c;
    auto b=reinterpret_cast<const unsigned*>(x+token*k)+c;
    auto sa=scales+(channel+(c%2)*8)*(k/32);
    auto sb=x+n*k+token*(k/32);
    float v[4]={};
    for (unsigned j=part;j<k/32;j+=parts) {
        unsigned offset=j*8;
        asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{0,0},{%11},{0,0};"
            : "+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3])
            : "r"(a[offset]),"r"(a[offset+2*k]),"r"(a[offset+4]),"r"(a[offset+2*k+4]),
              "r"(b[offset]),"r"(b[offset+4]),"r"(unsigned(sa[j])),"r"(unsigned(sb[j])));
    }
    if constexpr (parts>1) {
        __shared__ float4 partial[parts][32];
        partial[part][lane]=make_float4(v[0],v[1],v[2],v[3]);
        __syncthreads();
        if (part) return;
        #pragma unroll
        for (unsigned j=1;j<parts;++j) {
            auto p=partial[j][lane];
            v[0]+=p.x;v[1]+=p.y;v[2]+=p.z;v[3]+=p.w;
        }
    }
    for (unsigned r=0;r<2;++r) if (2*c+r<n) {
        auto dst=y+(2*c+r)*rows+channel;
        dst[0]=v[r]*alpha;
        dst[8]=v[2+r]*alpha;
    }
}
}
