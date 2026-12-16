#pragma once
#include "nvfp4.cuh"

namespace muxrt::cuda::nvfp4::decode {
// One 16x64 tile holds 512 bytes of E2M1 codes in MMA register order
// and four E4M3 scales per output row. No values are requantized.
inline constexpr unsigned tile_words=144;
inline constexpr size_t bytes(unsigned rows,unsigned k) {
    return size_t(rows)*k/(16*64)*tile_words*sizeof(unsigned);
}

// Interleave the same K step of adjacent output tiles for long reductions.
// A stripe must divide the number of 16-row tiles. The default keeps each
// warp's full sequence contiguous for the wider QKV and gate matrices.
template<unsigned K,unsigned Stripe>
__device__ inline unsigned offset(unsigned warp,unsigned step) {
    static_assert(Stripe && !(Stripe&(Stripe-1)));
    return (warp/Stripe*(K/64)*Stripe+step*Stripe+warp%Stripe)*tile_words;
}

template<unsigned K,unsigned Stripe=1>
__global__ void arrange(const unsigned* codes,const unsigned* scales,unsigned* tiles) {
    static_assert(K%64==0);
    unsigned lane=threadIdx.x%32, g=lane/4, c=lane%4;
    unsigned tile=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    unsigned step=tile%(K/64), row=tile/(K/64)*16+g;
    auto p=codes+row*(K/8)+step*8+c;
    auto dst=tiles+offset<K,Stripe>(tile/(K/64),step);
    reinterpret_cast<uint4*>(dst)[lane]=make_uint4(p[0],p[K],p[4],p[K+4]);
    if(c<2) dst[128+g+8*c]=scales[scale_slot(row+8*c,step*4,K/16)/4];
}

// Each lane group loads one of eight activation rows. Short spans
// duplicate the last available row and suppress inactive stores.
template<unsigned K,unsigned Width,unsigned Stripe=1>
__global__ void product(const unsigned* tiles,const unsigned* x,const unsigned* scales,
                        float alpha,__nv_bfloat16* out,unsigned rows,unsigned active) {
#if __CUDA_ARCH__ == 1200
    static_assert((Width==1 || Width==2 || Width==8) && K%64==0);
    unsigned lane=threadIdx.x%32,c=lane%4,g=lane/4;
    unsigned warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    unsigned row=warp*16+g;
    float d[4]={};
    const unsigned input=Width==8 ? min(g,active-1) : g%Width;
    x+=input*(K/8)+c;
    scales+=input*4;
    #pragma unroll
    for(unsigned i=0;i<K/64;++i) {
        auto p=tiles+offset<K,Stripe>(warp,i);
        uint4 a=reinterpret_cast<const uint4*>(p)[lane];
        unsigned sa=p[128+g+8*(c%2)],sb=scales[i*128];
        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{0,0},{%11},{0,0};"
            : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
            : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(x[i*8]),"r"(x[i*8+4]),"r"(sa),"r"(sb));
    }
    // The warp owns a 16 by 8 output tile. Each lane writes a pair
    // of adjacent input rows for the same two output channels.
    if constexpr(Width!=8) active=Width;
    const unsigned first=2*c;
    if(first<active) {
        out[first*rows+row]=__nv_bfloat16(d[0]*alpha);
        out[first*rows+row+8]=__nv_bfloat16(d[2]*alpha);
        if constexpr(Width>1) if(first+1<active) {
            out[(first+1)*rows+row]=__nv_bfloat16(d[1]*alpha);
            out[(first+1)*rows+row+8]=__nv_bfloat16(d[3]*alpha);
        }
    }
#else
    asm volatile("trap;");
#endif
}
} // namespace muxrt::cuda::nvfp4::decode
