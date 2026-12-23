#pragma once
#include "bf16_pair.cuh"
#include "bf16_row_layout.hpp"

namespace muxrt::cuda::bf16_rows {
using B=__nv_bfloat16;

// One warp serves one or two output rows. Each step covers 256 values.
// Adjacent lanes follow contiguous input channels for a strided FP32 sum.
template<unsigned Lanes,bool Adaptive=false,bool Standalone=false>
__device__ inline void encode_tile(const B* original,unsigned* packed,unsigned tiles,unsigned k,
                       unsigned* used,unsigned capacity,unsigned first_tile=0) {
    static_assert(!Standalone || Adaptive);
    unsigned lane=threadIdx.x%32;
    unsigned tile=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    unsigned steps=k/(Lanes*8);
    unsigned row=tile/steps*(32/Lanes)+lane/Lanes;
    auto src=original+row*k+tile%steps*(Lanes*8)+lane%Lanes;
    // A staged upload starts at local row zero but writes into one global
    // payload, metadata and spill arena across all input chunks.
    tile+=first_tile;
    unsigned a[4],code[4];
    unsigned low=32767,high=0;
    #pragma unroll
    for(unsigned j=0;j<4;++j) {
        unsigned lo=__bfloat16_as_ushort(src[2*j*Lanes]);
        unsigned hi=__bfloat16_as_ushort(src[(2*j+1)*Lanes]);
        a[j]=lo|(hi<<16);
        lo&=32767;
        hi&=32767;
        low=min(low,min(lo,hi));
        high=max(high,max(lo,hi));
    }
    // The sign is separate. A tile fits if the range of all remaining
    // 15-bit patterns fits in 11 bits, including the mantissa. Reuse
    // the existing flag word for two identical 16-bit offsets.
    unsigned offset=0x36003600;
    bool raw;
    if constexpr(Adaptive) {
        low=__reduce_min_sync(0xffffffff,low);
        high=__reduce_max_sync(0xffffffff,high);
        raw=high-low>delta_limit;
        offset=low|(low<<16);
    } else raw=!__all_sync(0xffffffff,low>=0x3600 && high<0x3e00);
    #pragma unroll
    for(unsigned j=0;j<4;++j)
        code[j]=((a[j]&0x7fff7fff)-offset)|((a[j]&0x80008000)>>4);
    if constexpr(Standalone) {
        // A duplicated 15-bit offset always leaves bit 31 clear.
        // A set bit points to a warp of fourth words after the metadata.
        if (raw) {
            unsigned slot=lane ? 0 : atomicAdd(used,1u);
            slot=__shfl_sync(0xffffffff,slot,0);
            if (slot>=capacity) return; // Caller must reject the incomplete upload.
            packed[tiles*fixed_words+slot*spill_words+lane]=a[3];
            offset=slot|0x80000000u;
        }
        if (!lane) packed[tiles*payload_words+tile]=offset;
    } else if (!lane) packed[tiles*payload_words+tile]=Adaptive ? (raw ? ~0u : offset) : unsigned(raw);
    #pragma unroll
    for(unsigned j=0;j<3;++j)
        packed[tile*payload_words+lane+j*32]=raw ? a[j] : code[j]|(((code[3]>>(j*4))&0x000f000f)<<12);
}

template<unsigned Lanes,bool Adaptive=false>
__global__ void encode(const B* original,unsigned* packed,unsigned tiles,unsigned k) {
    encode_tile<Lanes,Adaptive,false>(original,packed,tiles,k,nullptr,0);
}

template<unsigned Lanes>
__global__ void encode_standalone(const B* original,unsigned* packed,unsigned tiles,unsigned k,
                                  unsigned* used,unsigned capacity) {
    encode_tile<Lanes,true,true>(original,packed,tiles,k,used,capacity);
}

template<bool Adaptive>
__device__ inline void expand(unsigned (&a)[4],unsigned meta) {
    a[3]=((a[0]>>12)&0x000f000f)|((a[1]>>8)&0x00f000f0)|((a[2]>>4)&0x0f000f00);
    #pragma unroll
    for(unsigned j=0;j<4;++j) {
        if constexpr(Adaptive)
            a[j]=((a[j]&0x07ff07ff)+meta)|((a[j]&0x08000800)<<4);
        else a[j]=bf16_pair::restore(a[j]);
    }
}

// Prefill panels and resident adaptive products can stream single-use
// payload words. Metadata and standalone decode retain ordinary loads.
template<bool Stream>
__device__ inline unsigned load_word(const unsigned* p) {
    if constexpr (Stream) return __ldcs(p);
    else return *p;
}

template<bool Stream=false>
__device__ inline void load_tile(const unsigned* packed,unsigned tiles,unsigned tile,
                                 unsigned (&a)[4]) {
    const unsigned lane=threadIdx.x%32;
    auto p=packed+tile*payload_words+lane;
    a[0]=load_word<Stream>(p);
    a[1]=load_word<Stream>(p+32);
    a[2]=load_word<Stream>(p+64);
    const unsigned meta=packed[tiles*payload_words+tile];
    if (meta>>31) a[3]=load_word<Stream>(packed+tiles*fixed_words+(meta&0x7fffffff)*spill_words+lane);
    else expand<true>(a,meta);
}

template<unsigned Lanes,bool Stream=false>
__device__ inline void restore_tile(const unsigned* packed,B* dst,unsigned tiles,unsigned k,unsigned first) {
    const unsigned tid=blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned tile=tid/32,steps=k/(Lanes*8);
    if (tile+first>=tiles) return;
    unsigned a[4];
    load_tile<Stream>(packed,tiles,tile+first,a);
    auto out=dst+tile/steps*(32/Lanes)*k+threadIdx.x%32/Lanes*k+
             tile%steps*(Lanes*8)+tid%Lanes;
    #pragma unroll
    for(unsigned j=0;j<4;++j) {
        out[2*j*Lanes]=__ushort_as_bfloat16(a[j]);
        out[(2*j+1)*Lanes]=__ushort_as_bfloat16(a[j]>>16);
    }
}

template<unsigned Lanes,bool Stream=false>
__global__ void materialize(const unsigned* packed,B* dst,unsigned tiles,unsigned k,unsigned first=0) {
    restore_tile<Lanes,Stream>(packed,dst,tiles,k,first);
}

template<unsigned K,unsigned Rows,unsigned Lanes=16,unsigned Inputs=1,bool Adaptive=false,bool Standalone=false>
__global__ void product(const unsigned* packed,const B* original,const B* x,B* y) {
    static_assert((Lanes==16 || Lanes==32) && K%(8*Lanes)==0);
    const unsigned tid=blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned row=tid/Lanes,lane=tid%Lanes;
    constexpr unsigned steps=K/(8*Lanes);
    const unsigned base=tid/32*steps;
    static_assert(Inputs>=1 && Inputs<=4);
    float sum[Inputs]={};
    // Resident adaptive tiles may also fetch a pair from the original
    // matrix. Stream the single-use payload and keep just one tile in
    // flight to leave registers for the independent input sums.
    constexpr bool stream=Adaptive && !Standalone;
    constexpr int Unroll=stream ? 1 : 4;
    #pragma unroll Unroll
    for(unsigned i=0;i<steps;++i) {
        unsigned col=i*8*Lanes+lane;
        unsigned a[4];
        if constexpr(Standalone) {
            load_tile(packed,Rows*K/tile_elements,base+i,a);
        } else {
            auto p=packed+(base+i)*payload_words+tid%32;
            a[0]=load_word<stream>(p);
            a[1]=load_word<stream>(p+32);
            a[2]=load_word<stream>(p+64);
            const unsigned meta=packed[Rows*K/tile_elements*payload_words+base+i];
            if (Adaptive ? meta==~0u : meta!=0) {
                auto src=original+row*K+col;
                a[3]=unsigned(__bfloat16_as_ushort(src[6*Lanes]))|(unsigned(__bfloat16_as_ushort(src[7*Lanes]))<<16);
            } else expand<Adaptive>(a,meta);
        }
        #pragma unroll
        for(unsigned j=0;j<4;++j) {
            float lo=__uint_as_float(a[j]<<16),hi=__uint_as_float(a[j]&0xffff0000);
            #pragma unroll
            for(unsigned r=0;r<Inputs;++r) {
                auto v=x+r*K+col+2*j*Lanes;
                sum[r]=__fmaf_rn(lo,float(v[0]),sum[r]);
                sum[r]=__fmaf_rn(hi,float(v[Lanes]),sum[r]);
            }
        }
    }
    #pragma unroll
    for(unsigned r=0;r<Inputs;++r) {
        #pragma unroll
        for(int step=Lanes/2;step;step/=2)
            sum[r]+=__shfl_xor_sync(0xffffffff,sum[r],step);
        if(!lane) y[r*Rows+row]=B(sum[r]);
    }
}
} // namespace muxrt::cuda::bf16_rows
