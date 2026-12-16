#pragma once
#include "ops.cuh"

namespace dense::readout {
// A warp consumes 256 transposed BF16 weights per step. When all exponents
// are in [108,123], each value needs just its low byte, three bits for
// the upper exponent and a sign bit. Store 384 bytes in the original
// 512-byte slot. One bit per step marks slots left entirely unmodified.
__global__ void encode(Weight* table, unsigned* masks, unsigned hidden, unsigned rows) {
    const unsigned row=blockIdx.x*blockDim.y+threadIdx.y, lane=threadIdx.x;
    if (row>=rows) return;
    unsigned raw=0;
    for (unsigned col=0;col<hidden;col+=256) {
        auto* slot=table+size_t(row)*hidden+col;
        unsigned short bits[8];
        memcpy(bits,slot+lane*8,16);
        unsigned lo[2]={}, hi=0;
        bool fits=true;
        #pragma unroll
        for (unsigned i=0;i<8;++i) {
            const unsigned b=bits[i], exponent=(b>>7)&255;
            fits &= exponent>=108 && exponent<=123;
            lo[i/4] |= (b&255)<<(8*(i%4));
            hi |= ((((b>>8)-54)&7) | ((b>>12)&8))<<(4*i);
        }
        if (!__all_sync(0xffffffff,fits)) {
            raw |= 1u<<(col/256);
            continue;
        }
        // Each lane may overwrite bytes owned by another lane.
        __syncwarp();
        memcpy(slot+lane*2,&lo[0],4);
        memcpy(slot+64+lane*2,&lo[1],4);
        memcpy(slot+128+lane*2,&hi,4);
    }
    if (!lane) masks[row]=raw;
}

struct Values { float v[8]; };

__device__ inline Values unpack(const Weight* slot,unsigned lane,bool raw,unsigned base=0x3600) {
    Values values;
    if (raw) {
        Weight a[8];
        memcpy(a,slot+lane*8,16);
        for (unsigned i=0;i<8;++i) values.v[i]=__bfloat162float(a[i]);
    } else {
        unsigned lo[2],hi;
        memcpy(&lo[0],slot+lane*2,4);
        memcpy(&lo[1],slot+64+lane*2,4);
        memcpy(&hi,slot+128+lane*2,4);
        #pragma unroll
        for (unsigned i=0;i<8;++i) {
            const unsigned low=(lo[i/4]>>(8*(i%4)))&255;
            const unsigned nibble=hi>>(4*i);
            const unsigned bits=low+((nibble&7)<<8)+((nibble&8)<<12)+base;
            values.v[i]=__uint_as_float(bits<<16);
        }
    }
    return values;
}

template<bool Compact>
__device__ inline Values tile(Matrix table,const unsigned* masks,unsigned row,unsigned hidden,
                              unsigned c,unsigned lane) {
    const size_t index=size_t(row)*hidden+c;
    if constexpr(Compact) {
        const unsigned desc=masks[index/256];
        const unsigned base=desc>>24;
        return unpack(table+size_t(desc&0xffffff)*64,lane,base==255,base<<8);
    } else return unpack(table+index,lane,(masks[row]>>(c/256))&1);
}

template<bool Compact=false>
__global__ void lookup(Matrix table,const unsigned* masks,const int* tokens,float* x,unsigned hidden) {
    const unsigned row=tokens[blockIdx.x], lane=threadIdx.x%32;
    for (unsigned c=threadIdx.x/32*256;c<hidden;c+=blockDim.x/32*256) {
        auto weights=tile<Compact>(table,masks,row,hidden,c,lane);
        for (unsigned j=0;j<8;++j) x[blockIdx.x*hidden+c+j*32+lane]=weights.v[j];
    }
}

// Unpacked heads use the generic linear projection. Match the packed
// epilogue before either sampling or greedy selection sees the scores.
static __global__ void round_logits(float* scores,unsigned size) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<size) scores[i]=float(B(scores[i]));
}

template<bool Round=false,unsigned Inputs=1,bool Compact=false>
__global__ void logits(Matrix table,const unsigned* masks,const float* x,float* y,
                       unsigned hidden,unsigned rows) {
    const unsigned row=blockIdx.x*blockDim.y+threadIdx.y, lane=threadIdx.x;
    if (row>=rows) return;
    float sum[Inputs]={};
    #pragma unroll 2
    for (unsigned c=0;c<hidden;c+=256) {
        auto weights=tile<Compact>(table,masks,row,hidden,c,lane);
        #pragma unroll
        for (unsigned i=0;i<Inputs;++i)
            for (unsigned j=0;j<8;++j) sum[i]+=weights.v[j]*x[i*hidden+c+j*32+lane];
    }
    #pragma unroll
    for (unsigned i=0;i<Inputs;++i) {
        float value=sum_warp(sum[i]);
        if (!lane) y[i*rows+row]=Round ? float(B(value)) : value;
    }
}

// Reuse each load of the four normalized vectors across two vocabulary
// rows. All lanes retain the original per-logit multiply and fold order.
template<unsigned Hidden,bool Compact=false>
__global__ void paired_logits(Matrix table,const unsigned* masks,const float* x,float* y,unsigned rows) {
    static_assert(Hidden%256==0 && Hidden<=8192);
    const unsigned row=(blockIdx.x*blockDim.y+threadIdx.y)*2,lane=threadIdx.x;
    if (row>=rows) return;
    const unsigned other=min(row+1,rows-1);
    float sum[2][4]={};
    #pragma unroll 1
    for (unsigned c=0;c<Hidden;c+=256) {
        float inputs[4][8];
        #pragma unroll
        for (unsigned i=0;i<4;++i)
            for (unsigned j=0;j<8;++j) inputs[i][j]=x[i*Hidden+c+j*32+lane];
        #pragma unroll
        for (unsigned r=0;r<2;++r) {
            auto weights=tile<Compact>(table,masks,r ? other : row,Hidden,c,lane);
            #pragma unroll
            for (unsigned i=0;i<4;++i)
                for (unsigned j=0;j<8;++j) sum[r][i]+=weights.v[j]*inputs[i][j];
        }
    }
    #pragma unroll
    for (unsigned r=0;r<2;++r) for (unsigned i=0;i<4;++i) {
        float value=sum_warp(sum[r][i]);
        if (!lane && row+r<rows) y[i*rows+row+r]=float(B(value));
    }
}

template<bool Compact=false>
inline void four_logits(Matrix table,const unsigned* masks,const float* x,float* y,
                        unsigned hidden,unsigned rows) {
    auto paired=hidden==1024 ? paired_logits<1024,Compact> :
                hidden==2048 ? paired_logits<2048,Compact> :
                hidden==2560 ? paired_logits<2560,Compact> : nullptr;
    if (paired) paired<<<(rows+7)/8,dim3(32,4)>>>(table,masks,x,y,rows);
    else logits<true,4,Compact><<<(rows+3)/4,dim3(32,4)>>>(table,masks,x,y,hidden,rows);
}
// Plain vocabulary weights use the same warp reduction as an isolated
// row. The projection never receives scratch because scores can alias it.
inline void plain_logits(Matrix head,const float* x,float* scores,unsigned hidden,
                         unsigned vocab,unsigned inputs,bool round) {
    linear(head,x,scores,hidden,vocab,inputs);
    if (round) {
        const unsigned count=inputs*vocab;
        round_logits<<<(count+255)/256,256>>>(scores,count);
    }
}
} // namespace dense::readout
