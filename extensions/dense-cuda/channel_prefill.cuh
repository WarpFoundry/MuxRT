#pragma once
#include "prefill.cuh"

namespace dense {
// Given 0x43XX43YY, clear each sign bit of the INT8 codes XX and YY
// to obtain two BF16 values in [128,255].
// The mantissa contributes [0,127]. Subtract 128 for positive
// codes or 256 for negative ones, recovering both signed bytes exactly.
__device__ inline unsigned expand_pair(unsigned bytes) {
    const auto values = bytes & 0xff7fff7fu;
    const auto bias = bytes & 0xff80ff80u;
    __nv_bfloat162 a,b;
    memcpy(&a,&values,4);
    memcpy(&b,&bias,4);
    auto difference = __hsub2(a,b);
    unsigned out;
    memcpy(&out,&difference,4);
    return out;
}

// Explicit m16n8k16 register layout. Two or four warps cover a
// 32-token by 64-channel block. Codes expand directly into the B operand registers.
namespace channel {
struct ARegs { unsigned v[4]; };
struct BRegs { unsigned v[2]; };
struct CRegs { float v[4]; };
__device__ inline ARegs load_a(const B* address) {
    ARegs a;
    auto p=static_cast<unsigned>(__cvta_generic_to_shared(address));
    asm ("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(a.v[0]),"=r"(a.v[1]),"=r"(a.v[2]),"=r"(a.v[3]) : "r"(p) : "memory");
    return a;
}
__device__ inline void mma(CRegs& c, ARegs a, BRegs b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c.v[0]),"+f"(c.v[1]),"+f"(c.v[2]),"+f"(c.v[3])
        : "r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(b.v[0]),"r"(b.v[1]));
}
// Gated mode pairs equal-width gate and up matrices. A block computes
// 32 channels of each and writes both BF16 terms in down-projection order.
// packed_gate holds 2 * round_up(count,32) * inner elements.
template<unsigned Warps,bool Gated=false>
__global__ void prefill(Projections group, const B* x, unsigned in, unsigned count, bool residual, B* packed_gate=nullptr) {
    // Adjacent CTAs consume the same weight rows across token tiles.
    const unsigned padded = gridDim.x*32*in;
    const unsigned row = blockIdx.x*32;
    unsigned col = blockIdx.y*(Gated ? 32 : 64);
    const auto proj = group.locate(col);
    const unsigned lane = threadIdx.x%32, warp = threadIdx.x/32;
    static_assert(Warps==2 || Warps==4);
    constexpr unsigned fragments=8/Warps;
    const unsigned n=warp*fragments*8;
    CRegs acc[2][fragments]={};
    // XOR the 16-byte vector index with low row bits. The paired
    // loads undo the permutation without padding the shared rows.
    constexpr unsigned pitch=32;
    struct alignas(32) Stage {
        B high[32][pitch], low[32][pitch];
        unsigned short codes[64][pitch/2];
    };
    static_assert(sizeof(Stage)==6144);
    __shared__ Stage stages[2];
    auto submit=[&](unsigned k) {
        if (k<in) {
            Stage& next = stages[k/32%2];
            const unsigned d = threadIdx.x%4*8;
            #pragma unroll
            for(unsigned r=threadIdx.x/4; r<32; r+=Warps*8) {
                const auto a=x+(row+r)*in+k+d;
                __pipeline_memcpy_async(&next.high[r][d^((r%4)*8)],a,16);
                __pipeline_memcpy_async(&next.low[r][d^((r%4)*8)],a+padded,16);
            }
            // Each step takes 32 bytes of a row. Hint the next sectors
            // into L2 while copying only the requested 16 bytes per lane.
            #pragma unroll
            for(unsigned r=threadIdx.x/2; r<64; r+=Warps*16) {
                unsigned off=threadIdx.x%2*16;
                // Interleave 8-channel fragments so one warp holds both
                // operands of the activation. Preserve the row parity XOR.
                const unsigned line=Gated ? r%8+(r%32/8)*16+(r/32)*8 : r;
                auto* dst=&next.codes[line][(off/2)^((r%2)*8)];
                const auto* codes=Gated && r>=32 ? group.second.codes : proj.codes;
                const auto* src=codes+size_t(col+(Gated ? r%32 : r))*in+k+off;
                asm volatile ("cp.async.cg.shared.global.L2::128B [%0],[%1],16;" ::
                    "r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))), "l"(src) : "memory");
            }
        }
        __pipeline_commit();
    };
    submit(0);
    #pragma unroll 2
    for(unsigned k=0; k<in; k+=32) {
        submit(k+32);
        __pipeline_wait_prior(1);
        __syncthreads();
        const Stage& current=stages[k/32%2];
        #pragma unroll
        for(int d=0;d<32;d+=16) {
            BRegs b[fragments];
            #pragma unroll
            for(int j=0;j<fragments;++j) {
                // Four lanes share one output channel. Each lane reads
                // a pair of consecutive codes from both halves of K.
                const auto* p=&current.codes[n+j*8+lane/4][(d/2+lane%4)^((lane/4%2)*8)];
                #pragma unroll
                for(int z=0;z<2;++z) {
                    unsigned short v=p[z*4];
                    b[j].v[z]=expand_pair(__byte_perm(v,0x43,0x4140));
                }
            }
            #pragma unroll
            for(int i=0;i<2;++i) {
                // x4 loads the top and bottom 8x8 blocks of the left
                // half of A followed by the two blocks of the right half.
                unsigned r=i*16+lane%16,c=d+lane/16*8;
                auto a=load_a(&current.high[r][c^((r%4)*8)]);
                auto low=load_a(&current.low[r][c^((r%4)*8)]);
                #pragma unroll
                for(int j=0;j<fragments;++j) {
                    mma(acc[i][j],a,b[j]);
                    mma(acc[i][j],low,b[j]);
                }
            }
        }
        __syncthreads();
    }
    if constexpr (Gated) {
        const unsigned inner=proj.channels;
        for (int i=0;i<2;++i) for(int j=0;j<fragments;j+=2) for(int z=0;z<4;++z) {
            unsigned t=row+i*16+lane/4+z/2*8,c=col+n/2+j*4+lane%4*2+z%2;
            float a=acc[i][j].v[z]*proj.scales[c];
            float b=acc[i][j+1].v[z]*group.second.scales[c];
            // Match the FP32 store in the separate SwiGLU kernel before
            // computing the low term. Do not contract its subtraction.
            float val=t<count ? __fmul_rn(a/(1+expf(-a)),b) : 0.f;
            const unsigned dst=t*inner+c/256*256+c%32*8+c%256/32;
            B high=__float2bfloat16(val);
            packed_gate[dst]=high;
            packed_gate[gridDim.x*32*inner+dst]=__float2bfloat16(val-__bfloat162float(high));
        }
    } else {
        for (int i=0;i<2;++i) for(int j=0;j<fragments;++j) for(int z=0;z<4;++z) {
            unsigned t=row+i*16+lane/4+z/2*8,c=col+n+j*8+lane%4*2+z%2;
            if(t<count) {
                float& y=proj.output[t*proj.channels+c];
                float v=acc[i][j].v[z]*proj.scales[c];
                y=residual ? y+v : v;
            }
        }
    }
}
// Both launches read already converted inputs. Gated output can reuse
// the decoder's FP32 gate storage because the two BF16 terms fit exactly.
template<bool Gated=false>
inline void launch(Projections group, const B* input, unsigned in, unsigned count,
                   bool residual, bool four, B* packed_gate=nullptr) {
    const dim3 grid((count+31)/32,group.channels()/64);
    if (four) prefill<4,Gated><<<grid,128>>>(group,input,in,count,residual,packed_gate);
    else prefill<2,Gated><<<grid,64>>>(group,input,in,count,residual,packed_gate);
}
} // namespace channel
} // namespace dense
