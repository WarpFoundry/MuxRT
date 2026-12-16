// One block computes 32 x 64 or 16 x 128 output elements. Stage activations
// in the same column order as the decode weights. Correct mode splits activations
// into BF16 high and residual terms, with both products accumulated in FP32.
#pragma once
#include <cstddef>
#include <cuda_pipeline.h>
#include <cuda_bf16.h>

namespace dense {
using B = __nv_bfloat16;

// Kernels can cover up to three projections of one input. Only the
// output channel coordinate is combined. Each tensor keeps its own stride.
struct Projection {
    const B* weight = nullptr;
    float* output = nullptr;
    unsigned channels = 0;
    const signed char* codes = nullptr;
    const float* scales = nullptr;
};
struct Projections {
    Projection first, second, third;
    bool bf16_activations=false;

    __device__ float activation(float value) const {
        return bf16_activations ? float(B(value)) : value;
    }
    // The next RMSNorm consumes the full sum. Round the saved residual
    // only when it becomes an operand of the following addition.
    __device__ void store(float& out,float value,bool residual) const {
        out=residual ? activation(out)+activation(value) : activation(value);
    }

    __host__ __device__ unsigned channels() const {
        return first.channels + second.channels + third.channels;
    }
    __device__ Projection locate(unsigned& channel) const {
        if (channel < first.channels) return first;
        channel -= first.channels;
        if (channel < second.channels) return second;
        channel -= second.channels;
        return third;
    }
};

__device__ inline unsigned packed_column(unsigned i) {
    return i/256*256 + i%32*8 + i%256/32;
}

// Attention already rounds to BF16. Write its result into the high
// plane directly, in the same column order as the projection weights.
// At least 17 live rows cover the padding of a 32-row tensor tile.
struct AttentionColumns {
    B* data;
    unsigned size, padding;
    bool permute;
    explicit operator bool() const { return data!=nullptr; }
    __device__ B& operator[](unsigned i) const {
        const unsigned j=permute ? packed_column(i) : i;
        if (j<padding) data[size+j]=__float2bfloat16(0.f);
        return data[j];
    }
};

// Convert each activation once. The scratch allocation rounds up to a whole
// tile so the inner loop can issue aligned loads even on the final block.
template<bool Packed,bool Correct>
__global__ void split(const float* x, B* dest, unsigned size, unsigned padded) {
    const unsigned i = blockIdx.x*256 + threadIdx.x;
    if (i >= padded) return;
    float v = i < size ? x[i] : 0.f;
    const unsigned j = Packed ? packed_column(i) : i;
    B high = __float2bfloat16(v);
    dest[j] = high;
    if constexpr (Correct) dest[padded+j] = __float2bfloat16(v-__bfloat162float(high));
}

// Shared BF16 m16n8k16 operands for full and channel-quantized weights.
namespace tile {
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
__device__ inline BRegs load_b(const B* address) {
    BRegs b;
    auto p=static_cast<unsigned>(__cvta_generic_to_shared(address));
    asm ("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
        : "=r"(b.v[0]),"=r"(b.v[1]) : "r"(p) : "memory");
    return b;
}
} // namespace tile

// Four warps each own a 16 x 32 rectangle. Stage 32 K columns at a
// time, keeping adjacent token tiles on the same weight rows.
template<bool Correct, bool Gated=false, bool Wide=false>
__global__ void prefill(Projections group, const B* x,
                        unsigned in, unsigned count, bool residual, B* middle=nullptr) {
    constexpr unsigned rows=Wide ? 16 : 32, cols=Wide ? 128 : 64;
    // Both shapes share the same packed input and padded correction plane.
    const unsigned row=blockIdx.x*rows, padded_rows=Wide ? (count+31)/32*32 : gridDim.x*32;
    const unsigned padded=padded_rows*in;
    unsigned col=blockIdx.y*(Gated ? cols/2 : cols);
    const auto proj=group.locate(col);
    const unsigned lane=threadIdx.x%32, warp=threadIdx.x/32;
    const unsigned m=Wide ? 0 : warp/2*16, n=Wide ? warp*32 : warp%2*32;
    tile::CRegs acc[4]={};
    struct alignas(32) Stage {
        B high[rows][32], low[Correct ? rows : 1][32], weight[cols][32];
    };
    __shared__ Stage stages[2];
    auto submit=[&](unsigned k) {
        if (k<in) {
            auto& next=stages[k/32%2];
            // Distribute aligned eight-element vectors over shared banks.
            const unsigned r=threadIdx.x/4, off=threadIdx.x%4*8;
            const unsigned d=off^((r%4)*8);
            if (r<rows) {
                const auto* src=x+(row+r)*in+k+off;
                __pipeline_memcpy_async(&next.high[r][d],src,16);
                if constexpr (Correct) __pipeline_memcpy_async(&next.low[r][d],src+padded,16);
            }
            #pragma unroll
            for (unsigned j=0;j<cols;j+=32) {
                // Each pair of 32-row loads covers two adjacent gate/up pairs.
                const unsigned line=Gated ? j/64*64+r/16*32+j%64/2+r%16 : r+j;
                auto* dst=&next.weight[line][d];
                auto* weights=Gated && j%64 ? group.second.weight : proj.weight;
                auto* w=weights+size_t(col+r+(Gated ? j/64*32 : j))*in+k+off;
                asm volatile("cp.async.cg.shared.global.L2::128B [%0],[%1],16;" ::
                    "r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))),"l"(w) : "memory");
            }
        }
        __pipeline_commit();
    };
    submit(0);
    constexpr unsigned unroll=Wide ? 4 : 2;
    #pragma unroll unroll
    for (unsigned k=0;k<in;k+=32) {
        submit(k+32);
        __pipeline_wait_prior(1);
        __syncthreads();
        const auto& stage=stages[k/32%2];
        #pragma unroll
        for (unsigned d=0;d<32;d+=16) {
            // Each eight-lane group addresses one 8 x 8 submatrix.
            tile::BRegs b[4];
            #pragma unroll
            for (unsigned j=0;j<4;++j) {
                const unsigned r=n+j*8+lane%8;
                b[j]=tile::load_b(&stage.weight[r][(d+lane%16/8*8)^((r%4)*8)]);
            }
            const unsigned r=m+lane%16, c=(d+lane/16*8)^((r%4)*8);
            auto a=tile::load_a(&stage.high[r][c]);
            #pragma unroll
            for (unsigned j=0;j<4;++j) tile::mma(acc[j],a,b[j]);
            if constexpr (Correct) {
                auto low=tile::load_a(&stage.low[r][c]);
                #pragma unroll
                for (unsigned j=0;j<4;++j) tile::mma(acc[j],low,b[j]);
            }
        }
        __syncthreads();
    }
    if constexpr (Gated) {
        // Store SwiGLU directly in the packed input order of the down projection.
        const unsigned inner=proj.channels;
        for (unsigned j=0;j<2;++j) for (unsigned z=0;z<4;++z) {
            const unsigned t=row+m+lane/4+z/2*8, c=col+n/2+j*8+lane%4*2+z%2;
            const float a=group.activation(acc[j].v[z]), b=group.activation(acc[j+2].v[z]);
            const float v=t<count ? (a/(1+expf(-a)))*b : 0.f;
            const unsigned dest=t*inner+c/256*256+c%32*8+c%256/32;
            const B high=__float2bfloat16(v);
            middle[dest]=high;
            if constexpr (Correct)
                middle[padded_rows*inner+dest]=__float2bfloat16(v-__bfloat162float(high));
            // A 16-row grid can omit the last half of the scratch tile.
            if (Wide && row+16<padded_rows && row+16>=count) {
                middle[dest+16*inner]=B(0.f);
                if constexpr (Correct) middle[(padded_rows+16)*inner+dest]=B(0.f);
            }
        }
    } else for (unsigned j=0;j<4;++j) for (unsigned z=0;z<4;++z) {
        const unsigned t=row+m+lane/4+z/2*8, c=col+n+j*8+lane%4*2+z%2;
        if (t<count) {
            auto& out=proj.output[t*proj.channels+c];
            const float v=acc[j].v[z];
            group.store(out,v,residual);
        }
    }
}
} // namespace dense
