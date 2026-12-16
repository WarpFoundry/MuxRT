#pragma once
#include "paged_attention.cuh"
#include <cuda_pipeline.h>
#include <type_traits>
#include <cuda_bf16.h>

namespace muxrt::cuda {
namespace bf16_detail {
using B = __nv_bfloat16;
struct A { unsigned x[4]; };
struct R { unsigned x[2]; };
struct F { float x[4]; };

__device__ inline unsigned pair(float a,float b) {
    auto v=__floats2bfloat162_rn(a,b);
    unsigned result;
    memcpy(&result,&v,sizeof(result));
    return result;
}
__device__ inline void dot(F& c,A a,R b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c.x[0]),"+f"(c.x[1]),"+f"(c.x[2]),"+f"(c.x[3])
        : "r"(a.x[0]),"r"(a.x[1]),"r"(a.x[2]),"r"(a.x[3]),"r"(b.x[0]),"r"(b.x[1]));
}

template<bool Transpose>
__device__ inline R read(const B* src) {
    R b;
    auto p=static_cast<unsigned>(__cvta_generic_to_shared(src));
    if constexpr (Transpose)
        asm("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1},[%2];"
            : "=r"(b.x[0]),"=r"(b.x[1]) : "r"(p) : "memory");
    else
        asm("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
            : "=r"(b.x[0]),"=r"(b.x[1]) : "r"(p) : "memory");
    return b;
}

// Each entry gives the exclusive row and grid-y ends of one sequence.
// Passed by value so graph replay needs no additional device allocation.
struct MhaRanges { uint2 ends[4]; };

// Each warp covers 16 consecutive queries from the same sequence.
// Warps share a KV page across adjacent heads or consecutive query tiles.
template<int D,int Group,bool Correct,bool RoundedQuery,bool LongestFirst,bool Independent=false,class T=float,unsigned Tiles=1,bool Packed=false>
__global__ void forward(const Position* pos, const uint32_t* ids,
                        const T* query, const B* keys, const B* values,
                        T* output, unsigned count, unsigned heads, MhaRanges ranges={}) {
    const unsigned lane=threadIdx.x%32, g=lane/4, c=lane%4*2;
    // Adjacent blocks cover all head groups of the longest causal
    // rows first when the grid extends beyond the first wave of SMs.
    const unsigned group=LongestFirst ? blockIdx.x : blockIdx.y;
    const unsigned groups=LongestFirst ? gridDim.x : gridDim.y;
    // For MHA, neighboring query tiles share a page of one KV head.
    // Other layouts continue to group query heads at the same position.
    static_assert(Tiles==1 || (Group==1 && !Independent && LongestFirst));
    const unsigned h=group*Group+threadIdx.x/32%Group;
    // In decode each row has its own page table and causal prefix.
    unsigned block=Independent ? blockIdx.y :
        (LongestFirst ? gridDim.y-1-blockIdx.y : blockIdx.x)*16*Tiles;
    if constexpr (Packed) {
        static_assert(LongestFirst && !Independent);
        unsigned first=0;
        #pragma unroll
        for (unsigned i=0;i<4;++i) {
            const auto end=ranges.ends[i];
            if (blockIdx.y<end.y) {
                block=first+(end.y-1-blockIdx.y)*16*Tiles;
                count=end.x;
                break;
            }
            first=end.x;
        }
    }
    const unsigned offset_rows=threadIdx.x/32/Group*16;
    const unsigned row=block+offset_rows;
    const size_t stride=size_t(groups)*Group*D;
    const unsigned kh=group/(groups/heads);
    const auto start=pos[block];
    const unsigned rows=Independent ? 1 : min(count-block,16u*Tiles);
    const unsigned limit=start.index+rows;
    // Tail warps still cooperate on page loads and both barriers.
    const unsigned valid=offset_rows<rows ? min(rows-offset_rows,16u) : 0;
    const unsigned end=valid ? start.index+offset_rows+valid : 0;
    // An m16n8 fragment assigns two adjacent columns to each lane,
    // with rows separated by eight. Duplicate a valid query for padding.
    // Correct mode represents each FP32 query and each unnormalized
    // probability as BF16 high and low terms. The KV pool stays BF16.
    // After BF16 rotary output the query low term is identically zero.
    constexpr bool correct_query=Correct && !RoundedQuery;
    A q[D/16], qlow[D/16];
    F acc[D/8]={};
    for(int i=0;i<D/16;++i) for(int j=0;j<4;++j) {
        const unsigned t=g+j%2*8;
        const auto offset=(valid ? row+min(t,valid-1) : block)*stride+h*D+i*16+j/2*8+c;
        const float a=query[offset], b=query[offset+1];
        q[i].x[j]=pair(a,b);
        if constexpr (correct_query) qlow[i].x[j]=pair(a-float(B(a)),b-float(B(b)));
    }
    // Pad the shared stride by one 16-byte vector for ldmatrix.
    __shared__ B k[16][D+8], v[16][D+8];
    float peak[2]={-CUDART_INF_F,-CUDART_INF_F}, sum[2]={};
    for(size_t base=0;base<limit;base+=16) {
        const size_t page=ids[start.table+base/16];
        #pragma unroll
        for(unsigned i=threadIdx.x;i<16*D/8;i+=Group*32*Tiles) {
            const unsigned r=i/(D/8), d=i%(D/8)*8;
            const auto offset=((page*16+r)*heads+kh)*D+d;
            const auto zero=(base+r>=limit) ? 16u : 0u;
            __pipeline_memcpy_async(&k[r][d],keys+offset,16,zero);
            __pipeline_memcpy_async(&v[r][d],values+offset,16,zero);
        }
        __pipeline_commit();
        __pipeline_wait_prior(0);
        __syncthreads();
        // Each warp stops at its own causal frontier. Do not update
        // its running softmax for pages used only by later warps.
        if (Tiles==1 || base<end) {
            F scores[2]={};
            #pragma unroll
            for(int i=0;i<D/16;++i) for(int j=0;j<2;++j) {
                auto key=read<false>(&k[j*8+lane%8][i*16+(lane/8%2)*8]);
                dot(scores[j],q[i],key);
                if constexpr (correct_query) dot(scores[j],qlow[i],key);
            }
            // The four lanes holding a row reduce across both 8-key halves.
            // Rescale previous contributions when a new page raises the peak.
            A weights, low;
            #pragma unroll
            for(int r=0;r<2;++r) {
                float top=peak[r];
                const size_t last=size_t(start.index)+offset_rows+g+r*8;
                for(int j=0;j<2;++j) for(int b=0;b<2;++b) {
                    auto& s=scores[j].x[2*r+b];
                    s=base+j*8+c+b<=last ? s*rsqrtf(float(D)) : -CUDART_INF_F;
                    top=fmaxf(top,s);
                }
                for(int step=2;step;step/=2) top=fmaxf(top,__shfl_xor_sync(0xffffffff,top,step));
                const float scale=expf(peak[r]-top);
                float add=0;
                for(int j=0;j<2;++j) {
                    float a=expf(scores[j].x[2*r]-top), b=expf(scores[j].x[2*r+1]-top);
                    weights.x[j*2+r]=pair(a,b);
                    if constexpr (Correct) low.x[j*2+r]=pair(a-float(B(a)),b-float(B(b)));
                    add+=a+b;
                }
                for(int step=2;step;step/=2) add+=__shfl_xor_sync(0xffffffff,add,step);
                sum[r]=sum[r]*scale+add;
                peak[r]=top;
                for(auto& f:acc) {
                    f.x[2*r]*=scale;
                    f.x[2*r+1]*=scale;
                }
            }
            // Round probabilities only for the BF16 value product. Maintain
            // the running denominator and output accumulators in FP32.
            #pragma unroll
            for(int j=0;j<D/8;++j) {
                auto value=read<true>(&v[lane%16][j*8]);
                dot(acc[j],weights,value);
                if constexpr (Correct) dot(acc[j],low,value);
            }
        }
        __syncthreads();
    }
    for(int i=0;i<D/8;++i) for(int b=0;b<4;++b) {
        const unsigned t=g+b/2*8;
        if(t<valid) output[(row+t)*stride+h*D+i*8+c+b%2]=acc[i].x[b]/sum[b/2];
    }
}
} // namespace bf16_detail

// Single contiguous turn, 16-token pages. The caller has appended K/V
// and supplies one page table with successive absolute positions.
// Query and output are FP32 [tokens, q_heads, Dim]. Pools are BF16
// [pages, 16, kv_heads, Dim]. Packed sequences use paged_attention.
// RoundedQuery requires finite BF16 values widened to FP32. It skips
// only the redundant query correction, retaining probability correction.
// Pass the device SM count captured during setup to enable grid
// reordering. Callers without a profile retain the original mapping.
template<int Dim,bool Correct=false,bool RoundedQuery=false>
cudaError_t bf16_paged_prefill(const Position* positions, const uint32_t* pages,
                               const float* query, const __nv_bfloat16* keys,
                               const __nv_bfloat16* values, float* output,
                               uint32_t tokens, uint32_t q_heads, uint32_t kv_heads,
                               cudaStream_t stream=nullptr, unsigned sms=0) {
    static_assert(Dim==64 || Dim==128);
    if (!positions || !pages || !query || !keys || !values || !output ||
        !tokens || !q_heads || !kv_heads || q_heads%kv_heads || (q_heads/kv_heads)%4)
        return cudaErrorInvalidValue;
    const unsigned tiles=1+(tokens-1)/16, groups=q_heads/4;
    // CUDA grid y is limited to 65535. Keep long grids on x.
    if (sms && tiles<=65535 && size_t(tiles)*groups>sms)
        bf16_detail::forward<Dim,4,Correct,RoundedQuery,true><<<dim3(groups,tiles),128,0,stream>>>(
            positions,pages,query,keys,values,output,tokens,kv_heads);
    else
        bf16_detail::forward<Dim,4,Correct,RoundedQuery,false><<<dim3(tiles,groups),128,0,stream>>>(
            positions,pages,query,keys,values,output,tokens,kv_heads);
    return cudaGetLastError();
}

// Aim for four blocks per SM before sharing across two or four tiles.
// Small grids keep the original warp count per block. Decode never
// combines rows from independent page tables.
inline unsigned mha64_tiles(unsigned n,unsigned heads,unsigned sms) {
    if (!sms) return 1;
    const size_t tiles=size_t(n/16)*heads;
    return tiles>=16ull*sms ? 4 : tiles>=8ull*sms ? 2 : 1;
}

// One query head per KV head. A warp owns a causal 16-row tile.
// Both the single and packed paths include the low BF16 term of the
// unnormalized probabilities in the FP32 value sum. The query has
// already been rounded, so there is no corresponding low query term.
template<bool Independent=false>
inline cudaError_t bf16_mha64(const Position* pos, const uint32_t* ids,
        const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
        __nv_bfloat16* out, unsigned n, unsigned heads, cudaStream_t stream=nullptr,
        unsigned sms=0) {
    if (!pos || !ids || !q || !k || !v || !out || !n || !heads || n>(Independent ? 65535u : 65535u*16))
        return cudaErrorInvalidValue;
    auto launch=[&](auto width) {
        constexpr unsigned tiles=decltype(width)::value;
        const unsigned blocks=Independent ? n : 1+(n-1)/(16*tiles);
        bf16_detail::forward<64,1,true,true,true,Independent,__nv_bfloat16,tiles>
            <<<dim3(heads,blocks),32*tiles,0,stream>>>(pos,ids,q,k,v,out,n,heads);
    };
    if constexpr (Independent) launch(std::integral_constant<unsigned,1>{});
    else switch (mha64_tiles(n,heads,sms)) {
        case 4: launch(std::integral_constant<unsigned,4>{}); break;
        case 2: launch(std::integral_constant<unsigned,2>{}); break;
        default: launch(std::integral_constant<unsigned,1>{});
    }
    return cudaGetLastError();
}
// Contiguous queries in up to four independent causal ranges. Each
// range begins at its own absolute position, possibly mid-page.
inline cudaError_t bf16_mha64_batch(const Position* pos,const uint32_t* ids,
        const __nv_bfloat16* q,const __nv_bfloat16* k,const __nv_bfloat16* v,
        __nv_bfloat16* out,unsigned n,unsigned heads,const unsigned* ends,
        unsigned width,cudaStream_t stream=nullptr,unsigned sms=0) {
    if (!pos || !ids || !q || !k || !v || !out || !n || !heads || !ends ||
        !width || width>4 || ends[width-1]!=n || n>65535u*16)
        return cudaErrorInvalidValue;
    if (width==1) return bf16_mha64(pos,ids,q,k,v,out,n,heads,stream,sms);
    const unsigned tiles=mha64_tiles(n,heads,sms);
    bf16_detail::MhaRanges ranges{};
    unsigned first=0,blocks=0;
    for (unsigned i=0;i<width;++i) {
        if (ends[i]<=first || ends[i]>n) return cudaErrorInvalidValue;
        blocks+=1+(ends[i]-first-1)/(16*tiles);
        ranges.ends[i]={ends[i],blocks};
        first=ends[i];
    }
    if (blocks>65535) return cudaErrorInvalidValue;
    auto launch=[&](auto size) {
        constexpr unsigned t=decltype(size)::value;
        bf16_detail::forward<64,1,true,true,true,false,__nv_bfloat16,t,true>
            <<<dim3(heads,blocks),32*t,0,stream>>>(pos,ids,q,k,v,out,n,heads,ranges);
    };
    switch (tiles) {
        case 4: launch(std::integral_constant<unsigned,4>{}); break;
        case 2: launch(std::integral_constant<unsigned,2>{}); break;
        default: launch(std::integral_constant<unsigned,1>{});
    }
    return cudaGetLastError();
}
} // namespace muxrt::cuda
