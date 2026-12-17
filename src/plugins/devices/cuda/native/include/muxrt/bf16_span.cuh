#pragma once
#include "bf16_prefill.cuh"
#include <type_traits>

namespace muxrt::cuda::bf16_detail {
// Normalize eight logical KV pages together. Stage keys and values
// successively in the same shared tile, preserving arbitrary page IDs.
template<int Group, class Output, class Query, class Layout>
__global__ void span128(const Position* pos, const uint32_t* ids,
                        const Query* query, const B* keys, const B* values,
                        Output* output, unsigned count, unsigned heads, Layout layout) {
    constexpr int D=128;
    const unsigned lane=threadIdx.x%32, g=lane/4, c=lane%4*2;
    unsigned group,row;
    if constexpr (std::is_same_v<Layout,TerminalQueries>) {
        group=blockIdx.y;
        row=layout.index[blockIdx.x];
        count=row+1;
    } else {
        const unsigned boundary=layout;
        // Interleave the eight head groups on long turns to give all SMs
        // expensive prefixes first. Short runs retain head-local KV reuse.
        const bool interleave=gridDim.y==8 && gridDim.x>=(boundary ? 48 : 16);
        const unsigned linear=blockIdx.y*gridDim.x+blockIdx.x;
        group=interleave ? linear%8 : blockIdx.y;
        const unsigned first_tiles=(boundary/16+(boundary%16!=0));
        const unsigned other=gridDim.x-first_tiles;
        // Issue the excess tiles of the longer turn first, then alternate
        // equal-depth tiles. Never let a tile straddle a session boundary.
        const unsigned paired=min(first_tiles,other);
        const unsigned left=gridDim.x-linear/8-1;
        const bool both=left<2*paired;
        const bool second=interleave ? (both ? (left&1) : other>first_tiles) : blockIdx.x>=first_tiles;
        const unsigned index=interleave ? (both ? left/2 : left-paired)
                                         : (second ? gridDim.x : first_tiles)-1-blockIdx.x;
        row=(second ? boundary : 0)+index*16;
        if (!second) count=boundary;
    }
    const unsigned h=group*Group+threadIdx.x/32;
    const size_t stride=size_t(gridDim.y)*Group*D;
    const unsigned kh=group/(gridDim.y/heads);
    const auto start=pos[row];
    const unsigned valid=min(count-row,16u);
    const unsigned end=start.index+valid;
    A q[8];
    F acc[16]={};
    #pragma unroll
    for(int i=0;i<8;++i) for(int j=0;j<4;++j) {
        const unsigned t=g+j%2*8;
        const auto offset=(row+min(t,valid-1))*stride+h*D+i*16+j/2*8+c;
        if constexpr (std::is_same_v<Query,B>)
            memcpy(&q[i].x[j],query+offset,sizeof(unsigned));
        else q[i].x[j]=pair(query[offset],query[offset+1]);
    }
    __shared__ B tile[128][D];
    // XOR the 16-byte vector index with the low three row bits. This
    // spreads ldmatrix accesses across banks without padding each row.
    auto cell=[&](unsigned r,unsigned d){return &tile[r][d^((r%8)*8)];};
    float peak[2]={-CUDART_INF_F,-CUDART_INF_F}, sum[2]={};
    // Only the newest span can have fewer than 128 visible keys. Keep
    // the original softmax boundaries and skip complete 16-key groups
    // masked for every query in this block. All lanes take the same path.
    auto span=[&](unsigned base,auto size) {
        constexpr int Keys=decltype(size)::value;
        const unsigned table=start.table+base/16;
        // A half-warp loads eight channels per lane. Each active page
        // needs 16/(2*Group) passes for each of keys and values.
        const unsigned within=threadIdx.x/16;
        const unsigned column=threadIdx.x%16*8;
        const unsigned last_page=(end-1-base)/16;
        unsigned pages[Keys/16];
        #pragma unroll
        for(unsigned p=0;p<Keys/16;++p) pages[p]=ids[table+min(p,last_page)];
        auto stage=[&](const B* pool) {
            #pragma unroll
            for(unsigned p=0;p<Keys/16;++p) {
                size_t offset=((size_t(pages[p])*16+within)*heads+kh)*D+column;
                #pragma unroll
                for(unsigned t=0;t<16;t+=2*Group) {
                    const unsigned r=p*16+within+t;
                    __pipeline_memcpy_async(cell(r,column),pool+offset+t*heads*D,16,base+r>=end?16u:0u);
                }
            }
            __pipeline_commit();
        };
        stage(keys);
        __pipeline_wait_prior(0);
        __syncthreads();
        F scores[Keys/8]={};
        #pragma unroll
        for(int i=0;i<8;++i) for(int j=0;j<Keys/8;++j) {
            auto key=read<false>(cell(j*8+lane%8,i*16+(lane/8%2)*8));
            dot(scores[j],q[i],key);
        }
        __syncthreads();
        stage(values);
        A weights[Keys/16];
        #pragma unroll
        for(int r=0;r<2;++r) {
            const unsigned last=start.index+g+r*8;
            float top=peak[r];
            #pragma unroll
            for(int j=0;j<Keys/8;++j) for(int b=0;b<2;++b) {
                auto& s=scores[j].x[2*r+b];
                if (base+j*8+c+b>last) s=-CUDART_INF_F;
                top=fmaxf(top,s);
            }
            for(int step=2;step;step/=2) top=fmaxf(top,__shfl_xor_sync(0xffffffff,top,step));
            // Rows before the first visible key in this span have zero mass.
            const float factor=1.4426950408889634f*rsqrtf(float(D));
            const float shift=top==-CUDART_INF_F ? 0.f : top*factor;
            const float scale=peak[r]==-CUDART_INF_F ? 0.f : exp2f((peak[r]-top)*factor);
            // Rescale the previous normalizer before accumulating this span.
            float add=sum[r]*scale;
            #pragma unroll
            for(int j=0;j<Keys/8;++j) {
                float a=exp2f(scores[j].x[2*r]*factor-shift);
                float b=exp2f(scores[j].x[2*r+1]*factor-shift);
                weights[j/2].x[j%2*2+r]=pair(a,b);
                add+=a;
                add+=b;
            }
            sum[r]=add;
            peak[r]=top;
            for(auto& f:acc) {
                f.x[2*r]*=scale;
                f.x[2*r+1]*=scale;
            }
        }
        __pipeline_wait_prior(0);
        __syncthreads();
        #pragma unroll
        for(int i=0;i<Keys/16;++i) for(int j=0;j<16;++j) {
            auto value=read<true>(cell(i*16+lane%16,j*8));
            dot(acc[j],weights[i],value);
        }
        __syncthreads();
    };
    for(unsigned remaining=(end-1)/128+1;remaining;--remaining) {
        const unsigned base=(remaining-1)*128;
        if(end-base<=16) span(base,std::integral_constant<int,16>{});
        else if(end-base<=32) span(base,std::integral_constant<int,32>{});
        else if(end-base<=48) span(base,std::integral_constant<int,48>{});
        else if(end-base<=64) span(base,std::integral_constant<int,64>{});
        else if(end-base<=80) span(base,std::integral_constant<int,80>{});
        else if(end-base<=96) span(base,std::integral_constant<int,96>{});
        else if(end-base<=112) span(base,std::integral_constant<int,112>{});
        else span(base,std::integral_constant<int,128>{});
    }
    for(auto& s:sum)
        for(int step=2;step;step/=2) s+=__shfl_xor_sync(0xffffffff,s,step);
    if constexpr(std::is_same_v<Output,B>) {
        // Each MMA lane owns adjacent channels. Even row and head strides
        // preserve word alignment. Sliced buffers can start one BF16 later.
        if (reinterpret_cast<uintptr_t>(output)%alignof(unsigned)==0) {
            #pragma unroll
            for(int i=0;i<16;++i) for(int r=0;r<2;++r) {
                const unsigned t=g+r*8;
                const float inv=__fdividef(1.f,sum[r]);
                if(t<valid) *reinterpret_cast<unsigned*>(output+(row+t)*stride+h*D+i*8+c)=
                    pair(acc[i].x[2*r]*inv,acc[i].x[2*r+1]*inv);
            }
            return;
        }
    }
    for(int i=0;i<16;++i) for(int b=0;b<4;++b) {
        const unsigned t=g+b/2*8;
        if(t<valid) output[(row+t)*stride+h*D+i*8+c+b%2]=acc[i].x[b]*__fdividef(1.f,sum[b/2]);
    }
}
} // namespace muxrt::cuda::bf16_detail

namespace muxrt::cuda {
// K/V must already include every token. Only write the requested final
// rows at their original offsets so the projection can use its usual gather.
// Keep the prefill softmax reduction even for a single query per sequence.
template<unsigned Dim>
cudaError_t bf16_terminal_attention(const Position* pos,const uint32_t* pages,
        const __nv_bfloat16* q,const __nv_bfloat16* keys,const __nv_bfloat16* values,
        __nv_bfloat16* out,unsigned total,unsigned heads,unsigned kv,
        const unsigned* ends,unsigned width,cudaStream_t stream=nullptr) {
    static_assert(Dim==64 || Dim==128);
    if (!pos || !pages || !q || !keys || !values || !out || !heads || !kv ||
        !width || width>4 || !ends || ends[width-1]!=total) return cudaErrorInvalidValue;
    bf16_detail::TerminalQueries rows{};
    for (unsigned i=0;i<width;++i) {
        if (!ends[i] || (i && ends[i]<=ends[i-1])) return cudaErrorInvalidValue;
        rows.index[i]=ends[i]-1;
    }
    if constexpr (Dim==64) {
        if (heads!=kv || heads>0x7fffffffu) return cudaErrorInvalidValue;
        bf16_detail::forward<64,1,true,true,true,true>
            <<<dim3(heads,width),32,0,stream>>>(pos,pages,q,keys,values,out,total,kv,rows);
    } else {
        if (heads%kv || (heads/kv)%2) return cudaErrorInvalidValue;
        const unsigned group=(heads/kv)%4 ? 2 : 4;
        if (heads/group>65535) return cudaErrorInvalidValue;
        if (group==2)
            bf16_detail::span128<2><<<dim3(width,heads/2),64,0,stream>>>(
                pos,pages,q,keys,values,out,total,kv,rows);
        else
            bf16_detail::span128<4><<<dim3(width,heads/4),128,0,stream>>>(
                pos,pages,q,keys,values,out,total,kv,rows);
    }
    return cudaGetLastError();
}

// One or two contiguous turns with 128-wide heads and 16-token pages.
// A nonzero boundary gives the first row of the second turn.
// K/V already contain the turn. Queries may be BF16 or FP32. Outputs may round directly to BF16.
// Dot products consume BF16 queries and BF16 unnormalized probabilities.
// The 128-key reduction order differs from the page-at-a-time kernel.
template<class Output=float, class Query=float>
inline cudaError_t bf16_span_prefill(const Position* positions, const uint32_t* pages,
                                     const Query* query, const __nv_bfloat16* keys,
                                     const __nv_bfloat16* values, Output* output,
                                     uint32_t tokens, uint32_t q_heads, uint32_t kv_heads,
                                     cudaStream_t stream=nullptr, uint32_t boundary=0) {
    if (!positions || !pages || !query || !keys || !values || !output ||
        !tokens || boundary>=tokens || !q_heads || !kv_heads || q_heads%kv_heads) return cudaErrorInvalidValue;
    const unsigned ratio=q_heads/kv_heads;
    const unsigned group=ratio%4==0 ? 4 : 2;
    if (ratio%group || q_heads/group>65535) return cudaErrorInvalidValue;
    const unsigned tiles=(boundary/16+(boundary%16!=0))+1+(tokens-boundary-1)/16;
    if (group==2)
        bf16_detail::span128<2><<<dim3(tiles,q_heads/2),64,0,stream>>>(
            positions,pages,query,keys,values,output,tokens,kv_heads,boundary);
    else
        bf16_detail::span128<4><<<dim3(tiles,q_heads/4),128,0,stream>>>(
            positions,pages,query,keys,values,output,tokens,kv_heads,boundary);
    return cudaGetLastError();
}
} // namespace muxrt::cuda

namespace muxrt::cuda {
// Append and attend for a 128-wide BF16 cache with 16-token pages.
// Packed or short turns cannot assume consecutive absolute positions.
inline cudaError_t bf16_turn(const Position* pos, const uint32_t* pages, const float* query,
                            const float* k, const float* v, __nv_bfloat16* keys,
                            __nv_bfloat16* values, float* out, unsigned n, unsigned heads,
                            unsigned kv, bool contiguous, cudaStream_t stream=nullptr) {
    if (!pos || !pages || !query || !k || !v || !keys || !values || !out ||
        !n || !kv || !heads || heads>65535 || heads%kv) return cudaErrorInvalidValue;
    const dim3 threads(32,16);
    if (n==1) {
        detail::attend<128,true><<<dim3(1,heads),threads,0,stream>>>(
            pos,pages,16,query,keys,values,kv,out,k,v);
        return cudaGetLastError();
    }
    detail::append<128><<<dim3(n,kv),32,0,stream>>>(pos,pages,16,k,v,keys,values);
    auto status=cudaGetLastError();
    if (status!=cudaSuccess) return status;
    if (contiguous && n>=16 && (heads/kv)%4==0)
        return bf16_span_prefill(pos,pages,query,keys,values,out,n,heads,kv,stream);
    detail::attend<128><<<dim3(n,heads),threads,0,stream>>>(pos,pages,16,query,keys,values,kv,out);
    return cudaGetLastError();
}
} // namespace muxrt::cuda
