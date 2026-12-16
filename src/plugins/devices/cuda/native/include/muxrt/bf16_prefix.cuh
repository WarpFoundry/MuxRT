#pragma once
#include "paged_attention.cuh"
#include <algorithm>
#include <cuda_bf16.h>

namespace muxrt::cuda {
// Compare only fresh, causal rows. Keep at least one query per request
// for its own readout. A sub-tile saving rarely repays the per-layer copy.
template<class Rows>
unsigned batch_prefix(const Rows& rows) {
    if (rows.size()<2) return 0;
    unsigned common=rows.front().cache.pending;
    for (const auto& row:rows) {
        if (!row.tokens || row.cache.committed || !row.cache.pending) return 0;
        common=std::min(common,row.cache.pending-1);
        if (common*(rows.size()-1)<32) return 0;
        if (&row!=&rows.front())
            common=std::mismatch(row.tokens,row.tokens+common,rows.front().tokens).first-row.tokens;
    }
    return common*(rows.size()-1)>=32 ? common : 0;
}

namespace prefix_detail {
struct Targets { unsigned start[3]; };
// The source sequence computed the common prefix. Each follower owns
// private pages, including the page that straddles the first new query.
template<unsigned Channels,unsigned Page>
__global__ void replicate(const Position* positions,const uint32_t* pages,
                          uint4* keys,uint4* values,Targets dst) {
    const auto token=blockIdx.x;
    const auto table=positions[dst.start[blockIdx.y]].table;
    const size_t src=detail::slot(pages+positions[0].table,Page,token)*(Channels/8);
    const size_t out=detail::slot(pages+table,Page,token)*(Channels/8);
    for (unsigned i=threadIdx.x;i<Channels/8;i+=blockDim.x) {
        keys[out+i]=keys[src+i];
        values[out+i]=values[src+i];
    }
}
} // namespace prefix_detail

template<unsigned Channels,unsigned Page>
cudaError_t replicate_prefix(const Position* pos,const uint32_t* pages,
                             __nv_bfloat16* keys,__nv_bfloat16* values,
                             unsigned common,const unsigned* ends,unsigned width,
                             cudaStream_t stream) {
    static_assert(Channels && Channels%8==0 && Page);
    if (!common) return cudaSuccess;
    if (!ends || width<2 || width>4 || common>=ends[0]) return cudaErrorInvalidValue;
    prefix_detail::Targets dst{};
    for (unsigned i=0;i<width-1;++i) dst.start[i]=ends[i];
    prefix_detail::replicate<Channels,Page><<<dim3(common,width-1),256,0,stream>>>(
        pos,pages,reinterpret_cast<uint4*>(keys),reinterpret_cast<uint4*>(values),dst);
    return cudaGetLastError();
}
} // namespace muxrt::cuda
