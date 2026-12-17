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

// One source and one copy launch per layer. Compare the at most six
// pairs once, then choose the subset omitting the most queries. Retain
// input order, including unrelated requests before or between matches.
struct PrefixGroup {
    unsigned leader=0, mask=0, length=0;
    unsigned skip(unsigned i) const { return (mask & (1u<<i)) ? length : 0; }

    BatchPrefix bind(const unsigned* ends, unsigned width) const {
        BatchPrefix plan{};
        if (!length) return plan;
        plan.length=length;
        plan.source=leader ? ends[leader-1] : 0;
        for (unsigned i=1;i<width;++i)
            if (skip(i)) plan.start[plan.followers++]=ends[i-1];
        return plan;
    }
};

template<class Rows>
PrefixGroup prefix_group(const Rows& rows) {
    if (rows.size()<2 || rows.size()>4) return {};
    for (const auto& row:rows)
        if (!row.tokens || row.cache.committed || !row.cache.pending) return {};
    PrefixGroup best{};
    // Require at least one tile of omitted work, as for whole batches.
    uint64_t saved=31;
    for (unsigned i=0;i+1<rows.size();++i) {
        unsigned match[4]={};
        for (unsigned j=i+1;j<rows.size();++j) {
            const auto n=std::min(rows[i].cache.pending,rows[j].cache.pending)-1;
            const auto* x=rows[i].tokens;
            match[j]=std::mismatch(x,x+n,rows[j].tokens).first-x;
        }
        for (unsigned j=i+1;j<rows.size();++j) {
            unsigned mask=0, count=0;
            for (unsigned k=i+1;k<rows.size();++k)
                if (match[k]>=match[j]) { mask|=1u<<k; ++count; }
            const uint64_t gain=uint64_t(count)*match[j];
            if (gain>saved) {
                best={i,mask,match[j]};
                saved=gain;
            }
        }
    }
    return best;
}

namespace prefix_detail {
// The source sequence computed the common prefix. Each follower owns
// private pages, including the page that straddles the first new query.
template<unsigned Channels,unsigned Page>
__global__ void replicate(const Position* positions,const uint32_t* pages,
                          uint4* keys,uint4* values,BatchPrefix dst) {
    const auto token=blockIdx.x;
    const auto table=positions[dst.start[blockIdx.y]].table;
    const size_t src=detail::slot(pages+positions[dst.source].table,Page,token)*(Channels/8);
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
                             BatchPrefix dst,unsigned tokens,cudaStream_t stream) {
    static_assert(Channels && Channels%8==0 && Page);
    if (!dst.length) return cudaSuccess;
    if (!dst.valid(tokens)) return cudaErrorInvalidValue;
    prefix_detail::replicate<Channels,Page><<<dim3(dst.length,dst.followers),256,0,stream>>>(
        pos,pages,reinterpret_cast<uint4*>(keys),reinterpret_cast<uint4*>(values),dst);
    return cudaGetLastError();
}

template<unsigned Channels,unsigned Page>
cudaError_t replicate_prefix(const Position* pos,const uint32_t* pages,
                             __nv_bfloat16* keys,__nv_bfloat16* values,
                             unsigned common,const unsigned* ends,unsigned width,
                             cudaStream_t stream) {
    if (!common) return cudaSuccess;
    if (!ends || width<2 || width>4 || common>=ends[0]) return cudaErrorInvalidValue;
    BatchPrefix dst{common,width-1};
    std::copy_n(ends,width-1,dst.start);
    return replicate_prefix<Channels,Page>(pos,pages,keys,values,dst,ends[width-1],stream);
}
} // namespace muxrt::cuda
