// Causal paged attention with FP32 accumulation for packed, variable-length turns.
// All launch arguments are device views owned by the calling instance.
#pragma once
#include <cuda_runtime.h>
#include <muxrt/launch_profile.hpp>
#include <math_constants.h>
#include <cstdint>
#include <initializer_list>

namespace muxrt::cuda {
struct Position {
    uint32_t table; // offset of this sequence in the flattened page-ID array
    uint32_t index; // absolute token position within this sequence
};

// Only fresh, token-identical causal prefixes can be omitted from the
// follower queries. The caller still reserves private pages for each row.
struct BatchPrefix {
    // Source and starts are offsets in the packed query array.
    uint32_t length=0, followers=0, start[3]={}, source=0;

    bool valid(uint32_t tokens) const {
        if (!length || !followers || followers>3 || source>=tokens || length>=tokens-source)
            return false;
        uint32_t last=source+length;
        for (unsigned i=0;i<followers;++i) {
            if (start[i]<=last || start[i]>=tokens) return false;
            last=start[i];
        }
        return true;
    }
};

namespace detail {
__device__ inline size_t slot(const uint32_t* ids, uint32_t width, uint32_t index) {
    return size_t(ids[index / width]) * width + index % width;
}

// One warp writes one KV head. A separate launch orders the complete append
// before any query in this turn can see its new prefix.
template<int Dim, bool Share=false, class Cache>
__global__ void append(const Position* positions, const uint32_t* pages, uint32_t width,
                       const float* keys, const float* values, Cache* k_pool, Cache* v_pool,
                       BatchPrefix prefix={}) {
    const auto pos = positions[blockIdx.x];
    const size_t src = (size_t(blockIdx.x) * gridDim.y + blockIdx.y) * Dim;
    const size_t dst = (slot(pages + pos.table, width, pos.index) * gridDim.y + blockIdx.y) * Dim;
    for (int d = threadIdx.x; d < Dim; d += 32) {
        k_pool[dst + d] = keys[src + d];
        v_pool[dst + d] = values[src + d];
    }
    if constexpr (Share) {
        const unsigned token=blockIdx.x-prefix.source;
        if (token>=prefix.length) return;
        for (unsigned i=0;i<prefix.followers;++i) {
            const auto table=positions[prefix.start[i]].table;
            const size_t target=(slot(pages+table,width,token)*gridDim.y+blockIdx.y)*Dim;
            for (int d=threadIdx.x;d<Dim;d+=32) {
                k_pool[target+d]=keys[src+d];
                v_pool[target+d]=values[src+d];
            }
        }
    }
}

// Limit shared storage for larger head dimensions.
template<int Dim>
inline constexpr unsigned attention_rows = Dim <= 512 ? 16 : Dim <= 1024 ? 8 : 1;

// Reuse one key and value across adjacent query heads of the same KV
// group. Keep the same 16 prefix partitions and FP32 reduction order.
template<int Dim,int Group,int Unroll=4,class Cache=float,class Output=float*>
__global__ void grouped(const Position* positions, const uint32_t* pages,
                        const float* query, const Cache* keys, const Cache* values,
                        uint32_t heads, Output output) {
    constexpr unsigned tile=attention_rows<Dim>, cols=Dim/32;
    static_assert(tile==16 && Group*cols<=tile);
    const auto pos=positions[blockIdx.x];
    const auto lane=threadIdx.x, warp=threadIdx.y;
    const unsigned head=blockIdx.y/(gridDim.y/heads);
    const size_t base=(size_t(blockIdx.x)*gridDim.y+blockIdx.y)*Group*Dim+lane;
    float q[Group][cols], acc[Group][cols]={}, peaks[Group], sums[Group]={};
    for(int h=0;h<Group;++h) {
        peaks[h]=-CUDART_INF_F;
        for(int i=0;i<cols;++i) q[h][i]=query[base+h*Dim+32*i];
    }
    #pragma unroll Unroll
    for(size_t t=warp;t<=pos.index;t+=tile) {
        const auto at=(slot(pages+pos.table,16,t)*heads+head)*Dim+lane;
        float k[cols],v[cols];
        for(int i=0;i<cols;++i) {
            k[i]=keys[at+32*i];
            v[i]=values[at+32*i];
        }
        #pragma unroll
        for(int h=0;h<Group;++h) {
            float score=0;
            for(int i=0;i<cols;++i) score+=q[h][i]*k[i];
            for(int step=16;step;step/=2) score+=__shfl_xor_sync(0xffffffff,score,step);
            score*=rsqrtf(float(Dim));
            const float top=fmaxf(score,peaks[h]);
            const float scale=expf(peaks[h]-top), weight=expf(score-top);
            for(int i=0;i<cols;++i) acc[h][i]=acc[h][i]*scale+weight*v[i];
            sums[h]=sums[h]*scale+weight;
            peaks[h]=top;
        }
    }
    __shared__ float maxima[Group][tile], totals[Group][tile], data[Group][tile][Dim];
    for(int h=0;h<Group;++h) {
        if(!lane) {
            maxima[h][warp]=peaks[h];
            totals[h][warp]=sums[h];
        }
        for(int i=0;i<cols;++i) data[h][warp][lane+32*i]=acc[h][i];
    }
    __syncthreads();
    // Assign each remaining warp a disjoint 32-element output slice.
    if(warp>=Group*cols) return;
    const unsigned h=warp/cols, i=warp%cols;
    float top=lane<tile ? maxima[h][lane] : -CUDART_INF_F;
    for(int step=16;step;step/=2) top=fmaxf(top,__shfl_xor_sync(0xffffffff,top,step));
    float scale=lane<tile ? expf(maxima[h][lane]-top) : 0.f;
    float sum=lane<tile ? scale*totals[h][lane] : 0.f;
    for(int step=16;step;step/=2) sum+=__shfl_xor_sync(0xffffffff,sum,step);
    float total=0;
    #pragma unroll
    for(int j=0;j<tile;++j) total+=data[h][j][lane+32*i]*__shfl_sync(0xffffffff,scale,j);
    output[base+warp*32]=float(Cache(total/sum));
}

// Each warp accumulates a strided subset of the prefix. Rescale all
// partial softmaxes to one maximum before merging their weighted sums.
template<int Dim, bool Independent=false, class Cache=float, class Output=float*>
__global__ void attend(const Position* positions, const uint32_t* pages, uint32_t width,
                       const float* query, Cache* keys, Cache* values,
                       uint32_t heads, Output output, const float* last_k=nullptr,
                       const float* last_v=nullptr) {
    constexpr unsigned tile = attention_rows<Dim>;
    __shared__ float peaks[tile], sums[tile], data[tile][Dim];
    const auto pos = positions[blockIdx.x];
    const auto lane = threadIdx.x;
    const auto warp = threadIdx.y;
    const uint32_t head = blockIdx.y / (gridDim.y / heads);
    const size_t base = (size_t(blockIdx.x) * gridDim.y + blockIdx.y) * Dim + lane;
    float q[Dim / 32], acc[Dim / 32] = {};
    for (int i = 0; i < Dim / 32; ++i) q[i] = query[base + 32 * i];
    float peak = -CUDART_INF_F, sum = 0;
    auto accumulate = [&](const auto* key, const auto* value, int stride) {
        float score = 0;
        for (int i = 0; i < Dim / 32; ++i) score += q[i] * float(key[stride*i]);
        for (int step = 16; step; step /= 2) score += __shfl_xor_sync(0xffffffff, score, step);
        score *= rsqrtf(float(Dim));
        const float top = fmaxf(score, peak);
        const float scale = expf(peak - top), weight = expf(score - top);
        for (int i = 0; i < Dim / 32; ++i)
            acc[i] = acc[i] * scale + weight * float(value[stride*i]);
        sum = sum * scale + weight;
        peak = top;
    };
    size_t t=warp;
    if constexpr (Dim==64 || Dim==128) {
        // Load four immutable history rows before the softmax dependency
        // chain. Leave the current token and any partial group for the tail.
        for (; t+3*tile<pos.index; t+=4*tile) {
            float ks[4][Dim/32], vs[4][Dim/32];
            #pragma unroll
            for (int j=0; j<4; ++j) {
                const auto at=(slot(pages+pos.table,Independent ? 16 : width,t+tile*j)*heads+head)*Dim+lane;
                for (int i=0; i<Dim/32; ++i) {
                    ks[j][i] = float(keys[at+32*i]);
                    vs[j][i] = float(values[at+32*i]);
                }
            }
            #pragma unroll
            for (int j=0; j<4; ++j) accumulate(ks[j],vs[j],1);
        }
    }
    if constexpr (Independent) {
        static_assert(Dim==64 || Dim==128, "inline append requires a tiled history loop");
        // One query block per KV group appends the new slot. Every block
        // reads the new row directly from the input, so none depends on
        // another block's writes. Older slots are immutable during a turn.
        const size_t src = (size_t(blockIdx.x)*heads+head)*Dim + lane;
        if (!warp && blockIdx.y % (gridDim.y / heads) == 0) {
            const auto dst = (slot(pages + pos.table, 16, pos.index)*heads + head)*Dim + lane;
            for (int i=0; i<Dim/32; ++i) {
                keys[dst+32*i] = last_k[src+32*i];
                values[dst+32*i] = last_v[src+32*i];
            }
        }
        if (t<=pos.index) {
            float ks[4][Dim/32], vs[4][Dim/32];
            #pragma unroll
            for (int j=0; j<4; ++j) {
                const auto u=t+tile*j;
                if (u>pos.index) break;
                const auto at=(slot(pages+pos.table,16,u)*heads+head)*Dim+lane;
                for (int i=0; i<Dim/32; ++i) {
                    ks[j][i] = u==pos.index ? float(Cache(last_k[src+32*i])) : float(keys[at+32*i]);
                    vs[j][i] = u==pos.index ? float(Cache(last_v[src+32*i])) : float(values[at+32*i]);
                }
            }
            #pragma unroll
            for (int j=0; j<4; ++j) {
                if (t+tile*j>pos.index) break;
                accumulate(ks[j],vs[j],1);
            }
        }
    } else {
        #pragma unroll 4
        for (; t <= pos.index; t += tile) {
            const auto at = (slot(pages + pos.table, width, t) * heads + head) * Dim + lane;
            accumulate(keys+at,values+at,32);
        }
    }
    if (!lane) {
        peaks[warp] = peak;
        sums[warp] = sum;
    }
    for (int i = 0; i < Dim / 32; ++i) data[warp][lane + 32*i] = acc[i];
    __syncthreads();
    // Merge one 32-column stripe per warp for small heads. Keep the
    // original partial-sum order and handle heads wider than the CTA.
    constexpr unsigned writers = Dim/32 <= tile ? Dim/32 : 1;
    if (warp >= writers) return;
    float top = lane < tile ? peaks[lane] : -CUDART_INF_F;
    for (int step = 16; step; step /= 2)
        top = fmaxf(top, __shfl_xor_sync(0xffffffff, top, step));
    float scale = lane < tile ? expf(peaks[lane] - top) : 0.f;
    sum = lane < tile ? scale * sums[lane] : 0.f;
    for (int step = 16; step; step /= 2) sum += __shfl_xor_sync(0xffffffff, sum, step);
    for (int i = warp; i < Dim / 32; i += writers) {
        float total = 0;
        #pragma unroll
        for (int j = 0; j < tile; ++j)
            total += data[j][lane + 32*i] * __shfl_sync(0xffffffff, scale, j);
        output[base + 32*i] = float(Cache(total / sum));
    }
}
} // namespace detail

// The decoder owns this plan for its device and model. Every candidate
// uses the same 16-way FP32 reduction. Only KV reuse and unrolling vary.
struct AttentionPlan {
    unsigned group=1, unroll=0, min_tokens=0, dim=0;
    LaunchProfile profile{}, decode_profile{};

    // Independent queries can append inline if the grid fits in one
    // resident wave. The grouped prefill kernel has a different footprint.
    // Keep the one-block estimate for callers without a matching profile.
    bool inline_decode(unsigned tokens,unsigned q,unsigned sms) const {
        const unsigned resident=decode_profile.sms>0 && unsigned(decode_profile.sms)==sms
            && decode_profile.blocks_per_sm>0 ? decode_profile.blocks_per_sm : 1;
        return tokens && q && uint64_t(tokens)*q<=uint64_t(sms)*resident &&
               (group==1 || tokens<min_tokens);
    }

    static unsigned grouping(unsigned q, unsigned kv) {
        if (!q || !kv || q%kv) return 1;
        const unsigned ratio=q/kv;
        for (unsigned g:{4u,3u,2u}) if (ratio%g==0) return g;
        return 1;
    }

private:
    template<int Dim,int Group,class Cache,class Output>
    cudaError_t select(unsigned q,const muxrt_cuda_device_v1* hardware) {
        LaunchProfile full, compact;
        auto rc=full.inspect(detail::grouped<Dim,Group,4,Cache,Output>,512,0,hardware);
        if (rc!=cudaSuccess) return rc;
        rc=compact.inspect(detail::grouped<Dim,Group,2,Cache,Output>,512,0,hardware);
        if (rc!=cudaSuccess) return rc;
        if (!full.blocks_per_sm && !compact.blocks_per_sm) return cudaSuccess;
        // Prefer the longer unroll when it costs no resident blocks.
        unroll=compact.blocks_per_sm>full.blocks_per_sm ? 2 : 4;
        profile=unroll==2 ? compact : full;
        group=Group;
        dim=Dim;
        // Wait for enough work to supply one block per SM. Retain the
        // original crossover for four-head groups on larger devices.
        const unsigned per_token=q/Group;
        min_tokens=(profile.sms+per_token-1)/per_token;
        if (min_tokens<4) min_tokens=4;
        if (Group==4 && min_tokens>16) min_tokens=16;
        return cudaSuccess;
    }

public:
    template<int Dim,class Cache=float,class Output=float*>
    cudaError_t prepare(unsigned q, unsigned kv, unsigned width,
                        const muxrt_cuda_device_v1* hardware=nullptr) {
        static_assert(Dim==64 || Dim==128);
        *this={};
        if (width!=16) return cudaSuccess;
        auto rc=decode_profile.inspect(detail::attend<Dim,true,Cache,Output>,
                                       32*detail::attention_rows<Dim>,0,hardware);
        if (rc!=cudaSuccess) return rc;
        switch (grouping(q,kv)) {
        case 4: return select<Dim,4,Cache,Output>(q,hardware);
        case 3: return select<Dim,3,Cache,Output>(q,hardware);
        case 2: return select<Dim,2,Cache,Output>(q,hardware);
        default: return cudaSuccess;
        }
    }
};

// Q and output are [tokens, q_heads, Dim]. K and V are [tokens, kv_heads, Dim].
// Pools are [pages, width, kv_heads, Dim]. The caller supplies unique new slots,
// valid page IDs for every visible prefix and a position below UINT32_MAX.
// Synchronize the stream before committing, discarding or reusing the rows.
// Prepare the plan for the same Cache and Output types so occupancy reflects the actual
// kernel. Output is a writable linear view with a host validity check.
// Only the stored KV and final output round to Cache precision.
// Set independent only for one new token per sequence. All queries
// must see immutable older slots and disjoint append destinations.
template<int Dim,class Cache=float,class Output=float*>
cudaError_t planned_attention(const Position* positions, const uint32_t* pages, uint32_t width,
                            const float* query, const float* keys, const float* values,
                            Cache* k_pool, Cache* v_pool, Output output,
                            uint32_t tokens, uint32_t q_heads, uint32_t kv_heads,
                            cudaStream_t stream, const AttentionPlan& plan, bool independent=false,
                            BatchPrefix prefix={}) {
    static_assert(Dim > 0 && Dim % 32 == 0);
    if (!tokens || !width || !q_heads || !kv_heads || q_heads % kv_heads ||
        !positions || !pages || !query || !keys || !values || !k_pool || !v_pool || !output)
        return cudaErrorInvalidValue;
    if (prefix.length && (independent || !prefix.valid(tokens))) return cudaErrorInvalidValue;
    if constexpr (Dim == 64 || Dim == 128) {
        if (width==16 && (tokens==1 || (independent &&
            (plan.group==1 || tokens<plan.min_tokens)))) {
            detail::attend<Dim,true><<<dim3(tokens,q_heads),dim3(32,detail::attention_rows<Dim>),0,stream>>>(
                positions,pages,width,query,k_pool,v_pool,kv_heads,output,keys,values);
            return cudaGetLastError();
        }
    }
    if (prefix.length) {
        detail::append<Dim,true><<<dim3(tokens,kv_heads),32,0,stream>>>(
            positions,pages,width,keys,values,k_pool,v_pool,prefix);
    } else {
        detail::append<Dim><<<dim3(tokens,kv_heads),32,0,stream>>>(
            positions,pages,width,keys,values,k_pool,v_pool);
    }
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    if constexpr (Dim==64 || Dim==128) {
        if (width==16 && plan.dim==Dim && tokens>=plan.min_tokens &&
            plan.group>1 && (q_heads/kv_heads)%plan.group==0) {
            auto launch=[&](auto kernel) {
                kernel<<<dim3(tokens,q_heads/plan.group),dim3(32,16),0,stream>>>(
                    positions,pages,query,k_pool,v_pool,kv_heads,output);
                return cudaGetLastError();
            };
            switch (plan.group) {
            case 4: return launch(plan.unroll==2 ? detail::grouped<Dim,4,2,Cache,Output> : detail::grouped<Dim,4,4,Cache,Output>);
            case 3: return launch(plan.unroll==2 ? detail::grouped<Dim,3,2,Cache,Output> : detail::grouped<Dim,3,4,Cache,Output>);
            case 2: return launch(plan.unroll==2 ? detail::grouped<Dim,2,2,Cache,Output> : detail::grouped<Dim,2,4,Cache,Output>);
            }
        }
    }
    detail::attend<Dim><<<dim3(tokens, q_heads), dim3(32, detail::attention_rows<Dim>), 0, stream>>>(
        positions, pages, width, query, k_pool, v_pool, kv_heads, output);
    return cudaGetLastError();
}

// Preserve the standalone entry point and its original static policy.
template<int Dim>
cudaError_t paged_attention(const Position* positions, const uint32_t* pages, uint32_t width,
                            const float* query, const float* keys, const float* values,
                            float* k_pool, float* v_pool, float* output,
                            uint32_t tokens, uint32_t q_heads, uint32_t kv_heads,
                            cudaStream_t stream = nullptr) {
    return planned_attention<Dim>(positions,pages,width,query,keys,values,k_pool,v_pool,output,
                                  tokens,q_heads,kv_heads,stream,AttentionPlan{4,4,16,Dim});
}
} // namespace muxrt::cuda
