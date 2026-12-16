#pragma once
#include <algorithm>
#include <cstring>
#include "bf16_prefill.cuh"
#include <type_traits>

namespace muxrt::cuda::bf16_detail {
// Each CTA handles one partition of a KV head. Two or four warps reuse its
// staged pages. Only the final segment writes the current cache entry.
template<unsigned Parts,unsigned Group=4,bool MultiTile=(Parts==4)>
__global__ void partial(const Position* pos,const uint32_t* ids,const float* query,
                        B* keys,B* values,const float* k,const float* v,float* parts) {
    constexpr unsigned D=128;
    const unsigned row=blockIdx.z;
    pos+=row;
    query+=row*gridDim.y*Group*D;
    k+=row*gridDim.y*D;
    v+=row*gridDim.y*D;
    parts+=row*gridDim.y*Group*8*132;
    const unsigned end=pos->index+1;
    const unsigned tiles=(end+127)/128;
    const unsigned width=(tiles+Parts-1)/Parts;
    const unsigned first=blockIdx.x*width;
    if(first>=tiles) return;
    unsigned lane=threadIdx.x%32,c=lane%4*2;
    unsigned h=blockIdx.y*Group+threadIdx.x/32;
    // XOR eight-channel groups within each row to keep aligned 16-byte copies without padding.
    __shared__ B tile[128][D];
    auto cell=[&](unsigned r,unsigned d){return &tile[r][d^((r%8)*8)];};
    A q[8];
    #pragma unroll
    for(int i=0;i<8;++i) for(int j=0;j<2;++j) {
        auto offset=h*D+i*16+j*8+c;
        q[i].x[2*j]=q[i].x[2*j+1]=pair(query[offset],query[offset+1]);
    }
    F acc[16]={};
    float peak=-CUDART_INF_F,sum=0;
    for(unsigned tile_end=min(tiles,first+width);tile_end>first;--tile_end) {
        const unsigned base=(tile_end-1)*128;
        // Both K and V read the same eight pages. Clamp unused rows to a valid page.
        unsigned page_ids[8];
        #pragma unroll
        for(unsigned i=0;i<8;++i) page_ids[i]=ids[pos->table+min(base+i*16,end-1)/16];
        auto stage=[&](B* pool,const float* current) {
            // A CTA copies an integral fraction of a 16-token page each
            // step. Index by the unrolled step so page IDs stay in registers.
            constexpr unsigned threads=Group*32, vectors_per_page=16*D/8;
            static_assert(vectors_per_page%threads==0);
            #pragma unroll
            for(unsigned step=0;step<128*D/8/threads;++step) {
                unsigned i=threadIdx.x+step*threads;
                unsigned r=i/16,d=i%16*8,t=base+r;
                size_t page=page_ids[step/(vectors_per_page/threads)];
                size_t offset=((page*16+t%16)*gridDim.y+blockIdx.y)*D+d;
                if(t==end-1) continue;
                __pipeline_memcpy_async(cell(r,d),pool+offset,16,t>=end?16u:0u);
            }
            __pipeline_commit();
            if(end-1-base<128) {
                unsigned t=end-1;
                size_t page=ids[pos->table+t/16];
                #pragma unroll
                for(unsigned d=threadIdx.x;d<D;d+=Group*32) {
                    B x=B(current[blockIdx.y*D+d]);
                    pool[((page*16+t%16)*gridDim.y+blockIdx.y)*D+d]=x;
                    *cell(t-base,d)=x;
                }
            }
        };
        stage(keys,k);
        F scores[16]={};
        __pipeline_wait_prior(0);
        __syncthreads();
        #pragma unroll
        for(int i=0;i<8;++i) for(int j=0;j<16;++j) {
            auto key=read<false>(cell(j*8+lane%8,i*16+(lane/8%2)*8));
            dot(scores[j],q[i],key);
        }
        __syncthreads();
        stage(values,v);
        float top=peak;
        #pragma unroll
        for(int j=0;j<16;++j) for(int b=0;b<2;++b) {
            auto& s=scores[j].x[b];
            if(base+j*8+c+b>=end) s=-CUDART_INF_F;
            top=fmaxf(top,s);
        }
        for(int step=2;step;step/=2) top=fmaxf(top,__shfl_xor_sync(0xffffffff,top,step));
        A weights[8];
        const float factor=1.4426950408889634f*rsqrtf(float(D));
        const float shift=top*factor;
        if constexpr (MultiTile) {
            const float scale=peak==-CUDART_INF_F ? 0.f : exp2f((peak-top)*factor);
            sum*=scale;
            for(auto& f:acc) for(int b=0;b<2;++b) f.x[b]*=scale;
        }
        peak=top;
        #pragma unroll
        for(int j=0;j<16;++j) {
            float a=exp2f(scores[j].x[0]*factor-shift);
            float b=exp2f(scores[j].x[1]*factor-shift);
            weights[j/2].x[j%2*2]=weights[j/2].x[j%2*2+1]=pair(a,b);
            sum+=a;
            sum+=b;
        }
        __pipeline_wait_prior(0);
        __syncthreads();
        #pragma unroll
        for(int i=0;i<8;++i) for(int j=0;j<16;++j) {
            auto value=read<true>(cell(i*16+lane%16,j*8));
            dot(acc[j],weights[i],value);
        }
        if constexpr (MultiTile) __syncthreads();
    }
    for(int step=2;step;step/=2) sum+=__shfl_xor_sync(0xffffffff,sum,step);
    parts+=(blockIdx.x*gridDim.y*Group+h)*132;
    if(lane==0) parts[128]=peak*rsqrtf(float(D))+__logf(sum);
    if(lane<4) {
        #pragma unroll
        for(int i=0;i<16;++i) for(int b=0;b<2;++b)
            parts[i*8+c+b]=acc[i].x[b]*__fdividef(1.f,sum);
    }
}

struct ScalarStore {
    static constexpr unsigned width=1;
    template<class T>
    __device__ void operator()(T* out,unsigned i,const float (&v)[1]) const { out[i]=v[0]; }
};

// Keep a fixed tree for each graph width. Only active
// segments contribute to the normalizer, in ascending segment order.
template<unsigned Parts, class Output, class Store=ScalarStore>
__global__ void merge(const Position* pos,const float* parts,Output* out,Store store={}) {
    const unsigned h=blockIdx.x,d=threadIdx.x;
    pos+=blockIdx.y;
    constexpr unsigned channels=Store::width;
    static_assert(channels==1 || channels==4);
    parts+=blockIdx.y*gridDim.x*8*132;
    const unsigned tiles=pos->index/128+1;
    const unsigned width=(tiles+Parts-1)/Parts;
    const unsigned n=(tiles+width-1)/width;
    const unsigned stride=gridDim.x*132;
    parts+=h*132;
    float top=-CUDART_INF_F;
    float logs[Parts];
    #pragma unroll
    for (unsigned i=0;i<Parts;++i) {
        logs[i]=i<n ? parts[i*stride+128] : -CUDART_INF_F;
        top=fmaxf(top,logs[i]);
    }
    float mass[Parts];
    #pragma unroll
    for (unsigned i=0;i<Parts;++i) mass[i]=__expf(logs[i]-top);
    #pragma unroll
    for (int step=Parts/2;step;step/=2)
        for(int i=0;i<step;++i) mass[i]+=mass[i+step];
    float lse=top+__logf(mass[0]);
    float value[channels]={};
    #pragma unroll
    for(unsigned i=0;i<Parts;++i) {
        if(i>=n) continue;
        float weight=__expf(logs[i]-lse);
        const float* src=parts+i*stride+d*channels;
        float v[channels];
        if constexpr(channels==4) {
            const float4 packed=*reinterpret_cast<const float4*>(src);
            memcpy(v,&packed,sizeof(packed));
        } else v[0]=*src;
        #pragma unroll
        for(unsigned j=0;j<channels;++j) value[j]=__fmaf_rn(weight,v[j],value[j]);
    }
    store(out,(blockIdx.y*gridDim.x+h)*(128/channels)+d,value);
}
} // namespace muxrt::cuda::bf16_detail

namespace muxrt::cuda {
// One token per independent sequence with disjoint writable pages.
// Two or four query heads per KV head, 128 channels and 16-token
// pages. Position indices must be within the provisioned context.
template<unsigned Group=4>
inline constexpr size_t split_elements(unsigned kv) {
    static_assert(Group==2 || Group==4);
    return size_t(kv)*Group*8*132;
}

// The same eight scratch slots per head support both policies.
enum class DecodeSplit { by_width, fixed_eight };

template<unsigned Group=4,class Output=float,class Store=bf16_detail::ScalarStore>
inline cudaError_t bf16_split_decode(const Position* pos,const uint32_t* pages,const float* query,
                                     const float* k,const float* v,__nv_bfloat16* keys,
                                     __nv_bfloat16* values,Output* out,unsigned kv,unsigned context,
                                     float* parts,size_t elements,cudaStream_t stream=nullptr,
                                     unsigned sequences=1,Store store={},
                                     DecodeSplit policy=DecodeSplit::by_width) {
    if (!pos || !pages || !query || !k || !v || !keys || !values || !out || !parts ||
        !kv || kv>65535 || !context || context>4096 || !sequences || sequences>4 ||
        elements<sequences*split_elements<Group>(kv))
        return cudaErrorInvalidValue;
    auto launch=[&](auto count,auto multi) {
        constexpr unsigned parts_count=decltype(count)::value;
        bf16_detail::partial<parts_count,Group,decltype(multi)::value><<<dim3(std::min(parts_count,(context+127)/128),kv,sequences),Group*32,0,stream>>>(
            pos,pages,query,keys,values,k,v,parts);
        auto status=cudaGetLastError();
        if(status!=cudaSuccess) return status;
        bf16_detail::merge<parts_count><<<dim3(kv*Group,sequences),128/Store::width,0,stream>>>(pos,parts,out,store);
        return cudaGetLastError();
    };
    if (sequences==1 || policy==DecodeSplit::fixed_eight) {
        // Above eight tiles each partition can reuse shared staging.
        // Rescale the running softmax and fence all warps between tiles.
        using Eight=std::integral_constant<unsigned,8>;
        if (context>1024) return launch(Eight{},std::true_type{});
        return launch(Eight{},std::false_type{});
    }
    return launch(std::integral_constant<unsigned,4>{},std::true_type{});
}
} // namespace muxrt::cuda
