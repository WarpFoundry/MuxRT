#pragma once
#include "bf16_prefill.cuh"

namespace muxrt::cuda::bf16_detail {
// One CTA owns a 128-key segment of one KV head. Four warps reuse its
// staged pages. Only the final segment writes the current cache entry.
__global__ void partial(const Position* pos,const uint32_t* ids,const float* query,
                        B* keys,B* values,const float* k,const float* v,float* parts) {
    constexpr unsigned D=128;
    unsigned base=blockIdx.x*128;
    unsigned end=pos->index+1;
    if(base>=end) return;
    unsigned lane=threadIdx.x%32,c=lane%4*2;
    unsigned h=blockIdx.y*4+threadIdx.x/32;
    __shared__ B tile[128][D+8];
    auto stage=[&](B* pool,const float* current) {
        #pragma unroll
        for(unsigned i=threadIdx.x;i<128*D/8;i+=128) {
            unsigned r=i/16,d=i%16*8,t=base+r;
            size_t page=ids[pos->table+min(t,end-1)/16];
            size_t offset=((page*16+t%16)*gridDim.y+blockIdx.y)*D+d;
            if(t==end-1) continue;
            __pipeline_memcpy_async(&tile[r][d],pool+offset,16,t>=end?16u:0u);
        }
        __pipeline_commit();
        if(end-1-base<128) {
            unsigned t=end-1,d=threadIdx.x;
            size_t page=ids[pos->table+t/16];
            B x=B(current[blockIdx.y*D+d]);
            pool[((page*16+t%16)*gridDim.y+blockIdx.y)*D+d]=x;
            tile[t-base][d]=x;
        }
    };
    stage(keys,k);
    A q[8];
    #pragma unroll
    for(int i=0;i<8;++i) for(int j=0;j<2;++j) {
        auto offset=h*D+i*16+j*8+c;
        q[i].x[2*j]=q[i].x[2*j+1]=pair(query[offset],query[offset+1]);
    }
    F scores[16]={};
    __pipeline_wait_prior(0);
    __syncthreads();
    #pragma unroll
    for(int i=0;i<8;++i) for(int j=0;j<16;++j) {
        auto key=read<false>(&tile[j*8+lane%8][i*16+(lane/8%2)*8]);
        dot(scores[j],q[i],key);
    }
    __syncthreads();
    stage(values,v);
    float top=-CUDART_INF_F,sum=0;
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
    #pragma unroll
    for(int j=0;j<16;++j) {
        float a=exp2f(scores[j].x[0]*factor-shift);
        float b=exp2f(scores[j].x[1]*factor-shift);
        weights[j/2].x[j%2*2]=weights[j/2].x[j%2*2+1]=pair(a,b);
        sum+=a;
        sum+=b;
    }
    for(int step=2;step;step/=2) sum+=__shfl_xor_sync(0xffffffff,sum,step);
    F acc[16]={};
    __pipeline_wait_prior(0);
    __syncthreads();
    #pragma unroll
    for(int i=0;i<8;++i) for(int j=0;j<16;++j) {
        auto value=read<true>(&tile[i*16+lane%16][j*8]);
        dot(acc[j],weights[i],value);
    }
    parts+=(blockIdx.x*gridDim.y*4+h)*132;
    if(lane==0) parts[128]=top*rsqrtf(float(D))+__logf(sum);
    if(lane<4) {
        #pragma unroll
        for(int i=0;i<16;++i) for(int b=0;b<2;++b)
            parts[i*8+c+b]=acc[i].x[b]*__fdividef(1.f,sum);
    }
}

// Keep the same eight-way tree for every graph replay. Only active
// segments contribute to the normalizer, in ascending segment order.
__global__ void merge(const Position* pos,const float* parts,float* out) {
    const unsigned h=blockIdx.x,d=threadIdx.x;
    const unsigned n=pos->index/128+1;
    const unsigned stride=gridDim.x*132;
    parts+=h*132;
    float top=-CUDART_INF_F;
    float logs[8];
    #pragma unroll
    for (unsigned i=0;i<8;++i) {
        logs[i]=i<n ? parts[i*stride+128] : -CUDART_INF_F;
        top=fmaxf(top,logs[i]);
    }
    float mass[8];
    #pragma unroll
    for (unsigned i=0;i<8;++i) mass[i]=__expf(logs[i]-top);
    #pragma unroll
    for (int step=4;step;step/=2)
        for(int i=0;i<step;++i) mass[i]+=mass[i+step];
    float lse=top+__logf(mass[0]);
    float value=0;
    #pragma unroll
    for(unsigned i=0;i<8;++i)
        if(i<n) value=__fmaf_rn(__expf(logs[i]-lse),parts[i*stride+d],value);
    out[h*128+d]=value;
}
} // namespace muxrt::cuda::bf16_detail

namespace muxrt::cuda {
// One token, four query heads per KV head, 128 channels and 16-token
// pages. Position indices must be within the provisioned context.
inline constexpr size_t split_elements(unsigned kv) { return size_t(kv)*4*8*132; }

inline cudaError_t bf16_split_decode(const Position* pos,const uint32_t* pages,const float* query,
                                     const float* k,const float* v,__nv_bfloat16* keys,
                                     __nv_bfloat16* values,float* out,unsigned kv,unsigned context,
                                     float* parts,size_t elements,cudaStream_t stream=nullptr) {
    if (!pos || !pages || !query || !k || !v || !keys || !values || !out || !parts ||
        !kv || kv>65535 || !context || context>1024 || elements<split_elements(kv))
        return cudaErrorInvalidValue;
    bf16_detail::partial<<<dim3((context+127)/128,kv),128,0,stream>>>(
        pos,pages,query,keys,values,k,v,parts);
    auto status=cudaGetLastError();
    if(status!=cudaSuccess) return status;
    bf16_detail::merge<<<kv*4,128,0,stream>>>(pos,parts,out);
    return cudaGetLastError();
}
} // namespace muxrt::cuda
