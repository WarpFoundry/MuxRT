#pragma once
#include "ops.cuh"
#include <algorithm>
#include <muxrt/bf16_gemm.cuh>

namespace hybrid {
// A full first window can skip the upper-right quarter of both
// attention products. Keep the existing grant for resumed or trimmed
// windows, and for small batches where extra launches dominate.
inline int causal_slice_rows(int grant,int first,int rows,int heads,int width,bool sm120) {
    if(sm120 && !first && rows==512 && grant==rows && width==256 && heads>=8)
        return rows/2;
    return grant;
}

// Scratch is counted in BF16 elements. Reserve padded KV capacity
// before choosing the largest safe slice, even when all live rows fit.
inline int attention_grant(int rows,int length,int heads,int context,
                           size_t shared_bytes,size_t pool,size_t reserved) {
    if(rows<256 || length<rows || length>context || heads<=0 ||
       size_t(length)*sizeof(float)>shared_bytes || reserved>=pool) return 0;
    const size_t available=pool-reserved;
#ifdef MUXRT_TRIAL_PREFILL
    // Keep the separate padded-recurrence experiment on its old schedule.
    if(size_t(rows)*heads*length<=available)
        return rows%16==0 && length%16==0 ? rows : 0;
#endif
    int padded=(length+15)/16*16;
    if(padded<=context && size_t(padded)*sizeof(float)<=shared_bytes)
        return int(std::min<size_t>((rows+15)/16,available/(size_t(heads)*padded)/16))*16;
    return 0;
}
__global__ void causal_weights(B* scores,int rows,int length,int width,int valid) {
    extern __shared__ float work[];
    int end=valid-rows+blockIdx.x%rows+1;
    // A dummy second query can extend one position beyond the KV tile.
    end=min(end,length);
    scores+=size_t(blockIdx.x)*length;
    for(int j=threadIdx.x;j<end;j+=32)
        work[j]=float(B(float(scores[j])*rsqrtf(float(width))));
    score_softmax(work,end);
    for(int j=threadIdx.x;j<length;j+=32)
        scores[j]=j<end ? B(work[j]) : B(0.f);
}
__global__ void apply_gate(const B* q,B* out,int size,int dim) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<size) {
        float gate=float(q[(2*(i/dim)+1)*dim+i%dim]);
        out[i]=B(float(out[i])*float(B(sigmoid(gate))));
    }
}
inline void batched_attention(const muxrt::cuda::Bf16Gemm& gemm,
                              const B* q,const B* k,const B* v,B* out,B* scores,
                              int heads,int kv,int width,int rows,int length,int valid) {
    int group=heads/kv;
    long long plane=1LL*rows*length;
    // Batch over the larger axis. MHA and MQA each need one call per product.
    bool across=kv>=group;
    int calls=across ? group : kv, count=heads/calls;
    int stride=across ? group : 1, offset=across ? 1 : group;
    int kv_stride=across ? width : 0;
    for(int i=0;i<calls;++i) {
        int head=i*offset;
        gemm.batch(q+2*head*width,{2*heads*width,2*stride*width},
                   k+(head/group)*width,{kv*width,kv_stride},
                   scores+head*plane,{length,stride*plane},rows,length,width,count,true);
    }
    causal_weights<<<heads*rows,32,length*sizeof(float)>>>(scores,rows,length,width,valid);
    for(int i=0;i<calls;++i) {
        int head=i*offset;
        gemm.batch(scores+head*plane,{length,stride*plane},
                   v+(head/group)*width,{kv*width,kv_stride},
                   out+head*width,{heads*width,stride*width},rows,width,length,count,false);
    }
    int size=rows*heads*width;
    apply_gate<<<(size+255)/256,256>>>(q,out,size,width);
}
// Only the query and output views advance. Each slice sees the KV prefix
// through its last query, and reuses the score arena on the same stream.
inline void attention_slices(const muxrt::cuda::Bf16Gemm& gemm,
                             const B* q,const B* k,const B* v,B* out,B* scores,
                             int heads,int kv,int width,int rows,int first,int grant) {
    int channels=heads*width;
    for(int i=0;i<rows;i+=grant) {
        int count=std::min(grant,rows-i);
        batched_attention(gemm,q+2*i*channels,k,v,out+i*channels,scores,
                          heads,kv,width,count,(first+i+count+15)/16*16,first+i+count);
    }
}
}
