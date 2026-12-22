#pragma once
#include "ops.cuh"
#include <muxrt/bf16_gemm.cuh>

namespace hybrid {
__global__ void causal_weights(B* scores,int rows,int length,int width) {
    extern __shared__ float work[];
    int end=length-rows+blockIdx.x%rows+1;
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
                              int heads,int kv,int width,int rows,int length) {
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
    causal_weights<<<heads*rows,32,length*sizeof(float)>>>(scores,rows,length,width);
    for(int i=0;i<calls;++i) {
        int head=i*offset;
        gemm.batch(scores+head*plane,{length,stride*plane},
                   v+(head/group)*width,{kv*width,kv_stride},
                   out+head*width,{heads*width,stride*width},rows,width,length,count,false);
    }
    int size=rows*heads*width;
    apply_gate<<<(size+255)/256,256>>>(q,out,size,width);
}
}
