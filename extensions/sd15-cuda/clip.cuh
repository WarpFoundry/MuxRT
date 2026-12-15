#pragma once
#include "weights.cuh"
#include <mma.h>

namespace sd15 {
namespace clip {
constexpr int rows=154, width=768, elements=rows*width;

__global__ void embed(half* x,const int* ids,const half* token,const half* pos) {
    int row=blockIdx.x;
    for (int i=threadIdx.x;i<width;i+=blockDim.x)
        x[row*width+i]=token[ids[row]*width+i]+pos[(row%77)*width+i];
}

__global__ void layernorm(const half* x,half* y,const half* w,const half* b,int channels,float eps) {
    __shared__ float scratch[256];
    int i=threadIdx.x,offset=blockIdx.x*channels;
    float mean=0;
    for (int pass=0;pass<2;++pass) {
        float sum=0;
        for (int c=i;c<channels;c+=256) {
            float f=float(x[offset+c])-mean;
            sum+=pass ? f*f : f;
        }
        scratch[i]=sum;
        __syncthreads();
        for (int stride=128;stride;stride/=2) {
            if (i<stride) scratch[i]+=scratch[i+stride];
            __syncthreads();
        }
        if (!pass) mean=scratch[0]/channels;
        __syncthreads();
    }
    float inv=rsqrtf(scratch[0]/channels+eps);
    for (int c=i;c<channels;c+=256)
        y[offset+c]=__float2half((float(x[offset+c])-mean)*inv*float(w[c])+float(b[c]));
}

// Each warp owns 16 rows by 16 channels. Input rows are padded to a
// multiple of 16 in the encoder scratch, never in the returned context.
__global__ void linear(const half* x,const half* w,const half* b,half* y,
                       int in,int out,bool gelu,bool residual) {
    using namespace nvcuda;
    int row=blockIdx.y*16,col=blockIdx.x*16;
    wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a;
    wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> bt;
    wmma::fragment<wmma::accumulator,16,16,16,float> acc;
    wmma::fill_fragment(acc,0.f);
    for (int k=0;k<in;k+=16) {
        wmma::load_matrix_sync(a,x+row*in+k,in);
        wmma::load_matrix_sync(bt,w+col*in+k,in);
        wmma::mma_sync(acc,a,bt,acc);
    }
    __shared__ __align__(32) float tile[256];
    wmma::store_matrix_sync(tile,acc,16,wmma::mem_row_major);
    __syncwarp();
    for (int i=threadIdx.x;i<256;i+=32) {
        int r=row+i/16,c=col+i%16;
        if (r>=rows) continue;
        int idx=r*out+c;
        float z=tile[i]+float(b[c]);
        if (gelu) z=z/(1.f+expf(-1.702f*z));
        y[idx]=__float2half(z+(residual ? float(y[idx]) : 0.f));
    }
}

__global__ void causal(const half* q,const half* k,const half* v,half* dst) {
    __shared__ float score[77];
    int t=threadIdx.x,row=blockIdx.x,head=blockIdx.y*64;
    int start=row/77*77,last=row%77;
    if (t<=last) {
        float a=0;
        for (int i=0;i<64;++i)
            a+=float(q[row*width+head+i])*float(k[(start+t)*width+head+i]);
        score[t]=a*0.125f;
    }
    __syncthreads();
    if (t==0) {
        float peak=score[0],sum=0;
        for(int i=1;i<=last;++i) peak=fmaxf(peak,score[i]);
        for(int i=0;i<=last;++i) sum+=(score[i]=expf(score[i]-peak));
        for(int i=0;i<=last;++i) score[i]/=sum;
    }
    __syncthreads();
    if (t<64) {
        float a=0;
        for (int i=0;i<=last;++i) a+=score[i]*float(v[(start+i)*width+head+t]);
        dst[row*width+head+t]=__float2half(a);
    }
}

class Encoder {
    Weights weights;
    int* ids=nullptr;
    half *arena=nullptr;
    static constexpr int padded=160*width;

    void run(half* result) {
        auto slot=[&](int n) -> half* { return arena ? arena+padded*n : nullptr; };
        auto x=slot(0),tmp=slot(1),q=slot(2),k=slot(3),v=slot(4),att=slot(5);
        auto token=weights("text_model.embeddings.token_embedding.weight",{49408,width});
        auto pos=weights("text_model.embeddings.position_embedding.weight",{77,width});
        if (arena) embed<<<rows,256>>>(x,ids,token,pos);
        auto norm=[&](string name,half* dest) {
            auto w=weights(name+".weight",{width}),b=weights(name+".bias",{width});
            if (arena) layernorm<<<rows,256>>>(x,dest,w,b,width,1e-5f);
        };
        auto project=[&](string name,half* src,half* dest,int in=width,int out=width) {
            auto w=weights(name+".weight",{out,in}),b=weights(name+".bias",{out});
            if (arena) linear<<<dim3(out/16,10),32>>>(src,w,b,dest,in,out,out>width,dest==x);
        };
        for (int i=0;i<12;++i) {
            string layer="text_model.encoder.layers."+std::to_string(i)+".";
            norm(layer+"layer_norm1",tmp);
            project(layer+"self_attn.q_proj",tmp,q);
            project(layer+"self_attn.k_proj",tmp,k);
            project(layer+"self_attn.v_proj",tmp,v);
            if (arena) causal<<<dim3(rows,12),96>>>(q,k,v,att);
            project(layer+"self_attn.out_proj",att,x);
            norm(layer+"layer_norm2",tmp);
            project(layer+"mlp.fc1",tmp,q,width,3072);
            project(layer+"mlp.fc2",q,x,3072,width);
        }
        norm("text_model.final_layer_norm",result);
    }
public:
    explicit Encoder(const fs::path& root):weights(root/"text_encoder/model.fp16.safetensors") {
        run(nullptr);
    }
    template<class Allocate> void load(Allocate alloc) {
        weights.load(alloc);
        ids=static_cast<int*>(alloc(rows*sizeof(int),"tokens"));
        arena=static_cast<half*>(alloc(6*padded*sizeof(half),"clip"));
        check(cudaMemset(arena,0,6*padded*sizeof(half)));
    }
    void encode(const std::vector<int>& input,half* result) {
        require(arena && result && input.size()==rows,"invalid CLIP input");
        for (int id:input) require(id>=0 && id<49408,"invalid token index");
        check(cudaMemcpy(ids,input.data(),rows*sizeof(int),cudaMemcpyHostToDevice));
        run(result);
        check(cudaGetLastError());
    }
};
}
}
