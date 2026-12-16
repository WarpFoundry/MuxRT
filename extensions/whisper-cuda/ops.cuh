#pragma once
#include "weights.cuh"
#include "../cuda-common/transformer.cuh"

namespace whisper {
namespace ops {
using namespace muxrt_cuda;
__global__ void windows(const half* x,half* y,int c,int stride,int size) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=size) return;
    int frame=i/(c*3)*stride+i%3-1;
    y[i]=frame>=0 && frame<3000 ? x[frame*c+i/3%c] : half(0);
}

__global__ void gelu(half* x,int n) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i<n) {
        float v=x[i];
        x[i]=__float2half(.5f*v*(1.f+erff(v*.7071067811865475f)));
    }
}

__device__ float sum(float x) {
    for(int mask=16;mask;mask/=2) x+=__shfl_xor_sync(0xffffffff,x,mask);
    return x;
}

// Both lanes of a paired projection reuse the same weight fragments.
// Each dot retains the scalar reduction order.
template<int Rows>
__device__ void dot(const half* a,const half* b,int n,float (&result)[Rows]) {
    int lane=threadIdx.x%32;
    for(int j=lane*4;j<n;j+=128) {
        float2 v=__half22float2(*reinterpret_cast<const half2*>(b+j));
        float2 w=__half22float2(*reinterpret_cast<const half2*>(b+j+2));
        #pragma unroll
        for(int i=0;i<Rows;i++) {
            float2 u=__half22float2(*reinterpret_cast<const half2*>(a+i*n+j));
            result[i]+=u.x*v.x+u.y*v.y;
            u=__half22float2(*reinterpret_cast<const half2*>(a+i*n+j+2));
            result[i]+=u.x*w.x+u.y*w.y;
        }
    }
    #pragma unroll
    for(int i=0;i<Rows;i++) result[i]=sum(result[i]);
}

// Update one device record before launching a decoder turn. Capture
// never embeds the host input token or growing prefix length.
struct Step {int length;int ids[2];};

template<int Rows>
__global__ void matvec(const half* x,Linear w,half* out,int n,int stride,const Step* append) {
    if(append) out+=(append->length-1)*384;
    int row=blockIdx.x*8+threadIdx.x/32;
    float totals[Rows]={};
    dot(x,w.w+row*n,n,totals);
    if(threadIdx.x%32==0) {
        float bias=w.b ? float(w.b[row]) : 0.f;
        for(int i=0;i<Rows;i++) out[i*stride+row]=__float2half(totals[i]+bias);
    }
}

__global__ void embed(const half* tokens,const half* positions,half* x,const Step* step) {
    int id=step->ids[blockIdx.x],pos=step->length-1;
    x+=blockIdx.x*384;
    int i=threadIdx.x;
    x[i]=tokens[id*384+i]+positions[pos*384+i];
}

// Decode attention uses one score per time and head. The encoder cache
// stays resident across token steps, with only the decoder prefix growing.
__global__ void score(const half* q,const half* k,half* out,int length,int stride,const Step* step) {
    if(step) length=step->length;
    q+=blockIdx.z*384; k+=blockIdx.z*stride; out+=blockIdx.z*6*length;
    int time=blockIdx.x*8+threadIdx.x/32,h=blockIdx.y;
    if(time>=length) return;
    int j=time*384+h*64+threadIdx.x%32;
    float s=sum(float(q[j%384])*float(k[j])+float(q[j%384+32])*float(k[j+32]));
    if(threadIdx.x%32==0) out[h*length+time]=__float2half(s*.125f);
}

template<bool Transposed>
__global__ void weighted(const half* probs,const half* value,half* out,int length,const Step* step) {
    if(!Transposed) length=step->length;
    probs+=blockIdx.y*6*length;
    value+=blockIdx.y*(Transposed ? 1500 : 448)*384;
    out+=blockIdx.y*384;
    int c=blockIdx.x*8+threadIdx.x/32;
    float s=0;
    for(int i=threadIdx.x%32;i<length;i+=32)
        s+=float(probs[(c/64)*length+i])*float(value[Transposed ? c*length+i : i*384+c]);
    s=sum(s);
    if(threadIdx.x%32==0) out[c]=__float2half(s);
}

struct Best {float score;int id;};
__device__ Best winner(Best a,Best b) {
    return a.score>b.score || (a.score==b.score && a.id<b.id) ? a : b;
}
constexpr int tiles=(50258+7)/8;
template<int Rows>
__global__ void logits(const half* x,const half* tokens,const uint8_t* mask,Best* partial,const Step* step) {
    if(step->length!=4) mask+=51865;
    __shared__ Best lanes[Rows][8];
    int warp=threadIdx.x/32,id=blockIdx.x*8+warp;
    float totals[Rows]={};
    bool allowed=id<=50257 && !mask[id];
    if(allowed) dot(x,tokens+id*384,384,totals);
    if(threadIdx.x%32==0) {
        for(int i=0;i<Rows;++i) lanes[i][warp]={allowed ? totals[i] : -INFINITY,id};
    }
    __syncthreads();
    if(threadIdx.x<Rows) {
        auto row=lanes[threadIdx.x];
        Best best=row[0];
        for(int i=1;i<8;i++) best=winner(best,row[i]);
        partial[threadIdx.x*tiles+blockIdx.x]=best;
    }
}
__global__ void argmax(const Best* partial,Best* results) {
    partial+=blockIdx.x*tiles;
    __shared__ Best lanes[256];
    int t=threadIdx.x;
    Best best=partial[t];
    for(int i=t+256;i<tiles;i+=256) best=winner(best,partial[i]);
    lanes[t]=best;
    __syncthreads();
    for(int d=128;d;d/=2) {
        if(t<d) lanes[t]=winner(lanes[t],lanes[t+d]);
        __syncthreads();
    }
    if(!t) results[blockIdx.x]=lanes[0];
}
}
}
