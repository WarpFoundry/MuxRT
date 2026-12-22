#pragma once
#include <cuda_bf16.h>
#include <mma.h>

namespace hybrid {
using B=__nv_bfloat16;
__device__ float sum(float x) {
    for(int i=16;i;i>>=1) x+=__shfl_xor_sync(0xffffffff,x,i);
    return x;
}
__device__ float sigmoid(float x) {return 1.f/(1.f+expf(-x));}

__global__ void matvec(const B* x,const B* w,B* y,int n,int k) {
    int col=blockIdx.x*4+threadIdx.y;
    if(col>=n) return;
    float acc=0;
    for(int i=threadIdx.x;i<k;i+=32)
        acc=fmaf(float(x[blockIdx.y*k+i]),float(w[size_t(col)*k+i]),acc);
    acc=sum(acc);
    if(!threadIdx.x) y[blockIdx.y*n+col]=B(acc);
}

// Complete 16-row tiles use ordinary row-major SafeTensors weights.
__global__ void tiles(const B* x,const B* w,B* y,int n,int k) {
    using namespace nvcuda::wmma;
    int row=blockIdx.y*16,col=blockIdx.x*16;
    fragment<matrix_a,16,16,16,B,row_major> a;
    fragment<matrix_b,16,16,16,B,col_major> b;
    fragment<accumulator,16,16,16,float> c;
    fill_fragment(c,0.f);
    for(int i=0;i<k;i+=16) {
        load_matrix_sync(a,x+row*k+i,k);
        load_matrix_sync(b,w+size_t(col)*k+i,k);
        mma_sync(c,a,b,c);
    }
    __shared__ float out[256];
    store_matrix_sync(out,c,16,mem_row_major);
    __syncwarp();
    for(int i=threadIdx.x;i<256;i+=32) y[(row+i/16)*n+col+i%16]=B(out[i]);
}
inline void linear(const B* x,const B* w,B* y,int rows,int n,int k) {
    int bulk=n%16 ? 0 : rows/16*16;
    if(bulk) tiles<<<dim3(n/16,bulk/16),32>>>(x,w,y,n,k);
    if(rows>bulk) matvec<<<dim3((n+3)/4,rows-bulk),dim3(32,4)>>>(x+bulk*k,w,y+bulk*n,n,k);
}
__global__ void norm(const B* x,const B* w,B* y,int n,float eps) {
    x+=blockIdx.x*n; y+=blockIdx.x*n;
    float ss=0;
    for(int i=threadIdx.x;i<n;i+=32) ss+=float(x[i])*float(x[i]);
    float inv=rsqrtf(sum(ss)/n+eps);
    for(int i=threadIdx.x;i<n;i+=32) y[i]=B(float(x[i])*inv*(1.f+float(w[i])));
}
__global__ void combine(B* x,const B* b,int n,bool gate) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    float a=float(x[i]);
    x[i]=B(gate ? float(B(a*sigmoid(a)))*float(b[i]) : a+float(b[i]));
}

// One thread owns the temporal window of one channel.
__global__ void filter(B* x,B* history,const B* w,int channels,int taps,int rows,bool reset) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=channels) return;
    history+=i*(taps-1); w+=i*taps;
    if(reset) for(int j=0;j<taps-1;++j) history[j]=B(0.f);
    for(int t=0;t<rows;++t) {
        B current=x[t*channels+i];
        float a=0;
        for(int j=0;j<taps-1;++j) a+=float(history[j])*float(w[j]);
        a=float(B(a+float(current)*float(w[taps-1])));
        for(int j=1;j<taps-1;++j) history[j-1]=history[j];
        history[taps-2]=current;
        x[t*channels+i]=B(a*sigmoid(a));
    }
}

// One warp owns one value column, with contiguous key coordinates.
__global__ void update(const B* packed,const B* a,const B* b,const B* bias,const float* log_rate,
                       float* state,B* out,int heads,int keys,int values,int rows,bool reset) {
    int col=blockIdx.x,head=col/values,lane=threadIdx.x;
    state+=col*keys;
    float memory[8];
    for(int j=0;j<keys;j+=32) memory[j/32]=reset ? 0.f : state[j+lane];
    for(int t=0;t<rows;++t) {
        const B* q=packed+t*heads*(2*keys+values)+head*keys;
        const B* k=q+heads*keys;
        float v=float(packed[t*heads*(2*keys+values)+2*heads*keys+col]);
        float dt=float(a[t*heads+head])+float(bias[head]);
        float decay=expf(-expf(log_rate[head])*(dt>20 ? dt : log1pf(expf(dt))));
        float beta=float(B(sigmoid(float(b[t*heads+head]))));
        float qq=0,kk=0,pred=0;
        for(int j=0;j<keys;j+=32) {
            float u=float(q[j+lane]),z=float(k[j+lane]);
            qq+=u*u; kk+=z*z;
            memory[j/32]*=decay;
            pred+=memory[j/32]*z;
        }
        float iq=rsqrtf(sum(qq)+1e-6f),ik=rsqrtf(sum(kk)+1e-6f);
        float delta=(v-sum(pred)*ik)*beta;
        float result=0;
        for(int j=0;j<keys;j+=32) {
            float u=float(q[j+lane])*iq,z=float(k[j+lane])*ik;
            memory[j/32]+=delta*z;
            result+=memory[j/32]*u;
        }
        result=sum(result)*rsqrtf(float(keys));
        if(!lane) out[t*heads*values+col]=B(result);
    }
    for(int j=0;j<keys;j+=32) state[j+lane]=memory[j/32];
}
__global__ void gated_norm(B* x,const B* gate,const float* scale,int n,float eps) {
    x+=blockIdx.x*n;gate+=blockIdx.x*n;
    float ss=0;
    for(int i=threadIdx.x;i<n;i+=32) ss+=float(x[i])*float(x[i]);
    float inv=rsqrtf(sum(ss)/n+eps);
    for(int i=threadIdx.x;i<n;i+=32) {
        float g=float(gate[i]);
        x[i]=B(float(B(float(x[i])*inv))*scale[i]*(g*sigmoid(g)));
    }
}

__global__ void rotate(B* x,const B* scale,int heads,int width,int span,int first,
                       float theta,float eps,int stride) {
    int row=blockIdx.x/heads;
    x+=blockIdx.x*stride;
    float ss=0;
    for(int i=threadIdx.x;i<width;i+=32) ss+=float(x[i])*float(x[i]);
    float inv=rsqrtf(sum(ss)/width+eps);
    for(int i=threadIdx.x;i<width-span/2;i+=32) {
        if(i<span/2) {
            int j=i+span/2;
            float u=float(B(float(x[i])*inv*(1.f+float(scale[i]))));
            float v=float(B(float(x[j])*inv*(1.f+float(scale[j]))));
            float angle=(first+row)*powf(theta,-2.f*i/span);
            float c=float(B(cosf(angle))),s=float(B(sinf(angle)));
            x[i]=B(float(B(u*c))-float(B(v*s)));
            x[j]=B(float(B(v*c))+float(B(u*s)));
        } else {
            int j=i+span/2;
            x[j]=B(float(x[j])*inv*(1.f+float(scale[j])));
        }
    }
}

__global__ void attention(const B* q,const B* k,const B* v,B* out,int heads,int kv,int width,int first) {
    extern __shared__ float scores[];
    int t=blockIdx.x/heads,head=blockIdx.x%heads,end=first+t+1;
    q+=blockIdx.x*width*2;
    k+=head/(heads/kv)*width;v+=head/(heads/kv)*width;
    out+=blockIdx.x*width;
    for(int pos=threadIdx.x/32;pos<end;pos+=blockDim.x/32) {
        float dot=0;
        for(int i=threadIdx.x%32;i<width;i+=32) dot+=float(q[i])*float(k[pos*kv*width+i]);
        dot=sum(dot);
        if(threadIdx.x%32==0) scores[pos]=float(B(float(B(dot))*rsqrtf(float(width))));
    }
    __syncthreads();
    if(threadIdx.x<32) {
        float m=-INFINITY;
        for(int j=threadIdx.x;j<end;j+=32) m=fmaxf(m,scores[j]);
        for(int i=16;i;i>>=1) m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,i));
        float z=0;
        for(int j=threadIdx.x;j<end;j+=32) z+=(scores[j]=expf(scores[j]-m));
        z=sum(z);
        for(int j=threadIdx.x;j<end;j+=32) scores[j]=float(B(scores[j]/z));
    }
    __syncthreads();
    for(int i=threadIdx.x;i<width;i+=blockDim.x) {
        float a=0;
        for(int j=0;j<end;++j) a+=scores[j]*float(v[j*kv*width+i]);
        out[i]=B(float(B(a))*float(B(sigmoid(float(q[width+i])))));
    }
}
}
