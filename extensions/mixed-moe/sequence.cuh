#pragma once
#include "projection.cuh"
#include <math_constants.h>

namespace mixed_moe {
using B = __nv_bfloat16;
__device__ inline float round_bf(float x) { return float(__float2bfloat16(x)); }
__device__ inline float sigmoid(float x) { return 1.f/(1.f+expf(-x)); }

// All callers launch one power-of-two block per group.
template<int N>
__device__ inline float block_sum(float value) {
    __shared__ float sums[N/32];
    int i=threadIdx.x;
    for(int d=16;d;d/=2) value+=__shfl_down_sync(0xffffffff,value,d);
    if (i%32==0) sums[i/32]=value;
    __syncthreads();
    if (!i) {
        float total=0;
        for(int k=0;k<N/32;++k) total+=sums[k];
        sums[0]=total;
    }
    __syncthreads();
    float result=sums[0];
    __syncthreads();
    return result;
}

__global__ void group_norm(const B* input,const float* weight,B* output,int width) {
    input+=blockIdx.y*gridDim.x*width;
    output+=blockIdx.y*gridDim.x*width;
    int start=blockIdx.x*width;
    float sum=0;
    for(int i=threadIdx.x;i<width;i+=256) {
        float v=float(input[start+i]);
        sum+=v*v;
    }
    float factor=rsqrtf(block_sum<256>(sum)/width+1.e-6f);
    for(int i=threadIdx.x;i<width;i+=256) {
        int j=start+i;
        output[j]=__float2bfloat16(float(input[j])*factor*(1.f+weight[j]));
    }
}

template<class T> __global__ void cast_bf(const float* x,T* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    out[i]=T(__float2bfloat16(x[i]));
}
__global__ void shrink_gate(const float* x,B* out,int groups) {
    int i=threadIdx.x+blockIdx.x*blockDim.x;
    float z=round_bf(x[i])/groups;
    out[i]=__float2bfloat16(z*sigmoid(z));
}
__global__ void merge_groups(const B* norm,const float* gate,B* out,int width,int groups) {
    norm+=blockIdx.y*width*groups;
    gate+=blockIdx.y*width*groups;
    out+=blockIdx.y*width;
    int i=threadIdx.x+blockIdx.x*blockDim.x;
    float sum=0;
    for(int g=0;g<groups;++g) {
        int j=g*width+i;
        sum+=round_bf(float(norm[j])*round_bf(sigmoid(round_bf(gate[j]))));
    }
    out[i]=__float2bfloat16(sum/groups);
}
__global__ void inject(B* state,const float* update,const float* weights,int width,int groups) {
    state+=blockIdx.y*width*groups;
    update+=blockIdx.y*width;
    weights+=blockIdx.y*groups;
    int i=threadIdx.x+blockIdx.x*blockDim.x;
    float s=2.f*round_bf(sigmoid(round_bf(weights[i/width])/groups));
    state[i]=__float2bfloat16(float(state[i])+round_bf(s*round_bf(update[i%width])));
}

// Sequence-local ring of 3*dilation previous vectors. Each lane owns
// the same channel in all four taps, including the slot being replaced.
template<int D>
__global__ void causal_conv(B* history,const B* weights,const B* input,B* output,int pos,int width,unsigned rows) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    for (unsigned r=0;r<rows;++r,input+=width,output+=width) {
        int slot=(pos+r)%(3*D);
        float acc=0;
        for(int t=0;t<3;++t)
            acc+=float(weights[4*i+t])*float(history[((slot+D*t)%(3*D))*width+i]);
        B v=input[i];
        history[slot*width+i]=v;
        acc=round_bf(acc+float(v)*float(weights[4*i+3]));
        output[i]=__float2bfloat16(acc*sigmoid(acc));
    }
}

// Grouped value attention: two adjacent value heads consume one Q/K head.
// State is FP32, indexed by [value head, key channel, value channel].
// Each lane owns one FP32 state column across the current causal span.
__global__ void delta_span(float* state,const B* qkv,const float* a,const float* b,
                           const B* log_rate,const B* bias,const B* scale,const float* z,B* out,unsigned rows) {
    int h=blockIdx.x,i=threadIdx.x,ch=h*128+i;
    __shared__ float q[128],k[128];
    float* col=state+h*16384+i;
    // Load and commit once per span. No other lane reads this column.
    float column[128];
    #pragma unroll
    for (int j=0;j<128;++j) column[j]=col[128*j];
    for (unsigned row=0;row<rows;++row) {
        float u=float(qkv[(h/2)*128+i]),v=float(qkv[2048+(h/2)*128+i]);
        float nq=rsqrtf(block_sum<128>(u*u)+1.e-6f);
        float nk=rsqrtf(block_sum<128>(v*v)+1.e-6f);
        q[i]=u*nq*rsqrtf(128.f);
        k[i]=v*nk;
        __syncthreads();
        float r=round_bf(a[h])+float(bias[h]);
        float decay=expf(-expf(float(log_rate[h]))*(fmaxf(r,0.f)+log1pf(expf(-fabsf(r)))));
        float predicted=0;
        #pragma unroll
        for (int j=0;j<128;++j) predicted+=k[j]*(column[j]*decay);
        float correction=(float(qkv[4096+ch])-predicted)*round_bf(sigmoid(round_bf(b[h])));
        float value=0;
        #pragma unroll
        for (int j=0;j<128;++j) {
            // Keep the original rounded correction product when unrolling.
            float next=fmaf(column[j],decay,__fmul_rn(k[j],correction));
            column[j]=next;
            value+=q[j]*next;
        }
        value=round_bf(value);
        float norm=rsqrtf(block_sum<128>(value*value)/128+1.e-6f);
        float gate=round_bf(z[ch]);
        out[ch]=__float2bfloat16(round_bf(float(scale[i])*round_bf(value*norm))*sigmoid(gate));
        qkv+=8192; a+=32; b+=32; z+=4096; out+=4096;
    }
    #pragma unroll
    for (int j=0;j<128;++j) col[128*j]=column[j];
}

#ifdef MUXRT_EXPERIMENTAL_MATRIX
#include "matrix/recurrent.cuh"
#endif

template<class T> __global__ void rotate_heads(const float* raw,const B* scale,T* result,int stride,int pos,float theta) {
    int i=threadIdx.x;
    int head=blockIdx.y*gridDim.x+blockIdx.x;
    pos+=blockIdx.y;
    const auto* x=raw+head*stride;
    float a=round_bf(x[i]);
    float norm=rsqrtf(block_sum<256>(a*a)/256+1.e-6f);
    a=round_bf(a*norm*(1.f+float(scale[i])));
    if (i<64) {
        int other=i^32;
        float b=round_bf(round_bf(x[other])*norm*(1.f+float(scale[other])));
        float angle=pos*powf(theta,-float(i%32)/32.f);
        a=round_bf(a*round_bf(cosf(angle)))+round_bf((i<32 ? -b : b)*round_bf(sinf(angle)));
    }
    result[head*256+i]=T(__float2bfloat16(a));
}

// Below the index budget every causal position is selected, including
// the unfinished compression group. Never apply this shortcut above it.
template<class T> __global__ void attention(const B* query,const float* raw,const T* keys,const T* values,
                          int length,B* out) {
    int i=threadIdx.x,head=blockIdx.x;
    // Each query sees only its own causal prefix of the appended tile.
    length+=blockIdx.y;
    query+=blockIdx.y*4096;
    raw+=blockIdx.y*8192;
    out+=blockIdx.y*4096;
    int kv=(head/8)*256+i;
    float q=float(query[head*256+i]),peak=-CUDART_INF_F,den=0,acc=0;
    // Each warp scores one position, with the same eight 32-column
    // reductions and ordered sum as block_sum<256>. Only the score
    // calculation is independent. Consume values in causal order.
    __shared__ float scores[8];
    int lane=i%32,warp=i/32;
    int t=0;
    for (;t+8<=length;t+=8) {
        float score=0;
        #pragma unroll
        for (int j=0;j<256;j+=32) {
            float part=float(query[head*256+j+lane])*float(keys[(t+warp)*512+(head/8)*256+j+lane]);
            for (int d=16;d;d/=2) part+=__shfl_down_sync(0xffffffff,part,d);
            score+=part;
        }
        if (!lane) scores[warp]=score/16.f;
        __syncthreads();
        #pragma unroll
        for (int j=0;j<8;++j) {
            float s=scores[j];
            float next=fmaxf(peak,s),a=expf(peak-next),b=expf(s-next);
            acc=acc*a+b*float(values[(t+j)*512+kv]);
            den=den*a+b;
            peak=next;
        }
        __syncthreads();
    }
    for(;t<length;t++) {
        float score=block_sum<256>(q*float(keys[t*512+kv]))/16.f;
        float next=fmaxf(peak,score),a=expf(peak-next),b=expf(score-next);
        acc=acc*a+b*float(values[t*512+kv]);
        den=den*a+b;
        peak=next;
    }
    float gate=round_bf(sigmoid(round_bf(raw[head*512+256+i])));
    out[head*256+i]=__float2bfloat16(round_bf(acc/den)*gate);
}

#ifdef MUXRT_EXPERIMENTAL_MATRIX
#include "matrix/causal.cuh"
#endif

__global__ void unpack_lookup(const uint8_t* bytes,const uint8_t* scales,float global,B* out) {
    int i=threadIdx.x+blockIdx.x*blockDim.x;
    out[i]=__float2bfloat16(e2m1(bytes[i/2]>>(4*(i%2)))*e4m3(scales[i/16])*global);
}
__global__ void lookup_gate(const B* k,const B* q,const float* v,B* gated) {
    int base=(blockIdx.y*gridDim.x+blockIdx.x)*2048;
    v+=blockIdx.y*2048;
    float sum=0;
    for(int i=threadIdx.x;i<2048;i+=256)
        sum+=round_bf(float(k[base+i])*float(q[base+i]));
    float score=block_sum<256>(sum)*rsqrtf(2048.f);
    float sign=score>0 ? 1.f : (score<0 ? -1.f : 0.f);
    float gain=round_bf(sigmoid(sign*sqrtf(fmaxf(fabsf(score),1.e-6f))));
    for(int i=threadIdx.x;i<2048;i+=256)
        gated[base+i]=__float2bfloat16(gain*round_bf(v[i]));
}
__global__ void add_lookup(B* x,const B* gated,const B* conv) {
    int i=threadIdx.x+blockIdx.x*blockDim.x;
    x[i]=__float2bfloat16(float(x[i])+round_bf(float(gated[i])+float(conv[i])));
}
} // namespace mixed_moe
