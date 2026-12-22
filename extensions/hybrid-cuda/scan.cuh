#pragma once
#include "ops.cuh"

namespace hybrid {
// Eight physical lanes each hold four of the original 32 partial sums.
// Fold distances 16 and 8 locally, then shuffle at 4, 2 and 1 to keep
// the FP32 reduction tree used by the ordinary update and by decode.
template<int L,int Group>
__device__ float fold(float (&v)[Group]) {
    #pragma unroll
    for(int i=Group/2;i;i/=2) {
        #pragma unroll
        for(int j=0;j<i;j++) v[j]+=v[j+i];
    }
    float x=v[0];
    #pragma unroll
    for(int i=L/2;i;i/=2) x+=__shfl_xor_sync(0xffffffff,x,i);
    return x;
}
template<int K,int L,int C>
__global__ void subscan(const B* packed,const float4* prepared,
                       float* state,B* out,int heads,int width,int values,int rows,bool reset) {
    static_assert(L==8 && K%64==0);
    constexpr int N=K/L,M=32/L;
    int col=((blockIdx.x*blockDim.y+threadIdx.y)*M+threadIdx.x/L)*C;
    int head=col/values,lane=threadIdx.x%L;
    state+=col*K;
    float memory[C][N];
    #pragma unroll
    for(int c=0;c<C;++c)
        for(int j=0;j<N;++j) memory[c][j]=reset ? 0.f : state[c*K+j*L+lane];
    for(int t=0;t<rows;++t) {
        const B* row=packed+t*heads*(2*K+values);
        const B* q=row+head*K;
        const B* k=q+heads*K;
        float4 p=prepared[t*heads+head];
        alignas(16) B queries[N], keys[N];
        #pragma unroll
        for(int j=0;j<N;j+=8) {
            *reinterpret_cast<uint4*>(queries+j)=reinterpret_cast<const uint4*>(q)[j/8*L+lane];
            *reinterpret_cast<uint4*>(keys+j)=reinterpret_cast<const uint4*>(k)[j/8*L+lane];
        }
        float pred[C][M]={},delta[C],result[C][M]={};
        #pragma unroll
        for(int j=0;j<N;++j) {
            float raw=float(keys[j]);
            #pragma unroll
            for(int c=0;c<C;++c) {
                memory[c][j]*=p.z;
                pred[c][j%M]+=memory[c][j]*raw;
            }
        }
        #pragma unroll
        for(int c=0;c<C;++c) {
            float v=float(row[2*heads*K+col+c]);
            delta[c]=(v-fold<L>(pred[c])*p.y)*p.w;
        }
        #pragma unroll
        for(int j=0;j<N;++j) {
            float u=float(queries[j])*p.x,z=float(keys[j])*p.y;
            #pragma unroll
            for(int c=0;c<C;++c) {
                memory[c][j]+=delta[c]*z;
                result[c][j%M]+=memory[c][j]*u;
            }
        }
        #pragma unroll
        for(int c=0;c<C;++c) {
            float value=fold<L>(result[c])*rsqrtf(float(width));
            if(!lane) out[t*heads*values+col+c]=B(value);
        }
    }
    #pragma unroll
    for(int c=0;c<C;++c)
        for(int j=0;j<N;++j) state[c*K+j*L+lane]=memory[c][j];
}
}
