#include <muxrt/bf16_vector.cuh>
#include <muxrt/bf16_pair.cuh>
#include <muxrt/bf16_gemm.cuh>
#include <cstdio>
using B=__nv_bfloat16;
#include "peer_vector.cuh"

void check(cudaError_t s) {
    if(s!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));
}

template<class T> T* allocate(size_t n) {
    T* p;
    check(cudaMallocManaged(&p,n*sizeof(T)));
    return p;
}

template<unsigned K,unsigned Rows>
void verify(muxrt::cuda::Bf16Gemm& gemm) {
    namespace pair=muxrt::cuda::bf16_pair;
    auto w=allocate<B>(K*Rows),x=allocate<B>(2*K),actual=allocate<B>(2*Rows),expected=allocate<B>(2*Rows);
    auto packed=allocate<unsigned>(pair::bytes(Rows,K)/4);
    unsigned state=Rows+K;
    auto draw=[&]() {
        state=1664525u*state+1013904223u;
        return float(state>>8)*0x1p-23f-1.f;
    };
    for(unsigned i=0;i<K*Rows;++i) w[i]=B(draw()*(i%3001 ? 0.12f : 1.f));
    if constexpr(Rows==19456) {
        pair::encode<<<Rows*K/1024,128>>>(w,packed,Rows*K/256,K);
        check(cudaDeviceSynchronize());
    }
    unsigned changed=0;
    for(unsigned trial=0;trial<8;++trial) {
        for(unsigned i=0;i<2*K;++i) x[i]=B(draw()*(trial+1));
        for(unsigned j=0;j<2;++j) {
            if constexpr(K==9728) gemm.product(w,x+j*K,expected+j*Rows,Rows,K,1);
            else if constexpr(Rows==19456)
                pair::vector_product<K,Rows><<<Rows/64,128>>>(packed,w,x+j*K,expected+j*Rows);
            else muxrt::cuda::bf16_vector_product<K><<<Rows/2,32>>>(w,x+j*K,expected+j*Rows);
        }
        peer_vector<K><<<Rows/2,32>>>(w,x,actual,Rows);
        check(cudaDeviceSynchronize());
        for(unsigned i=0;i<2*Rows;++i) changed+=memcmp(actual+i,expected+i,sizeof(B))!=0;
    }
    std::printf("K=%u rows=%u changed=%u total=%u\n",K,Rows,changed,16*Rows);
    if(K!=9728 && changed) throw std::runtime_error("paired projection differs");
    for(void* p : {static_cast<void*>(w),static_cast<void*>(x),static_cast<void*>(actual),
                   static_cast<void*>(expected),static_cast<void*>(packed)}) check(cudaFree(p));
}

int main() {
    using muxrt::cuda::Bf16Gemm;
    void* workspace;
    check(cudaMalloc(&workspace,Bf16Gemm::workspace_bytes));
    {
        Bf16Gemm gemm;
        gemm.prepare(workspace,true);
        verify<2560,6144>(gemm);
        verify<4096,2560>(gemm);
        verify<2560,19456>(gemm);
        verify<9728,2560>(gemm);
    }
    check(cudaFree(workspace));
}
