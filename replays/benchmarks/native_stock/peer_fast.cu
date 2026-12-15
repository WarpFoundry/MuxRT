// Compare the dual-row kernels with the serial BF16 projections before timing.
#include <muxrt/bf16_vector.cuh>
#include <muxrt/bf16_pair.cuh>
#include <muxrt/bf16_gemm.cuh>
#include <cstdio>
#include <vector>
#include <cstring>
using B=__nv_bfloat16;
#include "peer_vector.cuh"
#ifdef TEST_NATIVE_DUAL
#include <muxrt/bf16_dual.cuh>
#else
#include "peer_down.cuh"
#include "peer_gate.cuh"
#endif
namespace pair=muxrt::cuda::bf16_pair;
using Gemm=muxrt::cuda::Bf16Gemm;

void check(cudaError_t s) {
    if(s!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));
}
template<class T> T* allocate(size_t n) {
    T* p;
    check(cudaMalloc(&p,sizeof(T)*n));
    return p;
}

template<class F>
void time_us(const char* name,F launch) {
    cudaEvent_t start,end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    for(int i=0;i<8;++i) launch();
    check(cudaEventRecord(start));
    for(int i=0;i<100;++i) launch();
    check(cudaEventRecord(end));
    check(cudaEventSynchronize(end));
    float ms;
    check(cudaEventElapsedTime(&ms,start,end));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
    std::printf("%s %.3f us\n",name,ms*10);
}

template<unsigned K,unsigned Rows>
void verify(Gemm& gemm) {
    auto w=allocate<B>(K*Rows),x=allocate<B>(2*K),y=allocate<B>(2*Rows),ref=allocate<B>(2*Rows);
    auto cache=allocate<unsigned>(pair::bytes(Rows,K)/4);
    unsigned state=Rows+K;
    auto sample=[&]() {
        state=1664525u*state+1013904223u;
        return float(state>>8)*0x1p-23f-1.f;
    };
    std::vector<B> weights(K*Rows),input(2*K),a(2*Rows),b(2*Rows);
    for(unsigned i=0;i<K*Rows;++i) weights[i]=B(sample()*(i%3001 ? 0.12f : 1.f));
    check(cudaMemcpy(w,weights.data(),K*Rows*sizeof(B),cudaMemcpyHostToDevice));
    if constexpr(Rows==19456)
        pair::encode<<<Rows*K/1024,128>>>(w,cache,Rows*K/256,K);
    auto serial=[&](){
        for(unsigned j=0;j<2;++j) {
            if constexpr(K==9728) gemm.product(w,x+j*K,ref+j*Rows,Rows,K,1);
            else pair::vector_product<K,Rows><<<Rows/64,128>>>(cache,w,x+j*K,ref+j*Rows);
        }
    };
    auto dual=[&](){
#ifdef TEST_NATIVE_DUAL
        namespace dual=muxrt::cuda::bf16_dual;
        if constexpr(K==9728) dual::product<K,32><<<Rows/4,128>>>(w,x,y,Rows);
        else dual::cached_product<K,Rows><<<Rows/64,128>>>(cache,w,x,y);
#else
        if constexpr(K==9728) peer_down<K><<<Rows,32>>>(w,x,y,Rows);
        else peer_gate<K,Rows><<<Rows/64,128>>>(cache,w,x,y);
#endif
    };
    for(unsigned trial=0;trial<128;++trial) {
        for(auto& v:input) v=B(sample()*(trial+1));
        check(cudaMemcpy(x,input.data(),2*K*sizeof(B),cudaMemcpyHostToDevice));
        serial();
        dual();
        check(cudaMemcpy(a.data(),ref,2*Rows*sizeof(B),cudaMemcpyDeviceToHost));
        check(cudaMemcpy(b.data(),y,2*Rows*sizeof(B),cudaMemcpyDeviceToHost));
        if(std::memcmp(a.data(),b.data(),2*Rows*sizeof(B)))
            throw std::runtime_error("paired result changed");
    }
    std::printf("K=%u rows=%u matched=%u\n",K,Rows,256*Rows);
    auto production=[&](){
        if constexpr(K==9728) gemm.product(w,x,y,Rows,K,2);
        else pair::product<K,Rows><<<Rows/64,128>>>(cache,w,x,y);
    };
    auto shared=[&](){
        if constexpr(K==9728) serial();
        else peer_vector<K><<<Rows/2,32>>>(w,x,y,Rows);
    };
    time_us("release",production);
    time_us("shared",shared);
    time_us("dual",dual);
    check(cudaFree(w));
    check(cudaFree(x));
    check(cudaFree(y));
    check(cudaFree(ref));
    check(cudaFree(cache));
}

int main() {
    auto workspace=allocate<char>(Gemm::workspace_bytes);
    {
        Gemm gemm;
        gemm.prepare(workspace,true);
        verify<9728,2560>(gemm);
        verify<2560,19456>(gemm);
    }
    check(cudaFree(workspace));
}
