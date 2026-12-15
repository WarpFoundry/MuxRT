#include <muxrt/bf16_prefill.cuh>
#include <cstdio>
#include <cstring>
#include <stdexcept>
using namespace muxrt::cuda;
using B=__nv_bfloat16;

void check(cudaError_t rc) {
    if (rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

template<class T> T* alloc(size_t n) {
    T* p;
    check(cudaMallocManaged(&p,n*sizeof(T)));
    return p;
}

template<class F> float time_us(F launch) {
    cudaEvent_t a,b;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));
    for(int j=0;j<10;++j) check(launch());
    check(cudaEventRecord(a));
    for(int j=0;j<200;++j) check(launch());
    check(cudaEventRecord(b));
    check(cudaEventSynchronize(b));
    float ms;
    check(cudaEventElapsedTime(&ms,a,b));
    check(cudaEventDestroy(a));
    check(cudaEventDestroy(b));
    return ms*5;
}

int main() {
    constexpr unsigned K=8,D=128,N=512,H=32;
    auto pos=alloc<Position>(N);
    auto ids=alloc<uint32_t>(N/16);
    auto q=alloc<float>(N*H*D);
    auto k=alloc<B>(N*K*D);
    auto v=alloc<B>(N*K*D);
    auto a=alloc<float>(N*H*D);
    auto b=alloc<float>(N*H*D);
    for(unsigned i=0;i<N;++i) pos[i]={0,i};
    for(unsigned i=0;i<N/16;++i) ids[i]=N/16-1-i;
    for(unsigned i=0;i<N*H*D;++i) q[i]=float(B(sinf(0.021f*i)));
    for(unsigned i=0;i<N*K*D;++i) {
        k[i]=B(cosf(0.034f*i));
        v[i]=B(sinf(0.001f*i));
    }
    puts("rows,full_us,rounded_us");
    for(unsigned n:{16,33,58,65,128,135,156,192,207,256,512}) {
        auto full=time_us([&]{ return bf16_paged_prefill<D,true>(pos,ids,q,k,v,a,n,H,K); });
        auto rounded=time_us([&]{ return bf16_paged_prefill<D,true,true>(pos,ids,q,k,v,b,n,H,K); });
        if (std::memcmp(a,b,n*H*D*sizeof(float))) throw std::runtime_error("output mismatch");
        printf("%u,%.3f,%.3f\n",n,full,rounded);
    }
    for(void* p:{(void*)pos,(void*)ids,(void*)q,(void*)k,(void*)v,(void*)a,(void*)b}) check(cudaFree(p));
}
