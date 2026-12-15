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

template<int D,int H,bool C,bool R> void test() {
    constexpr unsigned K=H/4,N=1024;
    int device,sms;
    check(cudaGetDevice(&device));
    check(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device));
    auto pos=alloc<Position>(N);
    auto ids=alloc<uint32_t>(N/16);
    auto q=alloc<float>(N*H*D);
    auto k=alloc<B>(N*K*D);
    auto v=alloc<B>(N*K*D);
    auto a=alloc<float>(N*H*D);
    auto b=alloc<float>(N*H*D);
    for(unsigned i=0;i<N;++i) pos[i]={0,i};
    for(unsigned i=0;i<N/16;++i) ids[i]=N/16-1-i;
    for(unsigned i=0;i<N*H*D;++i) q[i]=R ? float(B(sinf(0.021f*i))) : sinf(0.021f*i);
    for(unsigned i=0;i<N*K*D;++i) {
        k[i]=B(cosf(0.034f*i));
        v[i]=B(sinf(0.001f*i));
    }
    for(unsigned n:{16,33,58,65,128,135,156,192,207,256,512,769,1024}) {
        auto previous=time_us([&]{ return bf16_paged_prefill<D,C,R>(pos,ids,q,k,v,a,n,H,K); });
        auto reordered=time_us([&]{ return bf16_paged_prefill<D,C,R>(pos,ids,q,k,v,b,n,H,K,nullptr,sms); });
        if (std::memcmp(a,b,n*H*D*sizeof(float))) throw std::runtime_error("output mismatch");
        printf("%d,%d,%d,%d,%u,%.3f,%.3f\n",D,H,C,R,n,previous,reordered);
    }
    for(void* p:{(void*)pos,(void*)ids,(void*)q,(void*)k,(void*)v,(void*)a,(void*)b}) check(cudaFree(p));
}
int main() {
    puts("dim,heads,correct,rounded,rows,old_us,new_us");
    test<128,32,false,false>();
    test<128,32,true,false>();
    test<128,32,true,true>();
    test<128,16,false,false>();
    test<64,32,false,false>();
}
