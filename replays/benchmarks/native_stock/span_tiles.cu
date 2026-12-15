// Build with the baseline bf16_span.cuh on a separate include path as prior.cuh.
#include <muxrt/bf16_span.cuh>
#define span128 prior_span128
#define bf16_span_prefill prior_prefill
#define bf16_turn prior_turn
#include "prior.cuh"
#undef bf16_turn
#undef bf16_span_prefill
#undef span128
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using namespace muxrt::cuda;
using B = __nv_bfloat16;
void check(cudaError_t status) {
    if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
template<class T> T* buffer(size_t n) {
    T* data;
    check(cudaMallocManaged(&data,n*sizeof(T)));
    return data;
}

int main(int argc,char** argv) {
    constexpr unsigned stride=32*128, kv=8*128, tokens=2048;
    auto pos=buffer<Position>(tokens);
    auto ids=buffer<unsigned>(128);
    auto q=buffer<B>(tokens*stride),k=buffer<B>(tokens*kv),v=buffer<B>(tokens*kv);
    auto old=buffer<B>(tokens*stride),candidate=buffer<B>(tokens*stride);
    std::mt19937 rng(314);
    std::normal_distribution<float> sample;
    for(unsigned i=0;i<tokens*stride;++i) q[i]=B(sample(rng));
    for(unsigned i=0;i<tokens*kv;++i) {
        k[i]=B(sample(rng));
        v[i]=B(sample(rng));
    }
    std::iota(ids,ids+128,0);
    std::shuffle(ids,ids+128,rng);
    cudaEvent_t start,stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    auto verify=[&](unsigned a,unsigned b,unsigned offset,bool timed) {
        for(unsigned i=0;i<a+b;++i)
            pos[i]=i<a ? Position{0,offset+i} : Position{64,offset+i-a};
        auto launch=[&](bool newer) {
            auto fn=newer ? bf16_span_prefill<B,B> : prior_prefill<B,B>;
            check(fn(pos,ids,q,k,v,newer ? candidate : old,a+b,32,8,nullptr,b ? a : 0));
        };
        launch(false);
        launch(true);
        check(cudaDeviceSynchronize());
        if(std::memcmp(old,candidate,(a+b)*stride*sizeof(B)))
            throw std::runtime_error("span attention changed a BF16 result");
        if(!timed) return;
        // Warm both kernels after host verification migrates managed pages.
        for(int repeat=0;repeat<256;++repeat) { launch(false); launch(true); }
        check(cudaDeviceSynchronize());
        std::vector<float> elapsed[2];
        for(int i=0;i<12;++i) for(int j=0;j<2;++j) {
            const int mode=(i+j)%2;
            check(cudaEventRecord(start));
            for(int repeat=0;repeat<36;++repeat) launch(mode);
            check(cudaEventRecord(stop));
            check(cudaEventSynchronize(stop));
            float ms;
            check(cudaEventElapsedTime(&ms,start,stop));
            if(i) elapsed[mode].push_back(ms);
        }
        for(auto& times:elapsed) std::sort(times.begin(),times.end());
        printf("%u %u %u %.6f %.6f\n",a,b,offset,elapsed[0][5],elapsed[1][5]);
    };
    for(unsigned i=0;i<1024;++i) verify(1,0,i,false);
    for(unsigned i=0;i<128;++i) verify(33,48,i,false);
    // Cross both scheduling cutoffs with uneven turns and shuffled KV
    // pages. Keep the old timing grid for the trimmed-span replay.
    if (argc==2 && !strcmp(argv[1],"--schedule")) {
        for(unsigned n=224;n<=257;++n) verify(n,0,3,false);
        for(unsigned n=721;n<=769;++n) {
            verify(31,n-31,5,false);
            verify(n-31,31,5,false);
        }
        for(unsigned n:{240,241,256,511,512,513,768,960}) verify(n,0,0,true);
        verify(16,960,0,true);
        verify(960,16,0,true);
        verify(375,384,0,true);
        verify(384,384,256,true);
    }
    verify(156,157,0,true);
    verify(65,81,0,true);
    verify(207,192,0,true);
    verify(128,128,0,true);
    verify(1,95,0,true);
    verify(511,513,0,true);
    verify(960,960,0,true);
    verify(64,80,255,true);
    verify(255,256,513,true);
    verify(128,122,768,true);
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    for(void* p:std::vector<void*>{q,k,v,pos,ids,old,candidate}) check(cudaFree(p));
}
