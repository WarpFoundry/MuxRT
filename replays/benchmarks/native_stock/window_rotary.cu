// Extract the previous coefficient and rotary kernels as prior_rotary.cuh.
#include "../../../extensions/dense-cuda/window_rotary.cuh"
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using dense::window::B;
using muxrt::cuda::Position;
namespace baseline {
using dense::window::Matrix;
using dense::window::bf;
#include "prior_rotary.cuh"
}

void check(cudaError_t e) {
    if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

template<class T> T* buffer(size_t n) {
    T* p;
    check(cudaMallocManaged(&p,n*sizeof(T)));
    return p;
}

int main() {
    constexpr unsigned count=2048;
    auto pos=buffer<Position>(count);
    auto pages=buffer<unsigned>(128);
    auto in=buffer<B>(count*6144),w=buffer<B>(256);
    auto table=buffer<float2>(count*64);
    auto x=buffer<B>(count*6144),y=buffer<B>(count*6144);
    std::mt19937 rng(101);
    std::normal_distribution<float> sample;
    for(unsigned i=0;i<count*6144;++i) in[i]=B(sample(rng));
    for(unsigned i=0;i<256;++i) w[i]=B(sample(rng));
    for(unsigned i=0;i<count;++i) pos[i]={i<1024?0u:64u,i%1024};
    std::iota(pages,pages+128,0);
    std::shuffle(pages,pages+128,rng);
    dense::window::coefficients<<<count,64>>>(pos,1e6f,table);
    auto launch=[&](bool opt,unsigned n) {
        auto out=opt ? y : x;
        auto k=out+count*4096,v=k+count*1024;
        if(opt)
            dense::window::append_rotary<<<dim3(n,10),dim3(32,4)>>>(
                in,out,w,w+128,pos,1e-6f,table,pages,k,v);
        else
            baseline::rotate<true><<<dim3(n,10),dim3(32,4)>>>(
                in,reinterpret_cast<float*>(out),nullptr,reinterpret_cast<float*>(table),
                w,w+128,pos,1e-6f,1e6f,pages,k,v);
        check(cudaGetLastError());
    };
    launch(false,count);
    launch(true,count);
    check(cudaDeviceSynchronize());
    if(memcmp(x,y,count*6144*sizeof(B))) throw std::runtime_error("rotary mismatch");
    cudaEvent_t start,end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    for(unsigned n:{16,96,156,256,313,512,768,960,1920}) {
        std::vector<float> times[2];
        for(int i=0;i<12;++i) for(int j=0;j<2;++j) {
            int mode=(i+j)%2;
            check(cudaEventRecord(start));
            for(int repeat=0;repeat<100;++repeat) launch(mode,n);
            check(cudaEventRecord(end));
            check(cudaEventSynchronize(end));
            float ms;
            check(cudaEventElapsedTime(&ms,start,end));
            if(i) times[mode].push_back(ms*10);
        }
        for(auto& t:times) std::sort(t.begin(),t.end());
        printf("%u %.4f %.4f\n",n,times[0][5],times[1][5]);
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
    for(void* p:std::initializer_list<void*>{pos,pages,in,w,table,x,y}) check(cudaFree(p));
}
