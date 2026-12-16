// Compare cached row products with independent CPU reductions, including raw tiles.
#include <muxrt/bf16_rows.cuh>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <random>
#include <type_traits>

using B=__nv_bfloat16;
namespace rows=muxrt::cuda::bf16_rows;

void check(cudaError_t result) {
    if (result!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

template<class T> T* allocate(size_t n) {
    T* ptr;
    check(cudaMallocManaged(&ptr,n*sizeof(T)));
    return ptr;
}

template<unsigned K,unsigned N,unsigned Lanes>
void verify() {
    constexpr unsigned count=N*K/256;
    auto w=allocate<B>(N*K),x=allocate<B>(4*K),y=allocate<B>(4*N),solo=allocate<B>(4*N);
    auto cache=allocate<unsigned>(count*97);
    std::mt19937 rng(148);
    for(unsigned i=0;i<N*K;++i) {
        unsigned short bits=0x3600+(rng()%2048)+(rng()%2)*32768;
        std::memcpy(w+i,&bits,2);
    }
    for(unsigned i=0;i<4*K;++i) x[i]=B(std::sin(i*0.7f));
    for(unsigned r=0;r<N;r+=11) {
        w[r*K+3]=B(0.f);
        w[(r+1)*K-1]=B(-1.f);
    }
    rows::encode<Lanes><<<count/4,128>>>(w,cache,count,K);
    for(unsigned r=0;r<4;++r)
        rows::product<K,N,Lanes><<<N*Lanes/128,128>>>(cache,w,x+r*K,solo+r*N);
    auto compare=[&](auto inputs) {
        constexpr unsigned width=decltype(inputs)::value;
        constexpr unsigned threads=K==9728 && width==4 ? 32 : 128;
        rows::product<K,N,Lanes,width><<<N*Lanes/threads,threads>>>(cache,w,x,y);
        check(cudaDeviceSynchronize());
        if (std::memcmp(solo,y,width*N*sizeof(B)))
            throw std::runtime_error("batched reduction differs from solo");
    };
    compare(std::integral_constant<unsigned,2>{});
    compare(std::integral_constant<unsigned,3>{});
    compare(std::integral_constant<unsigned,4>{});
    unsigned raw=0;
    for(unsigned i=0;i<count;++i) raw+=cache[count*96+i];
    if (!raw || raw>=count) throw std::runtime_error("missing tile category");
    for(unsigned r=0;r<4*N;++r) {
        float sum[Lanes]={};
        for(unsigned i=0;i<K;++i)
            sum[i%Lanes]=std::fma(float(w[(r%N)*K+i]),float(x[(r/N)*K+i]),sum[i%Lanes]);
        for(unsigned step=Lanes/2;step;step/=2)
            for(unsigned j=0;j<step;++j) sum[j]+=sum[j+step];
        B expected=B(sum[0]);
        if (std::memcmp(y+r,&expected,sizeof(B)))
            throw std::runtime_error("different row reduction");
    }
    std::printf("%u x %u lanes=%u raw=%u/%u\n",N,K,Lanes,raw,count);
    check(cudaFree(cache));
    for(auto ptr:{w,x,y,solo}) check(cudaFree(ptr));
}

int main() {
    verify<1024,4096,16>();
    verify<1024,6144,16>();
    verify<2048,1024,16>();
    verify<3072,1024,32>();
    verify<2560,6144,16>();
    verify<4096,2560,16>();
    verify<9728,2560,32>();
}
