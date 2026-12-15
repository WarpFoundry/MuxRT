// Compare packed prefill against the independent four-stripe decode path.
#include "direct_rotary.cuh"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>

using namespace dense::window;
using muxrt::cuda::Position;

void check(cudaError_t e) {
    if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

template<class T> T* buffer(size_t n) {
    T* p;
    check(cudaMallocManaged(&p,n*sizeof(T)));
    return p;
}

int main() {
    constexpr unsigned n=2048;
    auto pos=buffer<Position>(n);
    auto pages=buffer<unsigned>(128);
    auto in=buffer<B>(n*6144),w=buffer<B>(256);
    auto table=buffer<float2>(1024*64);
    auto cached=buffer<float>(n*6144);
    auto out=buffer<B>(n*6144);
    auto ref=buffer<float>(n*6144);
    std::mt19937 rng(101);
    std::normal_distribution<float> sample;
    for(unsigned i=0;i<n*6144;++i) in[i]=B(sample(rng));
    for(unsigned i=0;i<256;++i) w[i]=B(sample(rng));
    for(unsigned i=0;i<n;++i) pos[i]={i<1024?0u:64u,(i*137+29)%1024};
    std::iota(pages,pages+128,0);
    std::shuffle(pages,pages+128,rng);
    constexpr float theta=1e6f,eps=1e-6f;
    coefficients<<<1024,64>>>(theta,table);
    auto k=out+n*4096,v=k+n*1024;
    rotate_decode<<<dim3(n,10),dim3(32,4)>>>(in,cached,cached+n*4096,cached+n*5120,w,w+128,pos,eps,table);
    direct_decode<<<dim3(n,10),dim3(32,4)>>>(in,ref,ref+n*4096,ref+n*5120,w,w+128,pos,eps,theta);
    append_rotary<<<dim3(n,10),dim3(32,4)>>>(in,out,w,w+128,pos,eps,table,pages,k,v);
    check(cudaDeviceSynchronize());
    if (memcmp(ref,cached,n*6144*sizeof(float))) throw std::runtime_error("decode table mismatch");
    auto compare=[](B actual,float expected) {
        if(__bfloat16_as_ushort(actual)!=__bfloat16_as_ushort(B(expected)))
            throw std::runtime_error("rotary output differs");
    };
    for(unsigned i=0;i<n*4096;++i) compare(out[i],ref[i]);
    for(unsigned i=0;i<n;++i) {
        const unsigned slot=(pages[pos[i].table+pos[i].index/16]*16+pos[i].index%16)*1024;
        for(unsigned j=0;j<1024;++j) {
            compare(k[slot+j],ref[n*4096+i*1024+j]);
            compare(v[slot+j],ref[n*5120+i*1024+j]);
        }
    }
    for(void* p:std::initializer_list<void*>{pos,pages,in,w,table,out,ref,cached}) check(cudaFree(p));
    puts("Packed rotary Q, K and V matched decode on 128 shuffled pages");
}
