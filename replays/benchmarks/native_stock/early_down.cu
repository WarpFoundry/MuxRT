// Compare the in-place weights and fused activation packer against the
// independently tested out-of-place permutation of production bytes.
#include "decoder.cuh"
#include <cstdio>
namespace dense::window {
#include "pack_order.cuh"
#include "early_down.cuh"
}
using namespace dense;
namespace e=window::early;

template<class T> T* allocate(size_t count) {
    T* p;
    check(cudaMallocManaged(&p,sizeof(T)*count));
    return p;
}

void weights() {
    constexpr unsigned bytes=e::h*e::k/2, size=bytes+e::h*e::groups;
    auto src=allocate<unsigned char>(size),ref=allocate<unsigned char>(size);
    unsigned seed=17;
    for(unsigned i=0;i<size;++i) {
        seed=1664525u*seed+1013904223u;
        src[i]=seed>>24;
    }
    window::order::reverse<e::k><<<e::h*e::k/4096,256>>>(src,src+bytes,ref,e::h);
    e::nv::Weight w{src,src+bytes};
    e::arrange<<<e::h*e::groups/512,256>>>(w);
    check(cudaDeviceSynchronize());
    if(memcmp(src,ref,size)) throw std::runtime_error("wrong in-place weight");
    check(cudaFree(src));
    check(cudaFree(ref));
}

template<unsigned Width>
void activations(unsigned n) {
    unsigned bytes=n*e::k/2,size=bytes+((n+127)/128)*128*e::groups;
    auto in=allocate<B>(n*e::k*2);
    auto base=allocate<unsigned char>(size),ref=allocate<unsigned char>(size),trial=allocate<unsigned char>(size);
    unsigned seed=n;
    for(unsigned i=0;i<n*e::k*2;++i) {
        seed=1664525u*seed+1013904223u;
        in[i]=B(i%127==0 ? 0.f : (float(seed>>16)-32768.f)/8192.f);
    }
    for(float g : {304.f,49.f,186.f,156.f,175.f}) {
        check(cudaMemset(ref,0xbd,size));
        check(cudaMemset(trial,0xbd,size));
        unsigned blocks=n*(e::k/512);
        e::nv::pack<true,Width><<<blocks,512/Width>>>(in,base,base+bytes,n,e::groups,g);
        window::order::reverse<e::k><<<(n*e::k+4095)/4096,256>>>(base,base+bytes,ref,n);
        e::gated<Width><<<blocks,512/Width>>>(in,trial,n,g);
        check(cudaDeviceSynchronize());
        if(memcmp(trial,ref,size)) throw std::runtime_error("wrong gated pack or padding");
    }
    check(cudaFree(base));
    check(cudaFree(ref));
    check(cudaFree(trial));
    check(cudaFree(in));
}

int main() {
    weights();
    for(unsigned n : {1,2,3,8,15}) activations<4>(n);
    for(unsigned n : {16,17,127,128,129,320,960,2048}) activations<8>(n);
    puts("In-place weight and 65 activation cases matched");
}
