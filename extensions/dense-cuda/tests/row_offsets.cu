// Basis vectors exercise every packed channel and the original-weight fallback.
#include <muxrt/bf16_rows.cuh>
#include <stdexcept>
#include <cstdio>
using namespace muxrt::cuda::bf16_rows;

void check(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T> T* buffer(unsigned count) {
    T* p;
    check(cudaMallocManaged(&p,count*sizeof(T)));
    return p;
}

template<unsigned Lanes> void verify() {
    constexpr unsigned k=Lanes*8, rows=1024/k;
    auto packed=buffer<unsigned>(4*97);
    auto weights=buffer<B>(1024), x=buffer<B>(k*k), out=buffer<B>(1024);
    for(unsigned i=0;i<1024;++i) {
        unsigned tile=i/256, col=i%256;
        unsigned base=tile==0 ? 0x2400 : tile==1 ? 0x3800 : 0x4100;
        unsigned range=tile==2 ? 2048 : 2047;
        unsigned bits=base+col*range/255;
        weights[i]=__ushort_as_bfloat16(bits|((col%3==1)<<15));
    }
    for(unsigned i=0;i<k*k;++i) x[i]=B(float(i/k==i%k));
    encode<Lanes,true><<<1,128>>>(weights,packed,4,k);
    for(unsigned i=0;i<k;i+=4)
        product<k,rows,Lanes,4,true><<<1,128>>>(packed,weights,x+i*k,out+i*rows);
    check(cudaDeviceSynchronize());
    for(unsigned i=0;i<4;++i)
        if ((packed[384+i]==~0u)!=(i==2)) throw std::runtime_error("wrong tile classification");
    for(unsigned i=0;i<1024;++i)
        if (__bfloat16_as_ushort(weights[i])!=__bfloat16_as_ushort(out[(i%k)*rows+i/k]))
            throw std::runtime_error("projection mismatch");
    check(cudaFree(packed));
    check(cudaFree(weights));
    check(cudaFree(x));
    check(cudaFree(out));
}

int main() {
    verify<16>();
    verify<32>();
    puts("BF16 adaptive offsets passed");
}
