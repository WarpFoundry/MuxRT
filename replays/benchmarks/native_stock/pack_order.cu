// Compare the exact probe kernel with a host reconstruction, including
// the unused rows of a partial scale tile.
#include "decoder.cuh"
#include <cstdio>
namespace dense::window {
#include "pack_order.cuh"
}
using namespace dense;

template<unsigned K>
void verify(unsigned n) {
    constexpr unsigned groups=K/16;
    const unsigned bytes=n*K/2, size=bytes+((n+127)/128)*128*groups;
    unsigned char *src,*dst;
    check(cudaMallocManaged(&src,size));
    check(cudaMallocManaged(&dst,size));
    unsigned seed=K+n;
    for(unsigned i=0;i<size;++i) {
        seed=seed*1664525u+1013904223u;
        src[i]=seed>>24;
    }
    memset(dst,0xbd,size);
    window::order::reverse<K><<<(n*K+4095)/4096,256>>>(src,src+bytes,dst,n);
    check(cudaDeviceSynchronize());
    auto slot=[](unsigned row,unsigned g) {
        return ((row/128)*(K/64)+g/4)*512+16*(row%32)+4*((row%128)/32)+g%4;
    };
    for(unsigned r=0;r<((n+127)/128)*128;++r) {
        for(unsigned g=0;g<groups;++g) {
            unsigned from=groups-g-1;
            if(r<n && memcmp(dst+(r*groups+g)*8,src+(r*groups+from)*8,8))
                throw std::runtime_error("wrong code group");
            if(dst[bytes+slot(r,g)]!=(r<n ? src[bytes+slot(r,from)] : 0xbd))
                throw std::runtime_error("wrong scale or overwritten padding");
        }
    }
    check(cudaFree(src));
    check(cudaFree(dst));
}

int main() {
    for(unsigned n : {1,2,3,17,127,128,129,320,960,2048,2560}) {
        verify<4096>(n);
        verify<9728>(n);
    }
    puts("22 group reversals matched including padded scales");
}
