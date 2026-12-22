// Compare the same chunk recurrence before and after the layout changes.
// Include paths supply the original and candidate headers in separate namespaces.
#include "ops.cuh"
#define chunk initial
#include "initial.cuh"
#undef chunk
#include "chunk.cuh"
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <random>

namespace {
using hybrid::B;
void check(cudaError_t status) {
    if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
template<class T> struct Buffer {
    T* p;
    size_t size;
    explicit Buffer(size_t n):size(n) {
        check(cudaMallocManaged(&p,(n+16)*sizeof(T)));
        std::memset(p,0,(n+16)*sizeof(T));
        std::memset(p+n,0xa5,16*sizeof(T));
    }
    Buffer(const Buffer&)=delete;
    ~Buffer() { cudaFree(p); }
    void verify() const {
        const auto* end=reinterpret_cast<const unsigned char*>(p+size);
        for(size_t i=0;i<16*sizeof(T);++i)
            if(end[i]!=0xa5) throw std::runtime_error("write past allocation");
    }
    void match(const Buffer& other) const {
        verify();
        other.verify();
        if(size!=other.size || std::memcmp(p,other.p,size*sizeof(T)))
            throw std::runtime_error("recurrence changed");
    }
};

void compare(int heads,int n) {
    constexpr int width=128;
    const int tiles=(n+15)/16*heads, cols=heads*width;
    Buffer<B> input(n*cols*3),a(n*cols),b(n*cols);
    Buffer<float> original(cols*width),packed(cols*width);
    Buffer<float4> control(n*heads);
    Buffer<B> qkv(tiles*48*width),op(tiles*512),records(tiles*544);
    if(records.size>size_t(n)*64*heads) throw std::runtime_error("scratch bound exceeded");
    std::mt19937 rng(1117+n);
    for(bool reset:{true,false}) {
        for(size_t i=0;i<input.size;++i) input.p[i]=B((int(rng()%4096)-2048)/2048.f);
        for(int i=0;i<n*heads;++i)
            control.p[i]=make_float4(.03f,.13f,-float(rng()%256)/512.f,float(B((rng()%255)/256.f)));
        hybrid::initial::build<width><<<tiles,256>>>(input.p,control.p,qkv.p,op.p,heads,width,n);
        hybrid::initial::run<width><<<cols/16,32>>>(input.p,control.p,qkv.p,op.p,original.p,a.p,heads,width,n,reset);
        check(cudaDeviceSynchronize());
        qkv.verify();
        op.verify();
        hybrid::chunk::build<width><<<tiles,256>>>(input.p,control.p,qkv.p,records.p,heads,width,n);
        hybrid::chunk::run<width><<<cols/16,32>>>(input.p,control.p,qkv.p,records.p,packed.p,b.p,heads,width,n,reset);
        check(cudaDeviceSynchronize());
        records.verify();
        qkv.verify();
        a.match(b);
        original.match(packed);
    }
}
}
int main() try {
    for(int h:{1,3,16})
        for(int n:{16,17,18,23,31,32,33,127,128,255,511,512}) compare(h,n);
    puts("36 layouts matched BF16 output and FP32 state on reset and resume");
} catch(const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
