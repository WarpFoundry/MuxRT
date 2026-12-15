// The test build places the candidate beside the unmodified kernel.
#include "decoder.cuh"
#include <cstdio>
namespace dense::window {
#include "candidate.cuh"
}
using namespace dense;

template<class T> T* allocate(size_t n) {
    T* p;
    check(cudaMallocManaged(&p,n*sizeof(T)));
    return p;
}

template<bool Add, bool Pack, bool Post>
void compare(unsigned n) {
    const unsigned h=2560, count=h*n;
    const unsigned bytes=Pack ? count/2+((n+127)/128)*128*h/16 : count*sizeof(B);
    auto x=allocate<float>(count), saved=allocate<float>(count);
    auto w=allocate<B>(h), add=allocate<B>(count);
    auto a=allocate<B>(bytes/2), b=allocate<B>(bytes/2);
    for (unsigned i=0;i<h;++i) w[i]=B(i%64<16 ? 0.f : 0.75f+sinf(i*0.13f));
    for (unsigned i=0;i<count;++i) add[i]=B(cosf(i*0.037f));
    for (float scale : {0.25f,1.f,47.f,256.f}) {
        for (unsigned i=0;i<count;++i)
            saved[i]=x[i]=sinf(i*0.000017f+i%71)*float(i%31-15.f)*scale;
        memset(a,0xbd,bytes);
        memset(b,0xbd,bytes);
        window::grouped_rms<Add,Pack,Post><<<n,512>>>(saved,w,a,1.e-6f,add,scale);
        window::candidate_rms<Add,Pack,Post><<<n,320>>>(x,w,b,1.e-6f,add,scale);
        check(cudaDeviceSynchronize());
        if (memcmp(a,b,bytes) || memcmp(x,saved,count*sizeof(float)))
            throw std::runtime_error("normalization output or residual changed");
    }
    for (void* p : std::vector<void*>{x,saved,w,add,a,b}) check(cudaFree(p));
}

int main() {
    for (unsigned n : {1,2,3,17,127,128,129,320,960,2048}) {
        compare<false,false,false>(n);
        compare<true,false,false>(n);
        compare<true,false,true>(n);
        compare<false,true,false>(n);
        compare<true,true,false>(n);
    }
    puts("200 ten-warp normalization cases matched");
}
