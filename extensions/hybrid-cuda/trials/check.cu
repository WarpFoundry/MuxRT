#include "block.cuh"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>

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
using namespace hybrid::chunk;

void bounds() {
    static_assert(aligned_device(12,0,true));
    static_assert(!aligned_device(12,0,false) && !aligned_device(12,1,true));
    static_assert(!aligned_device(8,0,true) && !aligned_device(9,0,true));
    for(int limit=1;limit<=512;++limit) {
        for(int taps:{4,17,32}) {
            bool available=false;
            for(int n=1;n<=limit;++n)
                available|=padded_rows(n,taps,limit,128,128,544,16)!=0;
            if(alignment(limit,taps,128,128,544,16)!=(available?16u:1u) ||
               alignment(limit,taps,128,128,512,16)!=1 ||
               alignment(limit,taps,64,128,1024,16)!=1 ||
               alignment(limit,taps,128,64,1024,16)!=1)
                throw std::runtime_error("invalid scheduler alignment");
        }
    }
    for(int n=1;n<=512;++n) {
        int rounded=(n+15)/16*16;
        for(int grant:{1,std::min(15,n),n}) {
            bool blocked=n>=16;
#ifndef MUXRT_TRIAL_PREFILL
            blocked=blocked && n%16==0;
#endif
            if(grant_rows(n,grant,4,512,128,128,1024,16)!=(blocked?(grant+15)/16*16:0) ||
               grant_rows(n,grant,4,512,64,128,1024,16))
                throw std::runtime_error("grant changed window plan");
        }
        if(padded_rows(n,4,512,128,128,1024,16)!=(n>=16?rounded:0) ||
           padded_rows(n,4,rounded-1,128,128,1024,16) ||
           padded_rows(n,4,512,64,128,1024,16) ||
           padded_rows(n,4,512,128,64,1024,16) ||
           padded_rows(n,4,512,128,128,512,16))
            throw std::runtime_error("invalid scratch or fallback selection");
    }
}
void split(int heads,int n) {
    constexpr int width=128;
    int cols=width*heads;
    Buffer<B> input(n*cols*3),whole(n*cols),part(n*cols);
    Buffer<float4> controls(n*heads);
    Buffer<float> a(cols*width),b(cols*width);
    std::mt19937 rng(1117+n);
    auto launch=[&](int offset,int count,B* output,float* state) {
        int tiles=(count+15)/16*heads;
        Buffer<B> vectors(tiles*48*width),records(tiles*record_size);
        auto src=input.p+offset*cols*3;
        build<width><<<tiles,256>>>(src,controls.p+offset*heads,vectors.p,records.p,heads,width,count);
        run<width><<<cols/16,32>>>(src,vectors.p,records.p,state,output+offset*cols,
                                   heads,width,count,offset==0);
        check(cudaDeviceSynchronize());
        vectors.verify();
        records.verify();
    };
    for(size_t i=0;i<input.size;++i) input.p[i]=B((int(rng()%4096)-2048)/2048.f);
    for(int i=0;i<n*heads;++i)
        controls.p[i]=make_float4(.03f,.13f,-float(rng()%256)/512.f,float(B((rng()%255)/256.f)));
    launch(0,n,whole.p,a.p);
    launch(0,16,part.p,b.p);
    launch(16,n-16,part.p,b.p);
    whole.match(part);
    a.match(b);
    // Split every tile and the last short suffix. Poison the persistent
    // state so reset handling cannot rely on a cleared slot.
    if(n>49) return;
    for(int cap:{1,7,15}) {
        std::memset(b.p,0xff,b.size*sizeof(float));
        std::memset(part.p,0xff,part.size*sizeof(B));
        Buffer<B> vectors(heads*48*width),records(heads*record_size);
        for(int start=0;start<n;start+=16) {
            const int rows=std::min(16,n-start);
            auto src=input.p+start*cols*3;
            for(int skip=0;skip<rows;skip+=cap) {
                int count=std::min(rows,skip+cap);
                Buffer<B> current((count-skip)*cols);
                build<width><<<heads,256>>>(src,controls.p+start*heads,vectors.p,records.p,heads,width,count);
                run<width,true><<<cols/16,32>>>(src,vectors.p,records.p,b.p,current.p,
                                                 heads,width,count,start==0,skip,count==rows);
                check(cudaDeviceSynchronize());
                current.verify();
                std::memcpy(part.p+(start+skip)*cols,current.p,current.size*sizeof(B));
            }
        }
        vectors.verify();
        records.verify();
        whole.match(part);
        a.match(b);
    }
}
}
int main() try {
    bounds();
    for(int heads:{1,3,16})
        for(int n:{32,33,47,48,49,127,128,255,511,512}) split(heads,n);
    puts("512 capacity checks, 30 split/resume cases and 45 partial scans passed");
} catch(const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
