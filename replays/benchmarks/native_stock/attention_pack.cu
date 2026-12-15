// CUDA graph microbenchmark for separate and fused output packing.
#include "decoder.cuh"
#include <cstdio>

using namespace dense;

template<class T> T* managed(size_t n) {
    T* p;
    check(cudaMallocManaged(&p,n*sizeof(T)));
    return p;
}

template<unsigned Parts>
void measure(unsigned n) {
    constexpr unsigned heads=32,channels=4096;
    const unsigned count=n*channels, bytes=count/2+128*channels/16;
    auto pos=managed<muxrt::cuda::Position>(n);
    auto parts=managed<float>(n*muxrt::cuda::split_elements(8));
    auto attention=managed<B>(count);
    auto codes=managed<unsigned char>(bytes);
    for(unsigned i=0;i<n*heads*8*132;++i) parts[i]=sinf(i*.17f)*4;
    cudaEvent_t start,finish;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&finish));
    DecodeGraph graphs[2];
    for(unsigned end : {31,255,511,1023}) {
        pos[0]={0,end};
        if(n==2) pos[1]={0,1023-end};
        for(int pass=-1;pass<11;++pass) for(int i=0;i<2;++i) {
            const int fused=i^(pass&1);
            check(cudaEventRecord(start));
            for(int rep=0;rep<10;++rep) graphs[fused].run([&]{
                for(int j=0;j<100;++j) {
                    if(fused) {
                        muxrt::cuda::bf16_detail::merge<Parts><<<dim3(heads,n),32>>>(
                            pos,parts,codes,window::AttentionPack{47.f});
                    } else {
                        muxrt::cuda::bf16_detail::merge<Parts><<<dim3(heads,n),128>>>(
                            pos,parts,attention,muxrt::cuda::bf16_detail::ScalarStore{});
                        muxrt::cuda::nvfp4::pack<false><<<count/512,128>>>(
                            attention,codes,codes+count/2,n,channels/16,47.f);
                    }
                }
            });
            check(cudaEventRecord(finish));
            check(cudaEventSynchronize(finish));
            // Milliseconds per 1000 operations equal microseconds per operation.
            float us;
            check(cudaEventElapsedTime(&us,start,finish));
            if(pass>=0) printf("%u %u %d %.5f\n",n,end,fused,us);
        }
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(finish));
    for(void* p:std::vector<void*>{pos,parts,attention,codes}) check(cudaFree(p));
}

int main() {
    measure<8>(1);
    measure<4>(2);
}
