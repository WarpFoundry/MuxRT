// Compare fixed graph results against a separate pageable copy.
#include <muxrt/cuda_graph.cuh>
#include <cassert>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

__global__ void advance(unsigned long long* state, const unsigned* increment) {
    state[threadIdx.x] += increment ? *increment : 1;
}

int main() {
    using namespace muxrt::cuda;
    using Clock = std::chrono::steady_clock;
    unsigned long long* dev;
    if (cudaMalloc(&dev,32)!=cudaSuccess) return 1;
    unsigned* input;
    if (cudaMalloc(&input,sizeof(unsigned))!=cudaSuccess) return 1;
    for (bool upload : {false,true})
    for (unsigned width : {1,2,4}) {
        if (cudaMemsetAsync(dev,0,32,cudaStreamPerThread)!=cudaSuccess) return 1;
        CapturedGraph plain, bound;
        unsigned long long host[2][4]={}, expected=0;
        unsigned captures=0;
        auto launch = [&] {
            ++captures;
            advance<<<1,width,0,cudaStreamPerThread>>>(dev,upload ? input : nullptr);
        };
        std::vector<long long> times[2];
        for (unsigned i=0;i<11000;++i) {
            for (unsigned j=0;j<2;++j) {
                const bool capture=(i+j)%2;
                auto dst=host[i%2];
                const unsigned delta=upload ? 1+i%7 : 1;
                auto start=Clock::now();
                if (capture) bound.run_to_host(launch,dev,dst,width*sizeof(*dev),
                    upload ? GraphInput{input,&delta,sizeof(delta)} : GraphInput{});
                else {
                    if (upload && cudaMemcpy(input,&delta,sizeof(delta),cudaMemcpyHostToDevice)!=cudaSuccess)
                        return 1;
                    plain.run(launch);
                    if (cudaMemcpy(dst,dev,width*sizeof(*dev),cudaMemcpyDeviceToHost)!=cudaSuccess)
                        return 1;
                }
                auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
                expected+=delta;
                for (unsigned k=0;k<width;++k) if (dst[k]!=expected) return 1;
                if (i>=1000) times[capture].push_back(ns);
            }
        }
        assert(captures==2);
        for (auto& t : times) {
            std::sort(t.begin(),t.end());
            std::printf("%u %u %s %lld %lld\n",unsigned(upload),width,&t==times?"plain":"bound",t[5000],t[9500]);
        }
    }
    if (cudaFree(input)!=cudaSuccess) return 1;
    return cudaFree(dev)!=cudaSuccess;
}
