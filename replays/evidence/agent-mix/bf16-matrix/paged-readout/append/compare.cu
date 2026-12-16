// Compare separate and inline KV append, excluding graph setup.
#include <muxrt/paged_attention.cuh>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstring>
#include <stdexcept>

using namespace muxrt::cuda;

void check(cudaError_t code) {
    if (code!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

template<class Launch>
float measure(Launch launch) {
    cudaEvent_t a,b;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    const auto stream=cudaStreamPerThread;
    check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    for (int i=0;i<16;++i) launch();
    check(cudaStreamEndCapture(stream,&graph));
    check(cudaGraphInstantiate(&exec,graph,0));
    check(cudaGraphLaunch(exec,stream));
    check(cudaEventRecord(a,stream));
    for (int i=0;i<32;++i) check(cudaGraphLaunch(exec,stream));
    check(cudaEventRecord(b,stream));
    check(cudaEventSynchronize(b));
    float ms;
    check(cudaEventElapsedTime(&ms,a,b));
    check(cudaEventDestroy(a));
    check(cudaEventDestroy(b));
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    return ms*1000/512;
}

template<class T>
T* buffer(size_t count) {
    T* ptr;
    check(cudaMallocManaged(&ptr,count*sizeof(T)));
    std::memset(ptr,0,count*sizeof(T));
    return ptr;
}

template<int D,class Cache>
void profile(unsigned heads,unsigned kv) {
    auto pos=buffer<Position>(4);
    auto pages=buffer<unsigned>(256);
    auto q=buffer<float>(4*heads*D),out=buffer<float>(4*heads*D);
    auto k=buffer<float>(4*kv*D),v=buffer<float>(4*kv*D);
    auto keys=buffer<Cache>(4096*kv*D),values=buffer<Cache>(4096*kv*D);
    for (int i=0;i<256;++i) pages[i]=(i*17)%256;
    for (unsigned n:{2u,4u}) {
        std::printf("D=%u H=%u K=%u W=%u C=%zu",D,heads,kv,n,sizeof(Cache));
        for (unsigned size:{16u,64u,128u,256u,512u,1024u}) {
            for (unsigned i=0;i<n;++i) pos[i]={i*64,size-1-i};
            auto run=[&](bool fused) {
                return measure([&] {
                    check(planned_attention<D>(pos,pages,16,q,k,v,keys,values,out,
                        n,heads,kv,cudaStreamPerThread,{},fused));
                });
            };
            const auto a=run(false),b=run(true),c=run(true),d=run(false);
            std::printf(" %.2f/%.2f",(a+d)/2,(b+c)/2);
        }
        std::puts("");
    }
    check(cudaFree(pos));
    check(cudaFree(pages));
    for (auto ptr:{q,k,v,out}) check(cudaFree(ptr));
    check(cudaFree(keys));
    check(cudaFree(values));
}

int main() {
    using B=__nv_bfloat16;
    profile<64,B>(9,3);
    profile<64,B>(16,8);
    profile<64,B>(32,32);
    profile<128,B>(8,2);
    profile<128,B>(16,8);
    profile<128,B>(32,8);
    profile<64,float>(9,3);
    profile<128,float>(16,8);
}
