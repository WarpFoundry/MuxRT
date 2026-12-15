// Replay the 36 rotary launches of one decode turn in a CUDA graph.
#include "../../../extensions/dense-cuda/tests/direct_rotary.cuh"
#include <algorithm>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

using namespace dense::window;
using muxrt::cuda::Position;

void check(cudaError_t e) {
    if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

template<class T> T* buffer(size_t count) {
    T* p;
    check(cudaMalloc(&p,count*sizeof(T)));
    return p;
}

int main() {
    auto pos=buffer<Position>(2);
    auto table=buffer<float2>(1024*64);
    auto out=buffer<float>(2*6144);
    auto input=buffer<B>(2*6144+36*256);
    std::vector<B> data(2*6144+36*256);
    std::mt19937 rng(101);
    for(auto& x:data) x=B((int(rng()%4096)-2048)/1024.f);
    check(cudaMemcpy(input,data.data(),data.size()*sizeof(B),cudaMemcpyHostToDevice));
    coefficients<<<1024,64>>>(1.e6f,table);
    check(cudaDeviceSynchronize());
    auto stream=cudaStreamPerThread;
    cudaEvent_t start,end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    for(unsigned n:{1,2}) {
        cudaGraphExec_t exec[2];
        for(int mode=0;mode<2;++mode) {
            cudaGraph_t graph;
            check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
            for(unsigned layer=0;layer<36;++layer) {
                auto w=input+2*6144+layer*256;
                auto k=out+n*4096,v=out+n*5120;
                if(mode) rotate_decode<<<dim3(n,10),dim3(32,4)>>>(input,out,k,v,w,w+128,pos,1e-6f,table);
                else direct_decode<<<dim3(n,10),dim3(32,4)>>>(input,out,k,v,w,w+128,pos,1e-6f,1e6f);
            }
            check(cudaStreamEndCapture(stream,&graph));
            check(cudaGraphInstantiate(&exec[mode],graph,0));
            check(cudaGraphDestroy(graph));
        }
        for(int i=0;i<=20;++i) {
            Position positions[]={{0,unsigned(i*37+1)},{64,unsigned(1023-i*23)}};
            check(cudaMemcpy(pos,positions,sizeof(positions),cudaMemcpyHostToDevice));
            float us[2];
            for(int j=0;j<2;++j) {
                unsigned mode=(i+j)%2;
                check(cudaGraphLaunch(exec[mode],stream));
                check(cudaEventRecord(start,stream));
                for(int rep=0;rep<100;++rep) check(cudaGraphLaunch(exec[mode],stream));
                check(cudaEventRecord(end,stream));
                check(cudaEventSynchronize(end));
                float ms;
                check(cudaEventElapsedTime(&ms,start,end));
                us[mode]=10*ms;
            }
            if(i) std::printf("%u %d %.6f %.6f\n",n,i,us[0],us[1]);
        }
        for(auto e:exec) check(cudaGraphExecDestroy(e));
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
    for(void* p:std::initializer_list<void*>{pos,table,out,input}) check(cudaFree(p));
}
