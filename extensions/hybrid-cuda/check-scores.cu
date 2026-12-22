#include <cuda_bf16.h>
#include <muxrt/greedy_score.cuh>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace muxrt::cuda::greedy;
using B=__nv_bfloat16;

void check(cudaError_t status) {
    if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

int main() {
    B* device;
    ScoredChoice* pick;
    float* sums;
    check(cudaMalloc(&device,262145*sizeof(B)));
    check(cudaMalloc(&pick,sizeof(ScoredChoice)));
    check(cudaMalloc(&sums,256*sizeof(float)));
    double error=0;
    for(int n:{1,31,257,65536,65537,248320,262145}) {
        for(int mode:{0,1,2}) {
            std::vector<B> logits(n,B(-128.f));
            if(mode==1) logits.back()=B(128.f);
            if(mode==2) for(int i=0;i<n;++i) logits[i]=B(float(i*37%503)/16.f-15.f);
            int id=std::max_element(logits.begin(),logits.end())-logits.begin();
            double total=0;
            for(B x:logits) total+=std::exp(double(float(x))-float(logits[id]));
            check(cudaMemcpy(device,logits.data(),n*sizeof(B),cudaMemcpyHostToDevice));
            check(cudaMemset(pick,0,sizeof(ScoredChoice)));
            argmax<<<128,256>>>(device,n,&pick->winner);
            masses<<<256,256>>>(device,n,pick,sums);
            logprob<<<1,256>>>(sums,pick);
            ScoredChoice host;
            check(cudaMemcpy(&host,pick,sizeof(host),cudaMemcpyDeviceToHost));
            if(~unsigned(host.winner)!=unsigned(id) || !std::isfinite(host.logprob) || host.logprob>0)
                throw std::runtime_error("invalid greedy score");
            error=std::max(error,std::abs(host.logprob+std::log(total)));
        }
    }
    check(cudaFree(device));
    check(cudaFree(pick));
    check(cudaFree(sums));
    std::printf("21 cases, maximum absolute error %.9g\n",error);
    return error>2e-6;
}
