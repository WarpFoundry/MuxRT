#pragma once
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <stdexcept>
namespace hybrid {
// Independent full-vocabulary reference. One thread accumulates each
// dot product left to right in FP64 using the actual BF16 operands.
__global__ void reference_head(const B* x,const B* w,double* out,int vocab,int width) {
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=vocab) return;
    double v=0;
    for(int j=0;j<width;++j) v+=double(float(x[j]))*double(float(w[size_t(id)*width+j]));
    out[id]=v;
}
inline void audit(const B* unit,const B* weight,const B* logits,int vocab,int width) {
    auto path=std::getenv("MUXRT_HEAD_LOG");
    if(!path) throw std::runtime_error("expected MUXRT_HEAD_LOG");
    static auto file=std::fopen(path,"wx");
    if(!file) throw std::runtime_error("cannot open audit");
    static double* device=nullptr;
    static int capacity=vocab;
    if(capacity!=vocab) throw std::runtime_error("expected single decoder");
    if(!device) check(cudaMalloc(&device,vocab*sizeof(double)));
    reference_head<<<(vocab+255)/256,256>>>(unit,weight,device,vocab,width);
    std::vector<double> ref(vocab);
    std::vector<B> values(vocab);
    check(cudaMemcpy(ref.data(),device,vocab*sizeof(double),cudaMemcpyDeviceToHost));
    check(cudaMemcpy(values.data(),logits,vocab*sizeof(B),cudaMemcpyDeviceToHost));
    int changes=0,raw=0,rounded=0,actual=0,ties=0;
    for(int i=0;i<vocab;++i) {
        if(!std::isfinite(ref[i]) || !std::isfinite(float(values[i])))
            throw std::runtime_error("nonfinite score");
        if(ref[i]>ref[raw]) raw=i;
        if(float(B(ref[i]))>float(B(ref[rounded]))) rounded=i;
        if(float(values[i])>float(values[actual])) actual=i;
        changes+=float(B(ref[i]))!=float(values[i]);
    }
    for(B x:values) ties+=float(x)==float(values[actual]);
    if(std::fprintf(file,"[%d,%d,%d,%d,%d]\n",actual,rounded,raw,ties,changes)<0 ||
       std::fflush(file)) throw std::runtime_error("audit write failed");
}
}
