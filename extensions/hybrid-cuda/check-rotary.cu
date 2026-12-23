// Emit the real BF16 rotation of unit pairs for offline graph comparison.
// The mean square is 1/2, so epsilon 1/2 and a zero offset give unit gain.
#include "ops.cuh"
#include <cstdio>
#include <string>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>
namespace {
using hybrid::B;
void check(cudaError_t rc) {
    if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
void capture(int span,int theta,bool graph) {
    constexpr int rows=8192;
    std::vector<B> data(size_t(rows)*span);
    for(size_t i=0;i<data.size();++i) data[i]=B(float(i%span<span/2));
    B* x;
    size_t bytes=data.size()*sizeof(B);
    check(cudaMalloc(&x,bytes+span*sizeof(B)));
    B* scale=x+data.size();
    check(cudaMemcpy(x,data.data(),bytes,cudaMemcpyHostToDevice));
    check(cudaMemset(scale,0,span*sizeof(B)));
    // Include nonzero offsets and incomplete final launches.
    for(int first=0;first<rows;first+=511) {
        int n=std::min(rows-first,511);
        hybrid::rotate<<<n,32>>>(x+first*span,scale,1,span,span,first,float(theta),.5f,span,nullptr,false,graph);
        check(cudaGetLastError());
    }
    check(cudaMemcpy(data.data(),x,bytes,cudaMemcpyDeviceToHost));
    check(cudaFree(x));
    uint64_t header[]={uint64_t(theta),rows,uint64_t(span)};
    if(std::fwrite(header,sizeof(header),1,stdout)!=1 || std::fwrite(data.data(),bytes,1,stdout)!=1)
        throw std::runtime_error("incomplete rotary capture");
}
}
int main(int argc,char** argv) try {
    if(argc>2 || (argc==2 && std::string(argv[1])!="--graph-rounding"))
        throw std::runtime_error("expected [--graph-rounding]");
    for(int span:{32,64,96,128,256})
        for(int theta:{10000,10000000}) capture(span,theta,argc==2);
    return std::fflush(stdout)!=0;
} catch(const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
