// Compile against the candidate ops.cuh. Reference outputs use the same
// BF16 residual boundary and weights with independently computed FP64 RMS.
#include "ops.cuh"
#include <random>
#include <stdexcept>
#include <cmath>
#include <cstdio>
namespace {
using namespace hybrid;
void check(cudaError_t e) {
    if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
struct Buffer {
    B* p;
    explicit Buffer(int count) { check(cudaMallocManaged(&p,2ull*count)); }
    ~Buffer() {cudaFree(p);}
};
void run(int n,bool residual) {
    const int rows=1024;
    const float eps=1.e-6f;
    Buffer x(n*rows),add(n*rows),w(n),baseline(n*rows),tree(n*rows),expected(n*rows);
    std::mt19937 rng(2026+n);
    auto sample=[&] {
        return B(std::ldexp((int(rng()%4096)-2048)/2048.f,int(rng()%15)-7));
    };
    for(int i=0;i<n;++i) w.p[i]=B(float(sample())/128.f);
    for(int i=0;i<rows*n;++i) {
        x.p[i]=sample();
        add.p[i]=sample();
        expected.p[i]=residual ? B(float(x.p[i])+float(add.p[i])) : x.p[i];
    }
    norm<<<rows,32>>>(expected.p,w.p,baseline.p,n,eps);
    if(residual) residual_norm(x.p,add.p,w.p,tree.p,n,eps,rows);
    else for(int start=0;start<rows;start+=16)
        normalize(x.p+start*n,w.p,tree.p+start*n,n,eps,16);
    check(cudaDeviceSynchronize());
    int old=0,current=0;
    for(int r=0;r<rows;++r) {
        double ss=0;
        for(int i=r*n;i<(r+1)*n;++i) {
            double v=float(expected.p[i]);
            if(float(x.p[i])!=v) throw std::runtime_error("residual changed");
            ss+=v*v;
        }
        double inv=1/std::sqrt(ss/n+eps);
        for(int j=0;j<n;++j) {
            int i=r*n+j;
            float ref=float(B(float(expected.p[i])*inv*(1.+float(w.p[j]))));
            old+=ref!=float(baseline.p[i]);
            current+=ref!=float(tree.p[i]);
        }
    }
    std::printf("{\"width\":%d,\"residual\":%s,\"elements\":%d,\"original\":%d,\"tree\":%d}\n",
                n,residual?"true":"false",n*rows,old,current);
}
}
int main() {
    for(int n:{127,256,781,1024,1536,2047,2048})
        for(bool residual:{false,true}) run(n,residual);
}
