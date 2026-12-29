#include "muxrt/mxfp8_tile.cuh"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstring>
using namespace muxrt::cuda::mx_tile;
using B=__nv_bfloat16;
static void check(cudaError_t s) {
    if (s!=cudaSuccess) { fprintf(stderr,"%s\n",cudaGetErrorString(s)); exit(1); }
}
template<class T> T* allocate(unsigned n) {
    T* p;check(cudaMallocManaged(&p,n*sizeof(T)));return p;
}
template<unsigned P>
__global__ void run(const uint8_t* w,const uint8_t* s,const uint8_t* x,float* y,unsigned n,unsigned k,unsigned rows) {
    multiply<P>(w,s,x,y,n,k,rows,blockIdx.x,.5f);
}
int main() {
    constexpr unsigned rows=48,k=32*13;
    auto w=allocate<uint8_t>(rows*k),s=allocate<uint8_t>(rows*k/32);
    auto x=allocate<B>(8*k);
    auto y=allocate<float>(8*rows);
    auto packed=allocate<uint8_t>(8*k+8*k/32);
    for (unsigned i=0;i<rows*k;++i) w[i]=__nv_fp8_e4m3(float(int((i*37+i/33)%11)-5)).__x;
    for (unsigned i=0;i<rows*k/32;++i) s[i]=125+(i*13+i/7)%5;
    for (unsigned i=0;i<8*k;++i) x[i]=ldexpf(float(int(i*17%13)-6),int((i/32)%4)-1);
    for (unsigned n=1;n<=8;++n) {
        prepare<<<(n*k+127)/128,128>>>(x,packed,n*k);
        check(cudaDeviceSynchronize());
        for (unsigned i=0;i<n*k;++i) {
            __nv_fp8_e4m3 code;code.__x=packed[i];
            if (ldexpf(float(code),int(packed[n*k+i/32])-127)!=float(x[i])) return 2;
        }
        for (auto p:{1,4,8}) {
            check(cudaMemset(y,255,8*rows*sizeof(float)));
            if (p==1) run<1><<<rows/16,32>>>(w,s,packed,y,n,k,rows);
            if (p==4) run<4><<<rows/16,128>>>(w,s,packed,y,n,k,rows);
            if (p==8) run<8><<<rows/16,256>>>(w,s,packed,y,n,k,rows);
            check(cudaDeviceSynchronize());
            for (unsigned i=0;i<8*rows;++i) {
                if (i>=n*rows) {if (!std::isnan(y[i])) return 3;continue;}
                float sum=0;
                for (unsigned j=0;j<k;++j) {
                    auto idx=(i%rows)*k+j;
                    __nv_fp8_e4m3 code;code.__x=w[idx];
                    sum+=ldexpf(float(code),int(s[idx/32])-127)*float(x[(i/rows)*k+j]);
                }
                if (y[i]!=sum*.5f) {printf("bad %u/%u/%u %g vs %g\n",p,n,i,y[i],sum*.5f);return 4;}
            }
        }
    }
    puts("MXFP8 scale and lane checks passed");
}
