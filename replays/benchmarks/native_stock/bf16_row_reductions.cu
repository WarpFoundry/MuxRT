// Compare prefixes of the same BF16 product at different batch sizes.
// Inputs and weights are fixed. Only active rows and cuBLAS scratch vary.
#include "bf16_fixture.cuh"
#include <muxrt/bf16_gemm.cuh>
#include <algorithm>
#include <cstdio>

using Gemm=muxrt::cuda::Bf16Gemm;

int main() {
    constexpr unsigned max_rows=512,max_outputs=16384,max_columns=8192;
    auto w=alloc<B>(16384*2048),x=alloc<B>(max_columns*max_rows);
    auto y=alloc<B>(max_rows*max_outputs),ref=alloc<B>(max_rows*max_outputs);
    auto errors=alloc<unsigned>(1);
    auto space=alloc<char>(Gemm::workspace_bytes);
    init<<<16384*2048/256,256>>>(w,421);
    init<<<max_columns*max_rows/256,256>>>(x,12345);
    unsigned dims[][2]={{4096,1024},{1024,2048},{6144,1024},{1024,3072},
                        {6144,2048},{2048,2048},{16384,2048},{2048,8192}};
    unsigned failures=0;
    for(bool scratch:{true,false}) {
        Gemm gemm;
        gemm.prepare(scratch ? space : nullptr,true);
        for(auto& d:dims) {
            unsigned m=d[0],k=d[1],changed=0;
            gemm.product(w,x,ref,m,k,max_rows);
            // One row uses separate decode kernels on these cache plans.
            for(unsigned n=2;n<max_rows;++n) {
                gemm.product(w,x,y,m,k,n);
                check(cudaMemset(errors,0,sizeof(unsigned)));
                compare<<<n*m/256,256>>>(y,ref,errors);
                unsigned count;
                check(cudaMemcpy(&count,errors,sizeof(count),cudaMemcpyDeviceToHost));
                if(count) ++changed;
                if(n==64) std::printf("scratch=%d m=%u k=%u differences_at_64=%u ",scratch,m,k,count);
            }
            std::printf("changed_widths=%u/510\n",changed);
            if(!scratch) failures+=changed;
        }
    }
    for(auto ptr:{w,x,y,ref}) check(cudaFree(ptr));
    check(cudaFree(errors));
    check(cudaFree(space));
    return failures!=0;
}
