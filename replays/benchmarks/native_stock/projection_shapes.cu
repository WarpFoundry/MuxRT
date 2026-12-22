#include <muxrt/nvfp4.cuh>
#include <cstdio>

// The caller owns all allocations. The benchmark synchronizes before and
// after this call since the two libraries can use different CUDA streams.
extern "C" int project(unsigned char* weight, unsigned char* scales, const __nv_bfloat16* x,
                       __nv_bfloat16* out, unsigned char* scratch, void* workspace,
                       unsigned m, unsigned n, unsigned k, float global, float alpha, int gated) {
    namespace fp4=muxrt::cuda::nvfp4;
    try {
        fp4::Gemm plan;
        plan.prepare(workspace);
        fp4::Weight w{weight,scales,global,alpha};
        if (gated) plan.product<true>(w,x,out,n,k,m,scratch);
        else plan.product(w,x,out,n,k,m,scratch);
        return cudaDeviceSynchronize();
    } catch(const std::exception& e) {
        std::fprintf(stderr,"%s\n",e.what());
        return -1;
    }
}
