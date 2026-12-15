// Build this wrapper against the private worker's header. The observer
// supplies already packed rows and the checkpoint's original alpha.
#include <muxrt/nvfp4.cuh>
#include <cstdio>

extern "C" int down(unsigned char* weight,unsigned char* scales,unsigned char* input,
                    __nv_bfloat16* output,void* workspace,unsigned rows,float alpha) {
    namespace fp4=muxrt::cuda::nvfp4;
    try {
        fp4::Gemm plan;
        plan.prepare(workspace);
        fp4::Weight w{weight,scales,0,alpha};
        plan.packed_product(w,output,2560,9728,rows,input);
        return cudaDeviceSynchronize();
    } catch(const std::exception& e) {
        std::fprintf(stderr,"%s\n",e.what());
        return -1;
    }
}
