// External ABI fixture. No engine headers or allocation hooks required.
#include "operator_abi.h"
#include <cuda_bf16.h>
#include <cstring>
#ifndef DEMO_OPERATION
#define DEMO_OPERATION "demo.square"
#endif
#ifndef DEMO_THREADS
#define DEMO_THREADS 128
#endif

extern "C" uint32_t muxrt_graph_operator_abi() { return MUXRT_GRAPH_OPERATOR_ABI; }

extern "C" int muxrt_graph_validate(const muxrt_graph_call* c) {
    if (!std::strcmp(c->operation,"demo.gap") && c->output.rows==5) return 1;
    return c->count!=1 || c->inputs[0].rows!=c->output.rows ||
           c->inputs[0].columns!=c->output.columns ||
           (std::strcmp(c->operation,DEMO_OPERATION) && std::strcmp(c->operation,"demo.gap") &&
            std::strcmp(c->operation,"demo.incorrect"));
}

__global__ void square(const __nv_bfloat16* x,__nv_bfloat16* y,int n,bool wrong) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) y[i]=wrong ? x[i] : x[i]*x[i];
}

extern "C" int muxrt_graph_launch(const muxrt_graph_call* c,const void* const* args,
                                  void* output,void* stream) {
    int n=c->output.rows*c->output.columns;
    square<<<(n+DEMO_THREADS-1)/DEMO_THREADS,DEMO_THREADS,0,static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(args[0]),static_cast<__nv_bfloat16*>(output),
        n,!std::strcmp(c->operation,"demo.incorrect"));
    return cudaPeekAtLastError()!=cudaSuccess;
}
