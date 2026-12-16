#include <muxrt/bf16_router.cuh>

using namespace muxrt::cuda;
using B=__nv_bfloat16;
extern "C" size_t workspace(ExpertShape shape) { return shape.scratch_bytes(); }

extern "C" int run(ExpertShape shape,const int* ids,const float* weights,const B* input,
                   const B* gate,const B* up,const B* down,B* output,void* scratch,
                   size_t bytes,cudaStream_t stream) {
    return bf16_experts(shape,ids,weights,input,gate,up,down,output,scratch,bytes,stream);
}

static thread_local RouterPlan plan;
extern "C" int prepare() { return plan.prepare(); }

extern "C" int route(bool adaptive,ExpertShape shape,unsigned mode,unsigned shared,
                     bool normalize,float scale,
                     const B* x,const B* router,const float* bias,int* ids,float* weights,
                     cudaStream_t stream) {
    return bf16_route(shape,{RouterScore(mode),shared,normalize,scale},
                      x,router,bias,ids,weights,stream,adaptive?plan:RouterPlan{});
}
