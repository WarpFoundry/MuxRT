#include <muxrt/bf16_router.cuh>

using namespace muxrt::cuda;
using B=__nv_bfloat16;
extern "C" size_t workspace(ExpertShape shape) { return shape.scratch_bytes(); }

static thread_local ExpertPlan experts;
extern "C" int bind_experts() {
    muxrt_cuda_device_v1 device{};
    auto rc=inspect_device(device);
    if (rc==cudaSuccess) experts={device.l2_bytes};
    return rc;
}
extern "C" int path(ExpertShape shape,size_t bytes,uint64_t l2) {
    return int(ExpertPlan{l2}.select(shape,bytes));
}

extern "C" int run(ExpertShape shape,const int* ids,const float* weights,const B* input,
                   const B* gate,const B* up,const B* down,B* output,void* scratch,
                   size_t bytes,cudaStream_t stream) {
    return bf16_experts(shape,ids,weights,input,gate,up,down,output,scratch,bytes,stream,experts);
}

extern "C" int unbound(ExpertShape shape,const int* ids,const float* weights,const B* input,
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

static __global__ void restore(const B* stack,const unsigned* index,uint4* output) {
    size_t i=blockIdx.x*256+threadIdx.x;
    output[i]=expert_detail::unpack(stack,index,i*8);
}

extern "C" int encode(ExpertShape shape,B* gate,B* up,B* down,unsigned* index,
                      size_t bytes,uint4* copy,cudaStream_t stream) {
    auto rc=bf16_pack_experts(shape,gate,up,down,index,bytes,stream);
    if (rc!=cudaSuccess) return rc;
    restore<<<unsigned(size_t(shape.experts)*shape.hidden*shape.intermediate/2048),256,0,stream>>>(gate,index,copy);
    return cudaGetLastError();
}

extern "C" int reuse_tiles(ExpertShape shape,uint64_t l2) {
    return ExpertPlan{l2}.reuse_tiles(shape);
}

extern "C" int packed(ExpertShape shape,const int* ids,const float* weights,const B* input,
                      const B* gate,const B* up,const B* down,B* output,void* scratch,
                      size_t bytes,cudaStream_t stream,const unsigned* index,uint64_t l2) {
    return bf16_experts(shape,ids,weights,input,gate,up,down,output,scratch,bytes,stream,ExpertPlan{l2},index);
}
