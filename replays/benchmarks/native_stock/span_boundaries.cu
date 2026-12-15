#include <muxrt/bf16_span.cuh>

extern "C" int span(const muxrt::cuda::Position* pos, const unsigned* ids,
                    const __nv_bfloat16* q, const __nv_bfloat16* k,
                    const __nv_bfloat16* v, __nv_bfloat16* output,
                    unsigned n, unsigned boundary, cudaStream_t stream) {
    return muxrt::cuda::bf16_span_prefill(pos,ids,q,k,v,output,n,32,8,stream,boundary);
}
