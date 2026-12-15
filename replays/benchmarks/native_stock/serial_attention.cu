#include <muxrt/bf16_span.cuh>

// Inputs are single contiguous sequences in logical order, with no past.
extern "C" int replay(const muxrt::cuda::Position* pos,const uint32_t* pages,
                      const __nv_bfloat16* q,const __nv_bfloat16* k,const __nv_bfloat16* v,
                      __nv_bfloat16* out,unsigned tokens,cudaStream_t stream) {
    return muxrt::cuda::bf16_span_prefill(pos,pages,q,k,v,out,tokens,32,8,stream);
}
