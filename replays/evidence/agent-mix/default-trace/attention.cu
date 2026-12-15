#include <muxrt/bf16_span.cuh>

extern "C" int run(const muxrt::cuda::Position* pos, const uint32_t* ids,
                   const float* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                   float* out) {
    return muxrt::cuda::bf16_span_prefill(pos,ids,q,k,v,out,192,32,8);
}
