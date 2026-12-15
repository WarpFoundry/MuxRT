#include <muxrt/bf16_split.cuh>

extern "C" int decode(const muxrt::cuda::Position* pos,const unsigned* ids,const float* query,
                      const float* k,const float* v,__nv_bfloat16* keys,__nv_bfloat16* values,
                      float* parts,float* output,cudaStream_t stream,unsigned sequences) {
    return muxrt::cuda::bf16_split_decode(pos,ids,query,k,v,keys,values,output,8,1024,
                                          parts,sequences*muxrt::cuda::split_elements(8),stream,sequences);
}
