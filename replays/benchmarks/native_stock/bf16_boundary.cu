// Diagnostic entry points only. The caller owns and synchronizes all buffers.
#include "decoder.cuh"

using namespace dense::window;

extern "C" int normalize_rows(unsigned n, unsigned site, float* residual,
                              B* weight, B* output, B* add) {
    switch (site) {
    case 0:
        grouped_rms<false,false,false,1024><<<n,128>>>(residual,weight,output,1.e-6f);
        break;
    case 1:
        grouped_rms<true,false,false,1024><<<n,128>>>(residual,weight,output,1.e-6f,add);
        break;
    case 2:
        grouped_rms<true,false,false,1024,true><<<n,128>>>(residual,weight,output,1.e-6f,add);
        break;
    default:
        return cudaErrorInvalidValue;
    }
    return cudaDeviceSynchronize();
}

extern "C" int activate_rows(unsigned n, B* gate_up, B* activated) {
    muxrt::cuda::swiglu_detail::packed_activate<3072><<<n*6,64>>>(reinterpret_cast<uint4*>(gate_up),
                                      reinterpret_cast<uint4*>(activated));
    return cudaDeviceSynchronize();
}

extern "C" int attend_rows(unsigned n, muxrt::cuda::Position* positions, unsigned* pages,
                            float2* table, B* qkv, B* wq, B* wk, B* q, B* k, B* v, B* out) {
    coefficients<<<1024,64>>>(1.e6f,table);
    append_rotary<16><<<dim3(n,6),dim3(32,4)>>>(qkv,q,wq,wk,positions,1.e-6f,table,pages,k,v);
    if (auto rc=muxrt::cuda::bf16_span_prefill(positions,pages,q,k,v,out,n,16,8)) return rc;
    return cudaDeviceSynchronize();
}

extern "C" int normalize_wide(unsigned n, unsigned site, float* residual,
                              B* weight, B* output, B* add) {
    switch (site) {
    case 0:
        grouped_rms<<<n,512>>>(residual,weight,output,1.e-6f);
        break;
    case 1:
        grouped_rms<true,false,true><<<n,512>>>(residual,weight,output,1.e-6f,add);
        break;
    case 3:
        post_rms<true><<<n,256>>>(residual,weight,output,1.e-6f,add);
        break;
    case 2:
        grouped_rms<true><<<n,512>>>(residual,weight,output,1.e-6f,add);
        break;
    default:
        return cudaErrorInvalidValue;
    }
    return cudaDeviceSynchronize();
}

extern "C" int activate_wide(unsigned n, B* gate_up, B* activated) {
    muxrt::cuda::swiglu_detail::packed_activate<9728><<<n*19,64>>>(reinterpret_cast<uint4*>(gate_up),
                                       reinterpret_cast<uint4*>(activated));
    return cudaDeviceSynchronize();
}

extern "C" int attend_wide(unsigned n, muxrt::cuda::Position* positions, unsigned* pages,
                           float2* table, B* qkv, B* wq, B* wk, B* q, B* k, B* v, B* out) {
    coefficients<<<1024,64>>>(1.e6f,table);
    append_rotary<<<dim3(n,10),dim3(32,4)>>>(qkv,q,wq,wk,positions,1.e-6f,table,pages,k,v);
    if (auto rc=muxrt::cuda::bf16_span_prefill(positions,pages,q,k,v,out,n,32,8)) return rc;
    return cudaDeviceSynchronize();
}

// Use the 4B worker's full FP32 reduction and workspace for each projection.
extern "C" int project_wide(unsigned n, unsigned m, unsigned k, B* weight,
                            B* input, B* output, void* workspace) {
    try {
        muxrt::cuda::Bf16Gemm gemm;
        gemm.prepare(workspace,true);
        gemm.product(weight,input,output,m,k,n);
        return cudaDeviceSynchronize();
    } catch(...) {
        return cudaErrorUnknown;
    }
}
