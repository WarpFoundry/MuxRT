#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "cuda_device_profile.h"
#include <cstdint>
#include <stdexcept>
#ifdef MUXRT_FLASHINFER_ACTIVATION
#include <flashinfer/activation.cuh>
#include "kernel_pair_tuning.cuh"
#include "kernel_timing_file.hpp"
#include "launch_profile.hpp"
#endif

namespace muxrt::cuda {
namespace swiglu_detail {
using B=__nv_bfloat16;
__device__ inline float silu(const float& v) {
    return __fdividef(v,1.f+expf(-v));
}

template<unsigned Channels>
__global__ void packed_activate(const uint4* input,uint4* output) {
    static_assert(Channels && Channels%512==0);
    constexpr unsigned width=Channels/8;
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned src=(i/width)*width+i;
    uint4 a=input[src],b=input[src+width];
    B gate[8],up[8];
    memcpy(gate,&a,16);memcpy(up,&b,16);
    #pragma unroll
    for(int j=0;j<8;++j) gate[j]=B(silu(float(gate[j]))*float(up[j]));
    memcpy(&a,gate,16);
    output[i]=a;
}
} // namespace swiglu_detail

// One site per device and fixed channel count. Input [rows,2,channels]
// and output [rows,channels] are disjoint 16-byte aligned BF16 arrays.
class Bf16SwiGLU {
    using B=__nv_bfloat16;
#ifdef MUXRT_FLASHINFER_ACTIVATION
    KernelPairTuning<32,1> choices;
    KernelTimingFile<decltype(choices)> timings;
    unsigned channels=0, wave=0;
#endif
public:
    // The FlashInfer launch uses one block per row. Wait for enough
    // rows to fill the device at its measured occupancy before timing it.
    cudaError_t prepare(unsigned width,const muxrt_cuda_device_v1* hardware=nullptr) {
#ifdef MUXRT_FLASHINFER_ACTIVATION
        if (!width || width%512 || channels) return cudaErrorInvalidValue;
        LaunchProfile profile;
        auto rc=profile.inspect(
            flashinfer::activation::act_and_mul_kernel<B,swiglu_detail::silu,8>,256,0,hardware);
        if (rc!=cudaSuccess) return rc;
        channels=width;
        wave=unsigned(profile.sms)*profile.blocks_per_sm;
#endif
        return cudaSuccess;
    }
#ifdef MUXRT_FLASHINFER_ACTIVATION
    bool attach_cache(const std::filesystem::path& root,const std::string& provenance) {
        if (!wave || provenance.empty()) return false;
        timings.attach(choices,root,"bf16-swiglu-v1/"+std::to_string(channels)+"/"+
                       std::to_string(wave)+"/"+provenance);
        return timings.restored();
    }
#endif
    bool can_compare(unsigned width,unsigned rows) const {
#ifdef MUXRT_FLASHINFER_ACTIVATION
        return wave && rows>=wave && width==channels;
#else
        return false;
#endif
    }
    void begin() {
#ifdef MUXRT_FLASHINFER_ACTIVATION
        choices.begin();
#endif
    }
    void finish() {
#ifdef MUXRT_FLASHINFER_ACTIVATION
        choices.finish_incremental();
#endif
    }

    // Use tune=false during graph capture. A cold lookup uses the native kernel.
    template<unsigned Channels>
    void run(const B* input,B* output,unsigned rows,cudaStream_t stream,bool tune=true) {
        static_assert(Channels && Channels%512==0 && Channels<=INT32_MAX);
        const auto src=uintptr_t(input), dst=uintptr_t(output);
        const size_t bytes=size_t(rows)*Channels*sizeof(B);
        if (!rows || rows>UINT32_MAX/(Channels/4) || !input || !output || ((src|dst)&15) ||
            (src<=dst ? dst-src<2*bytes : src-dst<bytes))
            throw std::invalid_argument("invalid BF16 SwiGLU buffers or shape");
        auto launch=[&](bool native) {
#ifdef MUXRT_FLASHINFER_ACTIVATION
            if (!native) {
                flashinfer::activation::act_and_mul_kernel<B,swiglu_detail::silu,8>
                    <<<rows,256,0,stream>>>(output,input,Channels);
                return;
            }
#endif
            swiglu_detail::packed_activate<Channels><<<rows*(Channels/512),64,0,stream>>>(
                reinterpret_cast<const uint4*>(input),reinterpret_cast<uint4*>(output));
        };
#ifdef MUXRT_FLASHINFER_ACTIVATION
        if (can_compare(Channels,rows)) {
            const unsigned bucket=31-__builtin_clz(rows);
            if (tune) {
                choices.run(0,bucket,launch,stream);
            } else launch(choices.select(0,bucket,{},0).value()==0);
            return;
        }
#endif
        launch(true);
    }
};
} // namespace muxrt::cuda
