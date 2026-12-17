#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstddef>
#include <stdexcept>

namespace muxrt::cuda {
namespace terminal_detail {
// Pass offsets by value. No device index buffer survives the launch.
template<unsigned MaxRows>
struct Selection {
    unsigned index[MaxRows]{};
};

template<unsigned Hidden,unsigned Channels,unsigned MaxRows>
__global__ void gather(Selection<MaxRows> rows,const float* residual,const __nv_bfloat16* context,
                       float* selected,__nv_bfloat16* input) {
    const unsigned row=blockIdx.y, src=rows.index[row], i=blockIdx.x*256+threadIdx.x;
    selected[row*Hidden+i]=residual[size_t(src)*Hidden+i];
    for (unsigned j=i;j<Channels;j+=Hidden)
        input[row*Channels+j]=context[size_t(src)*Channels+j];
}

template<unsigned Hidden,bool Compare,unsigned MaxRows>
__global__ void publish(Selection<MaxRows> rows,float* residual,const float* selected,unsigned* changed) {
    const unsigned row=blockIdx.y,i=blockIdx.x*256+threadIdx.x;
    const size_t dst=size_t(rows.index[row])*Hidden+i;
    const float value=selected[row*Hidden+i];
    if constexpr (Compare) {
        if (__float_as_uint(residual[dst])!=__float_as_uint(value)) atomicExch(changed,1u);
    } else residual[dst]=value;
}
} // namespace terminal_detail

// One instance per fixed terminal projection and math policy. After all
// sequence-dependent work, a row-local operation may discard nonterminal
// rows. On first use, return the full computation and compare final bits.
template<unsigned MaxRows,unsigned MaxTokens>
class TerminalRows {
    static_assert(MaxRows>=2 && MaxTokens>0);
    enum class Mode : unsigned char { unknown, full, selected };
    Mode modes[MaxRows][MaxTokens+1]={};
    static void check(cudaError_t status) {
        if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }
public:
    // Before the projection, attention may skip unobserved queries only
    // when this shape no longer needs the full reference or fallback.
    bool selected(unsigned total,unsigned width) const {
        return width && width<=MaxRows && total && total<=MaxTokens &&
               modes[width-1][total]==Mode::selected;
    }

    // The caller lends separate buffers for max(width,2) rows and a flag.
    // The operation consumes the supplied context and updates residuals
    // on the same stream. It must not modify the full inputs in a probe.
    template<unsigned Hidden,unsigned Channels,class Finish>
    void run(unsigned total,const unsigned* ends,unsigned width,
             float* residual,const __nv_bfloat16* context,float* selected,
             __nv_bfloat16* input,unsigned* changed,Finish finish,cudaStream_t stream) {
        static_assert(Hidden && Hidden%256==0 && Channels);
        if (!total || total>MaxTokens || !width || width>MaxRows || !ends || ends[width-1]!=total)
            throw std::invalid_argument("invalid terminal row selection");
        terminal_detail::Selection<MaxRows> rows{};
        for (unsigned i=0;i<width;++i) {
            if (!ends[i] || (i && ends[i]<=ends[i-1]))
                throw std::invalid_argument("invalid terminal row boundary");
            rows.index[i]=ends[i]-1;
        }
        // Avoid switching a single row to a different GEMV reduction.
        const unsigned count=width==1 ? 2 : width;
        if (width==1) rows.index[1]=rows.index[0];
        auto& mode=modes[width-1][total];
        if (mode!=Mode::full) {
            terminal_detail::gather<Hidden,Channels><<<dim3(Hidden/256,count),256,0,stream>>>(
                rows,residual,context,selected,input);
            check(cudaGetLastError());
            finish(count,input,selected);
        }
        const dim3 grid(Hidden/256,width);
        if (mode==Mode::selected) {
            terminal_detail::publish<Hidden,false><<<grid,256,0,stream>>>(rows,residual,selected,nullptr);
            check(cudaGetLastError());
            return;
        }
        finish(total,context,residual);
        if (mode==Mode::unknown) {
            check(cudaMemsetAsync(changed,0,sizeof(unsigned),stream));
            terminal_detail::publish<Hidden,true><<<grid,256,0,stream>>>(rows,residual,selected,changed);
            check(cudaGetLastError());
            unsigned mismatch;
            check(cudaMemcpyAsync(&mismatch,changed,sizeof(mismatch),cudaMemcpyDeviceToHost,stream));
            check(cudaStreamSynchronize(stream));
            mode=mismatch ? Mode::full : Mode::selected;
        }
    }
};
} // namespace muxrt::cuda
