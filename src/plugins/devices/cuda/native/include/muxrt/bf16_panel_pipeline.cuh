#pragma once
#include "bf16_rows.cuh"
#include "bf16_short.cuh"
#include "cuda_graph.cuh"
#include <optional>
#include <tuple>

namespace muxrt::cuda::bf16_panel_detail {
// Only the packed weights change between layers. Publish their address
// inside the loan before replay, without capturing any layer's pointer.
static __global__ void select_weights(const unsigned** slot,const unsigned* packed) {
    *slot=packed;
}

template<unsigned Lanes>
__global__ void load_panel(const unsigned* const* slot,__nv_bfloat16* buffer,
                           unsigned tiles,unsigned k,unsigned first) {
    bf16_rows::restore_tile<Lanes,true>(*slot,buffer,tiles,k,first);
}

// One worker, one per-thread compute stream. Alternate the two halves of
// an existing panel loan. Every load rejoins compute before the loan ends.
class Pipeline {
    using B=__nv_bfloat16;
    std::tuple<B*,const B*,B*,unsigned,unsigned,unsigned,unsigned,unsigned> key{};
    std::optional<CapturedGraph> graph;
    cudaStream_t loader=nullptr;
    cudaEvent_t ready=nullptr,consumed[2]={};

    static void check(cudaError_t status) {
        if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }
    void prepare() {
        if (loader) return;
        if (!ready) check(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
        for (auto& event:consumed)
            if (!event) check(cudaEventCreateWithFlags(&event,cudaEventDisableTiming));
        check(cudaStreamCreateWithFlags(&loader,cudaStreamNonBlocking));
    }
public:
    Pipeline()=default;
    Pipeline(const Pipeline&)=delete;
    Pipeline& operator=(const Pipeline&)=delete;
    ~Pipeline() {
        if (loader) cudaStreamDestroy(loader);
        if (ready) cudaEventDestroy(ready);
        for (auto event:consumed) if (event) cudaEventDestroy(event);
    }

    template<unsigned Lanes>
    void run(const unsigned* packed,__nv_bfloat16* scratch,const __nv_bfloat16* x,
             __nv_bfloat16* out,unsigned m,unsigned k,unsigned n,unsigned width) {
        prepare();
        const auto compute=cudaStreamPerThread;
        auto product=(n-1)%64<32 ? TailPanel::product : SquarePanel::product;
        auto next=std::make_tuple(scratch,x,out,m,k,n,width,Lanes);
        if (!graph || key!=next) {
            graph.emplace();
            key=next;
        }
        auto slot_address=reinterpret_cast<const unsigned**>(scratch+size_t(2)*width*k);
        select_weights<<<1,1,0,compute>>>(slot_address,packed);
        check(cudaGetLastError());
        graph->run([&] {
            check(cudaEventRecord(consumed[0],compute));
            for (unsigned row=0,slot=0;row<m;row+=width,slot^=1) {
                auto buffer=scratch+size_t(slot)*width*k;
                const unsigned rows=std::min(width,m-row);
                // The first wait also covers the initial use of slot one.
                if (row!=width) check(cudaStreamWaitEvent(loader,consumed[slot]));
                load_panel<Lanes><<<rows*k/1024,128,0,loader>>>(
                    slot_address,buffer,m*k/256,k,row*k/256);
                check(cudaGetLastError());
                check(cudaEventRecord(ready,loader));
                check(cudaStreamWaitEvent(compute,ready));
                product(buffer,x,out+row,rows,n,k,m);
                if (m-row>2*width) check(cudaEventRecord(consumed[slot],compute));
            }
        });
    }
};
} // namespace muxrt::cuda::bf16_panel_detail
