#pragma once
#include <cuda_runtime.h>

namespace muxrt::cuda {
// One turn on one stream. After each submission, wait for the preceding
// boundary before polling. At most one submitted unit is then outstanding.
// The caller must order any snapshot or readback after the current unit.
class TurnLookahead {
    cudaEvent_t previous = nullptr;
public:
    TurnLookahead() = default;
    TurnLookahead(const TurnLookahead&) = delete;
    TurnLookahead& operator=(const TurnLookahead&) = delete;
    ~TurnLookahead() {
        if (previous) cudaEventDestroy(previous);
    }

    cudaError_t advance(cudaStream_t stream) {
        const auto status = previous ? cudaEventSynchronize(previous)
                                     : cudaEventCreateWithFlags(&previous, cudaEventDisableTiming);
        if (status != cudaSuccess) return status;
        return cudaEventRecord(previous, stream);
    }
};
} // namespace muxrt::cuda
