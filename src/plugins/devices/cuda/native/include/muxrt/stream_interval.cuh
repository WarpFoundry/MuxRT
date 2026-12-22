#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>

namespace muxrt::cuda {
// Reused by one worker on its submission thread, outside any graph capture.
// Measures elapsed stream time, including idle gaps between launches.
class StreamInterval {
    static void check(cudaError_t status) {
        if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }
    struct Event {
        cudaEvent_t event{};
        Event() { check(cudaEventCreate(&event)); }
        Event(const Event&)=delete;
        ~Event() { cudaEventDestroy(event); }
    };
    Event start_, stop_;
public:
    void begin() { check(cudaEventRecord(start_.event,cudaStreamPerThread)); }
    int64_t finish_ns() {
        check(cudaEventRecord(stop_.event,cudaStreamPerThread));
        check(cudaEventSynchronize(stop_.event));
        float ms=0;
        check(cudaEventElapsedTime(&ms,start_.event,stop_.event));
        return static_cast<int64_t>(double(ms)*1e6);
    }
};
} // namespace muxrt::cuda
