#pragma once
#include <cuda_runtime.h>

namespace muxrt::cuda {

// Snapshot for the active device and compiled entry point. Collect only
// during worker setup, never from graph capture or a token loop.
struct LaunchProfile {
    int sms=0;
    int blocks_per_sm=0;
    int registers_per_thread=0;
    size_t shared_bytes=0;

    template<class Kernel>
    cudaError_t inspect(Kernel kernel, int threads, size_t dynamic_bytes=0) {
        int device;
        cudaFuncAttributes attrs{};
        LaunchProfile next;
        auto rc=cudaGetDevice(&device);
        if (rc!=cudaSuccess) return rc;
        rc=cudaDeviceGetAttribute(&next.sms,cudaDevAttrMultiProcessorCount,device);
        if (rc!=cudaSuccess) return rc;
        rc=cudaFuncGetAttributes(&attrs,kernel);
        if (rc!=cudaSuccess) return rc;
        next.registers_per_thread=attrs.numRegs;
        next.shared_bytes=attrs.sharedSizeBytes+dynamic_bytes;
        rc=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&next.blocks_per_sm,kernel,threads,dynamic_bytes);
        if (rc==cudaSuccess) *this=next;
        return rc;
    }
};
} // namespace muxrt::cuda
