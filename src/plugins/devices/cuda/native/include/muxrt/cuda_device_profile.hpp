#pragma once
#include "cuda_device_profile.h"
#include <cuda_runtime_api.h>

namespace muxrt::cuda {
// Query once after device binding. Do not include volatile free memory or
// clocks. A failed inspection never publishes a partially filled record.
inline cudaError_t inspect_device(muxrt_cuda_device_v1& profile) {
    int device, driver, runtime;
    auto rc=cudaGetDevice(&device);
    if (rc!=cudaSuccess) return rc;
    cudaDeviceProp p{};
    rc=cudaGetDeviceProperties(&p,device);
    if (rc!=cudaSuccess) return rc;
    rc=cudaDriverGetVersion(&driver);
    if (rc!=cudaSuccess) return rc;
    rc=cudaRuntimeGetVersion(&runtime);
    if (rc!=cudaSuccess) return rc;
    profile={device,p.major,p.minor,p.multiProcessorCount,p.warpSize,p.maxThreadsPerMultiProcessor,
             p.regsPerMultiprocessor,p.memoryBusWidth,p.totalGlobalMem,uint64_t(p.l2CacheSize),
             p.sharedMemPerMultiprocessor,driver,runtime};
    return cudaSuccess;
}

template<class Json>
Json device_report(const muxrt_cuda_device_v1& p) {
    return {{"ordinal",p.ordinal},{"major",p.major},{"minor",p.minor},{"sms",p.sms},
            {"warp_size",p.warp_size},{"threads_per_sm",p.threads_per_sm},
            {"registers_per_sm",p.registers_per_sm},{"memory_bus_bits",p.memory_bus_bits},
            {"global_bytes",p.global_bytes},{"l2_bytes",p.l2_bytes},
            {"shared_bytes_per_sm",p.shared_bytes_per_sm},
            {"driver_version",p.driver_version},{"runtime_version",p.runtime_version}};
}
} // namespace muxrt::cuda
