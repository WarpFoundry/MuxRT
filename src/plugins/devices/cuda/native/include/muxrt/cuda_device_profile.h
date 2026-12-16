// Static CUDA characteristics for one worker. All capacities are physical
// device properties. Only the worker's memory grant authorizes allocations.
#pragma once
#include <stdint.h>

typedef struct muxrt_cuda_device_v1 {
    int32_t ordinal, major, minor, sms;
    int32_t warp_size, threads_per_sm, registers_per_sm, memory_bus_bits;
    uint64_t global_bytes, l2_bytes, shared_bytes_per_sm;
    int32_t driver_version, runtime_version;
} muxrt_cuda_device_v1;
