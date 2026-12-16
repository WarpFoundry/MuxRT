#pragma once
#include <muxrt/step_abi.h>
#include "cuda_device_profile.h"

#ifdef __cplusplus
extern "C" {
#endif

// Optional CUDA constructor in addition to the required ABI 1 symbols.
// When exported it replaces the ordinary create call. The profile lives
// through muxrt_step_destroy. Failure is terminal for this load.
muxrt_step* muxrt_step_create_cuda_v1(const char* model_path, const char* options_json,
                                      const muxrt_step_memory* memory,
                                      const muxrt_cuda_device_v1* device,
                                      char* err, size_t errlen);
#ifdef __cplusplus
}
#endif
