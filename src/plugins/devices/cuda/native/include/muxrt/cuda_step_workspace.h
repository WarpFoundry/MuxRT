// Optional CUDA extension for muxrt.step.cuda-so. Leaves muxrt_step_memory ABI 1 intact.
#pragma once
#include <muxrt/step_abi.h>
#include <cuda_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

// The host calls use once before returning success. Queue work only on the
// supplied stream and do not retain scratch. No exceptions across the ABI.
typedef void (*muxrt_cuda_use_v1)(void* user, void* scratch);
typedef struct muxrt_cuda_workspace_v1 {
    void* ctx;
    uint64_t grant_bytes;
    // 0 submitted, 1 unavailable without submission, -1 fatal (see err).
    int (*borrow)(void* ctx, uint64_t bytes, cudaStream_t stream, muxrt_cuda_use_v1 use,
                  void* user, char* err, size_t errlen);
} muxrt_cuda_workspace_v1;

// Export from the program to opt in. Called after create and before the
// first request. The workspace table stays valid through step destruction.
int muxrt_step_bind_cuda_workspace_v1(muxrt_step* step, const muxrt_cuda_workspace_v1* workspace,
                                     char* err, size_t errlen);

#ifdef __cplusplus
}
#endif
