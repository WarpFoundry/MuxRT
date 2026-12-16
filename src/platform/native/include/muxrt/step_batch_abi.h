/* Optional multi-sequence extension to muxrt_step_abi 1. */
#pragma once
#include <muxrt/step_abi.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct muxrt_step_row_v1 {
    uint32_t slot;          /* stable until release, independent of batch position */
    uint32_t prefill;       /* 1 only on first chunk, 0 for all continuations */
    const int32_t* tokens;  /* host inputs valid only during process */
    uint32_t count;
    uint32_t bucket;        /* smallest declared width covering this row */
    uint32_t need_greedy;
    float* logits;          /* if non-NULL, write vocab floats on the host */
    int32_t greedy;         /* write the greedy token for greedy requests */
    char error[256];        /* empty on success, terminated message rejects only this row */
} muxrt_step_row_v1;

typedef struct muxrt_step_batch_api_v1 {
    uint32_t slots; /* positive number of independent live states */
    /* Accept 1..slots distinct rows, including mixed prefill/decode. Return
       nonzero only for a failure of the entire call. When need_greedy is
       zero and logits is NULL, append without emitting a token. Complete host outputs
       before returning. Never retain the descriptors or their pointers. */
    int (*process)(muxrt_step*, muxrt_step_row_v1* rows, size_t n, char* err, size_t errlen);
    /* Nonthrowing. Also called on cancellation before first use or after error. */
    void (*release)(muxrt_step*, uint32_t slot);
} muxrt_step_batch_api_v1;

/* Export to opt in. Table valid through destroy. Weights and the grant
   belong to the original step. Legacy sequence methods remain ABI 1. */
const muxrt_step_batch_api_v1* muxrt_step_batch_v1(muxrt_step* step);

#ifdef __cplusplus
}
#endif
