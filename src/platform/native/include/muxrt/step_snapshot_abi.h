/* Optional in-process state transfers for multi-sequence step programs. */
#pragma once
#include <muxrt/step_batch_abi.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct muxrt_step_snapshot_api_v1 {
    size_t bytes; /* maximum host image size for one sequence */
    /* Synchronous, non-destructive. On error leave the original slot usable. */
    int (*save)(muxrt_step*, uint32_t slot, void* image, size_t bytes, char* err, size_t errlen);
    /* Install into an empty, possibly different slot. On error release must
       still be safe. Do not retain pointers to either host buffer. */
    int (*restore)(muxrt_step*, uint32_t slot, const void* image, size_t bytes, char* err, size_t errlen);
} muxrt_step_snapshot_api_v1;

/* Return a table valid through destroy. Transfers are local to this instance. */
const muxrt_step_snapshot_api_v1* muxrt_step_snapshot_v1(muxrt_step* step);

/* Optional, cheap host query. If exported, return the exact live image
   size in [1, api.bytes]. save and restore then receive that exact length.
   Omit for fixed images. Must not synchronize or mutate device state. */
size_t muxrt_step_snapshot_size_v1(muxrt_step* step, uint32_t slot);

#ifdef __cplusplus
}
#endif
