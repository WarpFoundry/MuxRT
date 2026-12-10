/* C entry points of a step program shared object (formats muxrt.step.<device>-so).
 *
 * A builder compiles the graph into one .so and lists it in program.json. The
 * MuxRT worker dlopens it, checks muxrt_step_abi() and hands it the instance's
 * fixed device grant through muxrt_step_memory. Every device block the program
 * keeps must come from take(); give() returns one. Calls are single-threaded.
 * Functions returning int give 0 on success and write a message to err.
 */
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MUXRT_STEP_ABI 1

typedef struct muxrt_step_memory {
    void* ctx;
    void* (*take)(void* ctx, uint64_t bytes, const char* purpose); /* NULL when the grant is exhausted */
    int (*give)(void* ctx, void* block);                          /* 0, or nonzero for foreign blocks */
    uint64_t (*free_bytes)(void* ctx);
    uint64_t (*grant_bytes)(void* ctx);
} muxrt_step_memory;

typedef struct muxrt_step muxrt_step;

int muxrt_step_abi(void);
/* model_path is resolved by the worker; options_json carries builder tunables. */
muxrt_step* muxrt_step_create(const char* model_path, const char* options_json, const muxrt_step_memory* memory,
                              char* err, size_t errlen);
int muxrt_step_vocab(muxrt_step* step);
/* Appends tokens to the sequence. n may be one (decode) or a whole prompt. */
int muxrt_step_process(muxrt_step* step, const int32_t* tokens, int64_t n, char* err, size_t errlen);
/* Greedy pick of the last processed position; -1 on failure. */
int32_t muxrt_step_greedy(muxrt_step* step, char* err, size_t errlen);
/* Copies vocab floats of the last processed position. */
int muxrt_step_logits(muxrt_step* step, float* out, size_t count, char* err, size_t errlen);
int muxrt_step_reset(muxrt_step* step, char* err, size_t errlen);
/* Ends the program. The worker exits afterwards; device blocks belong to the grant. */
void muxrt_step_destroy(muxrt_step* step);

#ifdef __cplusplus
}
#endif
