/* Trusted operators for dense row-major BF16 CUDA graph regions.
 * For bounded rows, validate is called for each admitted size. Launch sees
 * actual matrix extents. Constant matrices retain their declared shapes.
 * The host owns all buffers. Validate must work offline without a GPU.
 * Launch writes the entire output on the supplied cudaStream_t. Do not
 * allocate, retain pointers, synchronize or throw across the C boundary.
 * Return zero on success. Nonzero rejects the shape or fails the request. */
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MUXRT_GRAPH_OPERATOR_ABI 1
#define MUXRT_GRAPH_MAX_INPUTS 16

typedef struct {
    uint64_t rows, columns;
} muxrt_matrix_shape;

typedef struct {
    const char* operation;
    uint32_t count;
    muxrt_matrix_shape inputs[MUXRT_GRAPH_MAX_INPUTS];
    muxrt_matrix_shape output;
} muxrt_graph_call;

uint32_t muxrt_graph_operator_abi(void);
int muxrt_graph_validate(const muxrt_graph_call* call);
int muxrt_graph_launch(const muxrt_graph_call* call, const void* const* inputs,
                       void* output, void* stream);

#ifdef __cplusplus
}
#endif
