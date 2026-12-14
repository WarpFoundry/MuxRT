// Causal FP32 paged attention for packed, variable-length turns.
// All launch arguments are device views owned by the calling instance.
#pragma once
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>

namespace muxrt::cuda {
struct Position {
    uint32_t table; // offset of this sequence in the flattened page-ID array
    uint32_t index; // absolute token position within this sequence
};

namespace detail {
__device__ inline size_t slot(const uint32_t* ids, uint32_t width, uint32_t index) {
    return size_t(ids[index / width]) * width + index % width;
}

// One warp writes one KV head. A separate launch orders the complete append
// before any query in this turn can see its new prefix.
template<int Dim>
__global__ void append(const Position* positions, const uint32_t* pages, uint32_t width,
                       const float* keys, const float* values, float* k_pool, float* v_pool) {
    const auto pos = positions[blockIdx.x];
    const size_t src = (size_t(blockIdx.x) * gridDim.y + blockIdx.y) * Dim;
    const size_t dst = (slot(pages + pos.table, width, pos.index) * gridDim.y + blockIdx.y) * Dim;
    for (int d = threadIdx.x; d < Dim; d += 32) {
        k_pool[dst + d] = keys[src + d];
        v_pool[dst + d] = values[src + d];
    }
}

template<int Dim>
__global__ void attend(const Position* positions, const uint32_t* pages, uint32_t width,
                       const float* query, const float* keys, const float* values,
                       uint32_t heads, float* output) {
    const auto pos = positions[blockIdx.x];
    const uint32_t head = blockIdx.y / (gridDim.y / heads);
    const size_t base = (size_t(blockIdx.x) * gridDim.y + blockIdx.y) * Dim + threadIdx.x;
    float q[Dim / 32], acc[Dim / 32] = {};
    for (int i = 0; i < Dim / 32; ++i) q[i] = query[base + 32 * i];
    // Online softmax keeps only the running maximum, denominator and weighted sum.
    float peak = -CUDART_INF_F, sum = 0;
    for (uint32_t t = 0; t <= pos.index; ++t) {
        const auto at = (slot(pages + pos.table, width, t) * heads + head) * Dim + threadIdx.x;
        float score = 0;
        for (int i = 0; i < Dim / 32; ++i) score += q[i] * keys[at + 32 * i];
        for (int step = 16; step; step /= 2) score += __shfl_xor_sync(0xffffffff, score, step);
        score *= rsqrtf(float(Dim));
        const float top = fmaxf(score, peak);
        const float scale = expf(peak - top), weight = expf(score - top);
        for (int i = 0; i < Dim / 32; ++i)
            acc[i] = acc[i] * scale + weight * values[at + 32 * i];
        sum = sum * scale + weight;
        peak = top;
    }
    for (int i = 0; i < Dim / 32; ++i) output[base + 32 * i] = acc[i] / sum;
}
} // namespace detail

// Q and output are [tokens, q_heads, Dim]. K and V are [tokens, kv_heads, Dim].
// Pools are [pages, width, kv_heads, Dim]. The caller supplies unique new slots,
// valid page IDs for every visible prefix and a position below UINT32_MAX.
// Synchronize the stream before committing, discarding or reusing the rows.
template<int Dim>
cudaError_t paged_attention(const Position* positions, const uint32_t* pages, uint32_t width,
                            const float* query, const float* keys, const float* values,
                            float* k_pool, float* v_pool, float* output,
                            uint32_t tokens, uint32_t q_heads, uint32_t kv_heads,
                            cudaStream_t stream = nullptr) {
    static_assert(Dim > 0 && Dim % 32 == 0);
    if (!tokens || !width || !q_heads || !kv_heads || q_heads % kv_heads ||
        !positions || !pages || !query || !keys || !values || !k_pool || !v_pool || !output)
        return cudaErrorInvalidValue;
    detail::append<Dim><<<dim3(tokens, kv_heads), 32, 0, stream>>>(
        positions, pages, width, keys, values, k_pool, v_pool);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    detail::attend<Dim><<<dim3(tokens, q_heads), 32, 0, stream>>>(
        positions, pages, width, query, k_pool, v_pool, kv_heads, output);
    return cudaGetLastError();
}
} // namespace muxrt::cuda
