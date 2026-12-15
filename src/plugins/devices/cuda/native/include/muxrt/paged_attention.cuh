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

// Limit shared storage for larger head dimensions.
template<int Dim>
inline constexpr unsigned attention_rows = Dim <= 512 ? 16 : Dim <= 1024 ? 8 : 1;

// Each warp accumulates a strided subset of the prefix. Rescale all
// partial softmaxes to one maximum before merging their weighted sums.
template<int Dim>
__global__ void attend(const Position* positions, const uint32_t* pages, uint32_t width,
                       const float* query, const float* keys, const float* values,
                       uint32_t heads, float* output) {
    constexpr unsigned tile = attention_rows<Dim>;
    __shared__ float peaks[tile], sums[tile], data[tile][Dim];
    const auto pos = positions[blockIdx.x];
    const auto lane = threadIdx.x;
    const auto warp = threadIdx.y;
    const uint32_t head = blockIdx.y / (gridDim.y / heads);
    const size_t base = (size_t(blockIdx.x) * gridDim.y + blockIdx.y) * Dim + lane;
    float q[Dim / 32], acc[Dim / 32] = {};
    for (int i = 0; i < Dim / 32; ++i) q[i] = query[base + 32 * i];
    float peak = -CUDART_INF_F, sum = 0;
    #pragma unroll 4
    for (size_t t = warp; t <= pos.index; t += tile) {
        const auto at = (slot(pages + pos.table, width, t) * heads + head) * Dim + lane;
        float score = 0;
        for (int i = 0; i < Dim / 32; ++i) score += q[i] * keys[at + 32 * i];
        for (int step = 16; step; step /= 2) score += __shfl_xor_sync(0xffffffff, score, step);
        score *= rsqrtf(float(Dim));
        const float top = fmaxf(score, peak);
        const float scale = expf(peak - top), weight = expf(score - top);
        for (int i = 0; i < Dim / 32; ++i)
            acc[i] = acc[i] * scale + weight * values[at + 32*i];
        sum = sum * scale + weight;
        peak = top;
    }
    if (!lane) {
        peaks[warp] = peak;
        sums[warp] = sum;
    }
    for (int i = 0; i < Dim / 32; ++i) data[warp][lane + 32*i] = acc[i];
    __syncthreads();
    if (warp) return;
    float top = lane < tile ? peaks[lane] : -CUDART_INF_F;
    for (int step = 16; step; step /= 2)
        top = fmaxf(top, __shfl_xor_sync(0xffffffff, top, step));
    float scale = lane < tile ? expf(peaks[lane] - top) : 0.f;
    sum = lane < tile ? scale * sums[lane] : 0.f;
    for (int step = 16; step; step /= 2) sum += __shfl_xor_sync(0xffffffff, sum, step);
    for (int i = 0; i < Dim / 32; ++i) {
        float total = 0;
        #pragma unroll
        for (int j = 0; j < tile; ++j)
            total += data[j][lane + 32*i] * __shfl_sync(0xffffffff, scale, j);
        output[base + 32*i] = total / sum;
    }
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
    detail::attend<Dim><<<dim3(tokens, q_heads), dim3(32, detail::attention_rows<Dim>), 0, stream>>>(
        positions, pages, width, query, k_pool, v_pool, kv_heads, output);
    return cudaGetLastError();
}
} // namespace muxrt::cuda
