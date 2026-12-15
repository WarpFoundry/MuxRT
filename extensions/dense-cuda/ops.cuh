// Generic BF16 weight / FP32 activation operators. No BLAS runtime required.
#pragma once
#include <cuda_bf16.h>
#include <muxrt/paged_attention.cuh>

namespace dense {
using Weight = __nv_bfloat16;
using Matrix = const Weight*;

inline void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

__device__ float sum_warp(float x) {
    for (int n = 16; n; n /= 2) x += __shfl_xor_sync(0xffffffff, x, n);
    return x;
}

__global__ void embed(Matrix table, const int* tokens, float* x, unsigned hidden) {
    size_t row = blockIdx.x;
    for (unsigned i = threadIdx.x; i < hidden; i += blockDim.x)
        x[row*hidden+i] = __bfloat162float(table[size_t(tokens[row])*hidden+i]);
}

// Each warp loads a row once for up to four input tokens.
__global__ void project(Matrix w, const float* x, float* y, unsigned in, unsigned out,
                        unsigned count, bool residual) {
    unsigned row = blockIdx.x * 4 + threadIdx.y;
    if (row >= out) return;
    float sums[4] = {};
    for (unsigned i = threadIdx.x; i < in; i += 32) {
        float a = __bfloat162float(w[size_t(row)*in+i]);
        for (unsigned t = 0; t < 4 && blockIdx.y*4+t < count; ++t)
            sums[t] += a * x[(blockIdx.y*4+t)*in+i];
    }
    for (unsigned t = 0; t < 4 && blockIdx.y*4+t < count; ++t) {
        float sum = sum_warp(sums[t]);
        if (!threadIdx.x) {
            auto& dest = y[(blockIdx.y*4+t)*out+row];
            dest = residual ? sum + dest : sum;
        }
    }
}

inline void linear(Matrix w, const float* x, float* y, unsigned in, unsigned out,
                   unsigned count, bool residual = false) {
    project<<<dim3((out+3)/4, (count+3)/4), dim3(32,4)>>>(w,x,y,in,out,count,residual);
}

__global__ void rms(const float* x, Matrix weight, float* y, unsigned n, float eps) {
    x += blockIdx.x * n;
    y += blockIdx.x * n;
    float sum = 0;
    for (unsigned d = threadIdx.x; d < n; d += blockDim.x) sum += x[d]*x[d];
    __shared__ float partial[32];
    sum = sum_warp(sum);
    if (!(threadIdx.x % 32)) partial[threadIdx.x/32] = sum;
    __syncthreads();
    float total = sum_warp(threadIdx.x % 32 < blockDim.x/32 ? partial[threadIdx.x % 32] : 0);
    float scale = rsqrtf(total/n + eps);
    for (unsigned d = threadIdx.x; d < n; d += blockDim.x)
        y[d] = x[d] * scale * __bfloat162float(weight[d]);
}

__global__ void rotate(float* x, const muxrt::cuda::Position* pos, float theta) {
    const unsigned d = threadIdx.x, half_dim = blockDim.x;
    x += (blockIdx.x*gridDim.y + blockIdx.y)*half_dim*2;
    float s, c;
    sincosf(pos[blockIdx.x].index * powf(theta, -float(d)/half_dim), &s, &c);
    const float a = x[d], b = x[d+half_dim];
    x[d] = c*a - s*b;
    x[d+half_dim] = s*a + c*b;
}

__global__ void swiglu(float* gate, const float* up, unsigned n) {
    auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) gate[i] = (gate[i] / (1 + expf(-gate[i]))) * up[i];
}
} // namespace dense
