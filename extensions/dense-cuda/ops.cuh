// Generic BF16 weight / FP32 activation operators. No BLAS runtime required.
#pragma once
#include <cuda_bf16.h>
#include "prefill.cuh"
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

// Transpose each 8 x 32 tile in place at load time. The k-th weight
// consumed by lane l is still column 32*k+l, preserving the FP32 reduction.
__host__ __device__ constexpr bool packed(unsigned columns) { return columns % 256 == 0; }

__global__ void pack(Weight* data) {
    __shared__ Weight tile[256];
    const unsigned i = threadIdx.x;
    data += size_t(blockIdx.x)*256;
    tile[i] = data[i];
    __syncthreads();
    data[i] = tile[(i%8)*32 + i/8];
}

__global__ void embed(Matrix table, const int* tokens, float* x, unsigned hidden) {
    const size_t row = blockIdx.x;
    table += size_t(tokens[row])*hidden;
    for (unsigned i = threadIdx.x; i < hidden; i += blockDim.x) {
        const unsigned dest = packed(hidden) ? i/256*256 + i%8*32 + i%256/8 : i;
        x[row*hidden+dest] = __bfloat162float(table[i]);
    }
}

// A warp loads one output row for all input tokens in this tile.
template<unsigned Width, bool Packed>
__global__ void project(Matrix __restrict__ w, const float* __restrict__ x, float* y,
                        unsigned in, unsigned out, bool residual) {
    const unsigned row = blockIdx.x*4 + threadIdx.y;
    if (row >= out) return;
    float sums[Width] = {};
    w += size_t(row)*in;
    if constexpr (Packed) {
        const auto* words = reinterpret_cast<const uint4*>(w);
        #pragma unroll 2
        for (unsigned i = 0; i < in; i += 256) {
            const uint4 word = words[i/8 + threadIdx.x];
            Weight weights[8];
            memcpy(weights, &word, sizeof(word));
            #pragma unroll
            for (unsigned k = 0; k < 8; ++k) {
                const float a = __bfloat162float(weights[k]);
                #pragma unroll
                for (unsigned t = 0; t < Width; ++t)
                    sums[t] += a * x[t*in+i+k*32+threadIdx.x];
            }
        }
    } else {
        #pragma unroll 8
        for (unsigned i = threadIdx.x; i < in; i += 32) {
            const float a = __bfloat162float(w[i]);
            #pragma unroll
            for (unsigned t = 0; t < Width; ++t) sums[t] += a * x[t*in+i];
        }
    }
    #pragma unroll
    for (unsigned t = 0; t < Width; ++t) {
        const float sum = sum_warp(sums[t]);
        if (!threadIdx.x) {
            auto& dest = y[t*out+row];
            dest = residual ? sum + dest : sum;
        }
    }
}

template<bool Packed>
inline void tiles(Matrix w, const float* x, float* y, unsigned in, unsigned out,
                  unsigned count, bool residual) {
    const unsigned blocks = (out+3)/4;
    while (count) {
        const unsigned width = count >= 8 ? 8 : count >= 4 ? 4 : count >= 2 ? 2 : 1;
        switch (width) {
        case 8: project<8,Packed><<<blocks,dim3(32,4)>>>(w,x,y,in,out,residual); break;
        case 4: project<4,Packed><<<blocks,dim3(32,4)>>>(w,x,y,in,out,residual); break;
        case 2: project<2,Packed><<<blocks,dim3(32,4)>>>(w,x,y,in,out,residual); break;
        case 1: project<1,Packed><<<blocks,dim3(32,4)>>>(w,x,y,in,out,residual); break;
        }
        count -= width;
        x += width*in;
        y += width*out;
    }
}

inline void linear(Matrix w, const float* x, float* y, unsigned in, unsigned out,
                   unsigned count, bool residual = false, Weight* scratch = nullptr) {
    if (scratch && count > 16 && in%32 == 0 && out%64 == 0) {
        dim3 grid(out/64, (count+63)/64);
        const unsigned padded = grid.y*64*in;
        if (packed(in)) split<true><<<(padded+255)/256,256>>>(x,scratch,count*in,padded);
        else split<false><<<(padded+255)/256,256>>>(x,scratch,count*in,padded);
        prefill<<<grid,128>>>(w,scratch,y,in,out,count,residual);
        return;
    }
    if (packed(in)) tiles<true>(w,x,y,in,out,count,residual);
    else tiles<false>(w,x,y,in,out,count,residual);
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
