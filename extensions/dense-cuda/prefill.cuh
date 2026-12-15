// One block computes 64 tokens by 64 output channels. Stage activations
// in the same column order as the decode weights. Correct mode splits activations
// into BF16 high and residual terms, with both products accumulated in FP32.
#pragma once
#include <mma.h>
#include <cuda_pipeline.h>
#include <cuda_bf16.h>

namespace dense {
using B = __nv_bfloat16;

// Kernels can cover up to three projections of one input. Only the
// output channel coordinate is combined. Each tensor keeps its own stride.
struct Projection {
    const B* weight = nullptr;
    float* output = nullptr;
    unsigned channels = 0;
    const signed char* codes = nullptr;
    const float* scales = nullptr;
};
struct Projections {
    Projection first, second, third;

    __host__ __device__ unsigned channels() const {
        return first.channels + second.channels + third.channels;
    }
    __device__ Projection locate(unsigned& channel) const {
        if (channel < first.channels) return first;
        channel -= first.channels;
        if (channel < second.channels) return second;
        channel -= second.channels;
        return third;
    }
};

// Convert each activation once. The scratch allocation rounds up to a whole
// tile so the inner loop can issue aligned loads even on the final block.
template<bool Packed,bool Correct>
__global__ void split(const float* x, B* dest, unsigned size, unsigned padded) {
    const unsigned i = blockIdx.x*256 + threadIdx.x;
    if (i >= padded) return;
    float v = i < size ? x[i] : 0.f;
    const unsigned j = Packed ? i/256*256 + i%32*8 + i%256/32 : i;
    B high = __float2bfloat16(v);
    dest[j] = high;
    if constexpr (Correct) dest[padded+j] = __float2bfloat16(v-__bfloat162float(high));
}

template<bool Correct, bool W8=false>
__global__ void prefill(Projections group, const B* x,
                        unsigned in, unsigned count, bool residual) {
    using namespace nvcuda;
    // Visit adjacent token tiles for the same weights while they are hot in L2.
    const unsigned padded = (Correct ? gridDim.y : gridDim.x)*64*in;
    const unsigned row = (Correct ? blockIdx.y : blockIdx.x)*64;
    unsigned col = (Correct ? blockIdx.x : blockIdx.y)*64;
    const auto projection = group.locate(col);
    const auto w = projection.weight;
    const auto y = projection.output;
    const unsigned out = projection.channels;
    const unsigned warp = threadIdx.x/32;
    const unsigned m = (warp/2)*32, n = (warp%2)*32;
    wmma::fragment<wmma::accumulator,16,16,16,float> acc[2][2];
    for (auto& pair : acc)
        for (auto& item : pair) wmma::fill_fragment(item, 0.f);
    // Double buffer 32 input columns. All copies are aligned 16-byte
    // transactions. Commit an empty last group to drain the previous tile.
    constexpr unsigned pitch = 40;
    struct alignas(32) Stage {
        B high[64][pitch], low[Correct ? 64 : 2][pitch], weight[64][pitch];
    };
    __shared__ Stage stages[2];
    auto submit = [&](unsigned k) {
        if (k < in) {
            Stage& next = stages[k/32%2];
            const unsigned d = (threadIdx.x%4)*8;
            for (unsigned r=threadIdx.x/4; r<64; r+=32) {
                const auto a = x + (row+r)*in + k+d;
                __pipeline_memcpy_async(&next.high[r][d], a, 16);
                if constexpr (Correct) __pipeline_memcpy_async(&next.low[r][d], a+padded, 16);
                const auto offset = size_t(col+r)*in+k+d;
                if constexpr (W8) {
                    signed char codes[8];
                    memcpy(codes,projection.codes+offset,8);
                    #pragma unroll
                    for (unsigned i=0; i<8; ++i)
                        next.weight[r][d+i] = __int2bfloat16_rn(int(codes[i]));
                } else __pipeline_memcpy_async(&next.weight[r][d], w+offset, 16);
            }
        }
        __pipeline_commit();
    };
    submit(0);
    for (unsigned k=0; k<in; k+=32) {
        submit(k+32);
        __pipeline_wait_prior(1);
        __syncthreads();
        const Stage& current = stages[k/32%2];
        #pragma unroll
        for (int d=0; d<32; d+=16) {
            wmma::fragment<wmma::matrix_b,16,16,16,B,wmma::col_major> b[2];
            for (int j=0; j<2; ++j)
                wmma::load_matrix_sync(b[j], &current.weight[n+j*16][d], pitch);
            #pragma unroll
            for (int i=0; i<2; ++i) {
                wmma::fragment<wmma::matrix_a,16,16,16,B,wmma::row_major> a, correction;
                wmma::load_matrix_sync(a, &current.high[m+i*16][d], pitch);
                if constexpr (Correct) wmma::load_matrix_sync(correction, &current.low[m+i*16][d], pitch);
                for (int j=0; j<2; ++j) {
                    wmma::mma_sync(acc[i][j], a, b[j], acc[i][j]);
                    if constexpr (Correct) wmma::mma_sync(acc[i][j], correction, b[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }
    __shared__ __align__(32) float tile[4][16][16];
    for (int i=0; i<2; ++i) for (int j=0; j<2; ++j) {
        wmma::store_matrix_sync(&tile[warp][0][0], acc[i][j], 16, wmma::mem_row_major);
        __syncwarp();
        for (unsigned l=threadIdx.x%32; l<256; l+=32) {
            unsigned t = row+m+i*16+l/16;
            if (t<count) {
                float& dest = y[t*out+col+n+j*16+l%16];
                float v = tile[warp][l/16][l%16];
                if constexpr (W8) v *= projection.scales[col+n+j*16+l%16];
                dest = residual ? dest+v : v;
            }
        }
        __syncwarp();
    }
}
} // namespace dense
