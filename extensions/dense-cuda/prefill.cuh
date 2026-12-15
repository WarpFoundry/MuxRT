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

// Given 0x43XX43YY, clear each sign bit of the INT8 codes XX and YY
// to obtain two BF16 values in [128,255].
// The mantissa contributes [0,127]. Subtract 128 for positive
// codes or 256 for negative ones, recovering both signed bytes exactly.
__device__ inline unsigned expand_pair(unsigned bytes) {
    const auto values = bytes & 0xff7fff7fu;
    const auto bias = bytes & 0xff80ff80u;
    __nv_bfloat162 a,b;
    memcpy(&a,&values,4);
    memcpy(&b,&bias,4);
    auto difference = __hsub2(a,b);
    unsigned out;
    memcpy(&out,&difference,4);
    return out;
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
    // Double buffer 32 columns. Each copy uses aligned 8-byte or 16-byte
    // transactions. Commit an empty last group to drain the previous tile.
    constexpr unsigned pitch = 40;
    struct alignas(32) Stage {
        B high[64][pitch], low[Correct ? 64 : 2][pitch], weight[64][pitch];
    };
    __shared__ Stage stages[2];
    __shared__ __align__(16) signed char codes[2][W8 ? 64 : 1][pitch];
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
                    __pipeline_memcpy_async(&codes[k/32%2][r][d],projection.codes+offset,8);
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
        Stage& current = stages[k/32%2];
        if constexpr (W8) {
            // Expand only the ready stage. The next tile can still be
            // in flight while these values feed the current MMA.
            const unsigned c = (threadIdx.x%4)*8;
            #pragma unroll
            for (unsigned r=threadIdx.x/4; r<64; r+=32) {
                const uint2 word = *reinterpret_cast<const uint2*>(&codes[k/32%2][r][c]);
                const auto vector = make_uint4(
                    expand_pair(__byte_perm(word.x,0x43,0x4140)),
                    expand_pair(__byte_perm(word.x,0x43,0x4342)),
                    expand_pair(__byte_perm(word.y,0x43,0x4140)),
                    expand_pair(__byte_perm(word.y,0x43,0x4342)));
                *reinterpret_cast<uint4*>(&current.weight[r][c]) = vector;
            }
            __syncthreads();
        }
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
