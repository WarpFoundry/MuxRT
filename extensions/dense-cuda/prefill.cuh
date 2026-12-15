// One block computes 64 tokens by 64 output channels. Stage activations
// in the same column order as the decode weights. Split FP32 activations
// into BF16 high and residual terms, with both products accumulated in FP32.
#pragma once
#include <mma.h>
#include <cuda_bf16.h>

namespace dense {
template<bool Packed>
__global__ void prefill(const __nv_bfloat16* w, const float* x, float* y,
                        unsigned in, unsigned out, unsigned count, bool residual) {
    using namespace nvcuda;
    using B = __nv_bfloat16;
    constexpr unsigned stride = 40;
    __shared__ __align__(32) B high[64][stride], low[64][stride], weights[64][stride];
    const unsigned row = blockIdx.y*64, col = blockIdx.x*64;
    const unsigned warp = threadIdx.x/32;
    const unsigned m = (warp/2)*32, n = (warp%2)*32;
    wmma::fragment<wmma::accumulator,16,16,16,float> acc[2][2];
    for (auto& pair : acc)
        for (auto& item : pair) wmma::fill_fragment(item, 0.f);
    for (unsigned k=0; k<in; k+=32) {
        #pragma unroll
        for (unsigned r=threadIdx.x/4; r<64; r+=32) {
            const unsigned d = (threadIdx.x%4)*8;
            *reinterpret_cast<uint4*>(&weights[r][d]) =
                *reinterpret_cast<const uint4*>(w + size_t(col+r)*in + k+d);
        }
        #pragma unroll
        for (unsigned r=warp; r<64; r+=4) {
            unsigned d = threadIdx.x%32;
            const unsigned i = k+d;
            const unsigned src = Packed ? i/256*256 + i%8*32 + i%256/8 : i;
            const float v = row+r<count ? x[(row+r)*in+src] : 0.f;
            const B a = __float2bfloat16(v);
            high[r][d] = a;
            low[r][d] = __float2bfloat16(v - __bfloat162float(a));
        }
        __syncthreads();
        #pragma unroll
        for (int d=0; d<32; d+=16) {
            wmma::fragment<wmma::matrix_b,16,16,16,B,wmma::col_major> b[2];
            for (int j=0; j<2; ++j)
                wmma::load_matrix_sync(b[j], &weights[n+j*16][d], stride);
            #pragma unroll
            for (int i=0; i<2; ++i) {
                wmma::fragment<wmma::matrix_a,16,16,16,B,wmma::row_major> a, correction;
                wmma::load_matrix_sync(a, &high[m+i*16][d], stride);
                wmma::load_matrix_sync(correction, &low[m+i*16][d], stride);
                for (int j=0; j<2; ++j) {
                    wmma::mma_sync(acc[i][j], a, b[j], acc[i][j]);
                    wmma::mma_sync(acc[i][j], correction, b[j], acc[i][j]);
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
                dest = residual ? dest+v : v;
            }
        }
        __syncwarp();
    }
}
} // namespace dense
