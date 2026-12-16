#pragma once
#include <cuda_bf16.h>
#include <cutlass/gemm/device/gemm.h>
#include <stdexcept>

namespace muxrt::cuda {
// Column-major [m,n] output is row-major [tokens,channels] to the caller.
// All tiles use a full K reduction, without split-K or scratch.
template<int Tokens,int Stages,int Channels=64,int WarpTokens=32>
inline void short_bf16_tile(const __nv_bfloat16* weights,const __nv_bfloat16* input,
                               __nv_bfloat16* output,int m,int n,int k,int stride=0) {
    using namespace cutlass;
    using T=bfloat16_t;
    using C=layout::ColumnMajor;
    using Product=gemm::device::Gemm<T,layout::RowMajor,T,C,T,C,float,
        arch::OpClassTensorOp,arch::Sm80,
        gemm::GemmShape<Channels,Tokens,32>,gemm::GemmShape<32,WarpTokens,32>,gemm::GemmShape<16,8,16>,
        epilogue::thread::LinearCombination<T,8,float,float>,
        gemm::threadblock::GemmIdentityThreadblockSwizzle<>,Stages>;
    auto dst=reinterpret_cast<T*>(output);
    if (!stride) stride=m;
    typename Product::Arguments args({m,n,k},{reinterpret_cast<const T*>(weights),k},
        {reinterpret_cast<const T*>(input),k},{dst,stride},{dst,stride},{1.f,0.f});
    Product op;
    if(op(args,nullptr,cudaStreamPerThread)!=Status::kSuccess)
        throw std::runtime_error("short BF16 projection failed");
}

// The first half of a partial 64-token tile can leave a 64-token
// warp doing work for very few live rows. With many output channels
// there are enough blocks for the finer 32-token warp to stay busy.
constexpr bool short_bf16_fine_tail(int m,int n,int k) {
    return n>256 && m>k && (n-1)%64<32;
}

// For square and contracting projections keep the 64-token warp as
// the standard candidate. On partial tiles compare it with a 32-token
// warp instead of a square block. The last wave can then retire early
// without adding another timing slot or removing the cuBLAS fallback.
constexpr bool short_bf16_square_alternate(int m,int n,int k) {
    return n>256 && (m>k || (n-1)%64>=32);
}

inline void short_bf16_alternate(const __nv_bfloat16* weights,const __nv_bfloat16* input,
                                 __nv_bfloat16* output,int m,int n,int k) {
    if (short_bf16_square_alternate(m,n,k)) short_bf16_tile<64,4>(weights,input,output,m,n,k);
    else short_bf16_tile<128,3,32,32>(weights,input,output,m,n,k);
}

inline void short_bf16_product(const __nv_bfloat16* weights,const __nv_bfloat16* input,
                               __nv_bfloat16* output,int m,int n,int k,bool down=true) {
    if (short_bf16_fine_tail(m,n,k)) short_bf16_tile<128,3,32,32>(weights,input,output,m,n,k);
    else if (n>256) short_bf16_tile<128,4,32,64>(weights,input,output,m,n,k);
    else if (down && n<=128) short_bf16_tile<32,5>(weights,input,output,m,n,k);
    else short_bf16_tile<64,4>(weights,input,output,m,n,k);
}
} // namespace muxrt::cuda
