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

inline void short_bf16_product(const __nv_bfloat16* weights,const __nv_bfloat16* input,
                               __nv_bfloat16* output,int m,int n,int k,bool down=true) {
    if (n>256) short_bf16_tile<128,4,32,64>(weights,input,output,m,n,k);
    else if (down && n<=128) short_bf16_tile<32,5>(weights,input,output,m,n,k);
    else short_bf16_tile<64,4>(weights,input,output,m,n,k);
}
} // namespace muxrt::cuda
