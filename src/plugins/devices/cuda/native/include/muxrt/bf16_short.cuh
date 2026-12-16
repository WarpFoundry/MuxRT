#pragma once
#include <cuda_bf16.h>
#include <cutlass/gemm/device/gemm.h>
#include <stdexcept>

namespace muxrt::cuda {
// Column-major [m,n] output is row-major [tokens,channels] to the caller.
// All tiles use a full K reduction, without split-K or scratch.
// CUTLASS implements column-major C by swapping operands and problem
// dimensions. Its unchanged threadblock M therefore indexes tokens.
template<int Channels,int Stages,int Tokens=64,int WarpChannels=32>
inline void short_bf16_tile(const __nv_bfloat16* weights,const __nv_bfloat16* input,
                               __nv_bfloat16* output,int m,int n,int k,int stride=0) {
    using namespace cutlass;
    using T=bfloat16_t;
    using C=layout::ColumnMajor;
    using Product=gemm::device::Gemm<T,layout::RowMajor,T,C,T,C,float,
        arch::OpClassTensorOp,arch::Sm80,
        gemm::GemmShape<Tokens,Channels,32>,gemm::GemmShape<32,WarpChannels,32>,gemm::GemmShape<16,8,16>,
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

// Bind the panel planner and launch to the same physical block shape.
template<int Tokens,int Channels,int Stages>
struct Bf16PanelTile {
    static constexpr unsigned tokens=Tokens,channels=Channels;
    static constexpr auto product=short_bf16_tile<Channels,Stages,Tokens,32>;
};
using TailPanel=Bf16PanelTile<32,128,3>;
using SquarePanel=Bf16PanelTile<64,64,4>;

// At a partial 64-token boundary try a 32-token block. On expanding
// projections use four warps to cover its 128 output channels.
constexpr bool short_bf16_fine_tail(int m,int n,int k) {
    return n>256 && m>k && (n-1)%64<32;
}

// On square and contracting projections with a short tail, compare
// two and four warps over the same block instead of a square block.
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
