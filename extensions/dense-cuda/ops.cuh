// BF16 and row-scaled INT8 weight / FP32 activation operators. No BLAS runtime required.
#pragma once
#include <cuda_bf16.h>
#include <type_traits>
#include "channel_prefill.cuh"
#include "frequency.hpp"
#include "prefill_tuning.cuh"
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

template<class T>
__global__ void pack(T* data) {
    __shared__ T tile[256];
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
template<unsigned Width, bool Packed, bool W8, unsigned Columns=0, bool Ordered=false>
__global__ void project(Projections group, const float* __restrict__ x, unsigned in, bool residual, bool carry=false) {
    if constexpr (Columns) in = Columns;
    unsigned row = blockIdx.x*4 + threadIdx.y;
    if (row >= group.channels()) return;
    auto [w, y, out, codes, scales] = group.locate(row);
    float sums[Width] = {};
    if constexpr (!W8) w += size_t(row)*in;
    if constexpr (Packed) {
        using Word = std::conditional_t<W8,uint2,uint4>;
        using Value = std::conditional_t<W8,signed char,Weight>;
        const auto* words = W8 ? reinterpret_cast<const Word*>(codes+size_t(row)*in)
                               : reinterpret_cast<const Word*>(w);
        #pragma unroll 2
        for (unsigned i = 0; i < in; i += 256) {
            const auto ptr = words+i/8+threadIdx.x;
            const Word word = Columns ? __ldcs(ptr) : *ptr;
            Value weights[8];
            memcpy(weights, &word, sizeof(word));
            #pragma unroll
            for (unsigned k = 0; k < 8; ++k) {
                const float a = float(weights[k]);
                #pragma unroll
                for (unsigned t = 0; t < Width; ++t)
                    sums[t] += a * x[t*in+i+(Ordered ? threadIdx.x*8+k : k*32+threadIdx.x)];
            }
        }
    } else {
        #pragma unroll 8
        for (unsigned i = threadIdx.x; i < in; i += 32) {
            const float a = W8 ? float(codes[size_t(row)*in+i]) : __bfloat162float(w[i]);
            #pragma unroll
            for (unsigned t = 0; t < Width; ++t) sums[t] += a * x[t*in+i];
        }
    }
    #pragma unroll
    for (unsigned t = 0; t < Width; ++t) {
        float sum = sum_warp(sums[t]);
        if constexpr (W8) sum *= scales[row];
        if (!threadIdx.x) {
            auto& dest = y[t*out+row];
            if constexpr (Ordered) {
                float value=float(B(sum));
                dest=residual ? value+(carry ? dest : float(B(dest))) : value;
            } else group.store(dest,sum,residual);
        }
    }
}

template<bool Packed, bool W8=false, bool Ordered=false>
inline void tiles(Projections group, const float* x, unsigned in,
                  unsigned count, bool residual, bool carry=false) {
    const unsigned blocks = (group.channels()+3)/4;
    // Decode reads the entire matrix once. For large, known strides the
    // streaming load policy keeps hot activations from competing with codes.
    if constexpr (Packed && W8) {
        if (count == 1) {
            switch (in) {
            case 2560: project<1,true,true,2560><<<blocks,dim3(32,4)>>>(group,x,in,residual); return;
            case 4096: project<1,true,true,4096><<<blocks,dim3(32,4)>>>(group,x,in,residual); return;
            case 9728: project<1,true,true,9728><<<blocks,dim3(32,4)>>>(group,x,in,residual); return;
            }
        }
    }
    // A shrinking four-session batch should still read each BF16 row
    // once when three inputs remain. Keep the ordered and W8 paths intact.
    if constexpr (!W8 && !Ordered) {
        if (count==3) {
            project<3,Packed,false><<<blocks,dim3(32,4)>>>(group,x,in,residual);
            return;
        }
    }
    while (count) {
        const unsigned width = count >= 8 ? 8 : count >= 4 ? 4 : count >= 2 ? 2 : 1;
        switch (width) {
        case 8: project<8,Packed,W8,0,Ordered><<<blocks,dim3(32,4)>>>(group,x,in,residual,carry); break;
        case 4: project<4,Packed,W8,0,Ordered><<<blocks,dim3(32,4)>>>(group,x,in,residual,carry); break;
        case 2: project<2,Packed,W8,0,Ordered><<<blocks,dim3(32,4)>>>(group,x,in,residual,carry); break;
        case 1: project<1,Packed,W8,0,Ordered><<<blocks,dim3(32,4)>>>(group,x,in,residual,carry); break;
        }
        count -= width;
        x += width*in;
        group.first.output += width*group.first.channels;
        if (group.second.output) group.second.output += width*group.second.channels;
        if (group.third.output) group.third.output += width*group.third.channels;
    }
}

inline constexpr unsigned scalar_limit = 16;

inline bool tensor_prefill(Projections group, unsigned in, unsigned count) {
    const unsigned alignment = group.first.channels | group.second.channels | group.third.channels;
    return count > scalar_limit && in%32 == 0 && alignment%64 == 0;
}

enum class PrefillVariant { Standard, FourWarps, Wide };

inline void project_packed(Projections group, const B* scratch, unsigned in, unsigned count,
                           bool residual, bool correct, PrefillVariant variant) {
    const dim3 grid((count+31)/32,group.channels()/64);
    if (group.first.codes) channel::launch(group,scratch,in,count,residual,variant==PrefillVariant::FourWarps);
    else if (variant==PrefillVariant::Wide && correct)
        prefill<true,false,true><<<dim3((count+15)/16,group.channels()/128),128>>>(
            group,scratch,in,count,residual);
    else if (correct) prefill<true><<<grid,128>>>(group,scratch,in,count,residual);
    else prefill<false><<<grid,128>>>(group,scratch,in,count,residual);
}

inline void linear(Projections group, const float* x, unsigned in, unsigned count,
                   bool residual = false, Weight* scratch = nullptr,
                   bool correct = true, PrefillVariant variant = PrefillVariant::Standard) {
    if (scratch && tensor_prefill(group,in,count)) {
        const unsigned padded=(count+31)/32*32*in;
        const unsigned blocks=(padded+255)/256;
        if (group.first.codes || correct) {
            if (packed(in)) split<true,true><<<blocks,256>>>(x,scratch,count*in,padded);
            else split<false,true><<<blocks,256>>>(x,scratch,count*in,padded);
        } else {
            if (packed(in)) split<true,false><<<blocks,256>>>(x,scratch,count*in,padded);
            else split<false,false><<<blocks,256>>>(x,scratch,count*in,padded);
        }
        project_packed(group,scratch,in,count,residual,correct,variant);
        return;
    }
    if (group.first.codes && packed(in)) tiles<true,true>(group,x,in,count,residual);
    else if (group.first.codes) tiles<false,true>(group,x,in,count,residual);
    else if (packed(in)) tiles<true>(group,x,in,count,residual);
    else tiles<false>(group,x,in,count,residual);
}

template<bool Correct, class Dispatch>
inline void bf16_mlp(Projections pair, Projections output, const B* scratch,
                     B* middle, unsigned h, unsigned inner, unsigned n, Dispatch dispatch) {
    dispatch(Site::GateUp,pair,[&](PrefillVariant variant) {
        if (variant==PrefillVariant::Wide && Correct)
            prefill<true,true,true><<<dim3((n+15)/16,inner/64),128>>>(pair,scratch,h,n,false,middle);
        else
            prefill<Correct,true><<<dim3((n+31)/32,inner/32),128>>>(pair,scratch,h,n,false,middle);
    });
    dispatch(Site::Down,output,[&](PrefillVariant variant) {
        project_packed(output,middle,inner,n,true,Correct,variant);
    });
}

inline void linear(Matrix w, const float* x, float* y, unsigned in, unsigned out,
                   unsigned count, bool residual = false, Weight* scratch = nullptr, bool correct = true) {
    linear({{w,y,out},{},{}},x,in,count,residual,scratch,correct);
}

template<class Output,bool Interleaved=false,bool Round=false>
__global__ void rms(const float* x, Matrix weight, Output* y, unsigned n, float eps) {
    x += blockIdx.x * n;
    y += Interleaved ? blockIdx.x : blockIdx.x*n;
    float sum = 0;
    for (unsigned d = threadIdx.x; d < n; d += blockDim.x) sum += x[d]*x[d];
    __shared__ float partial[32];
    sum = sum_warp(sum);
    if (!(threadIdx.x % 32)) partial[threadIdx.x/32] = sum;
    __syncthreads();
    float total = sum_warp(threadIdx.x % 32 < blockDim.x/32 ? partial[threadIdx.x % 32] : 0);
    float scale = rsqrtf(total/n + eps);
    for (unsigned d = threadIdx.x; d < n; d += blockDim.x) {
        const float v=x[d]*scale*__bfloat162float(weight[d]);
        y[Interleaved ? 4*d : d] = Round ? float(B(v)) : v;
    }
}

// The normalization producer can store [channel, request] directly.
// Each lane then reads four FP32 inputs with one aligned vector load.
// The k sequence and warp fold for each request match project<4,false>.
__global__ void project_four(Projections group,const float4* __restrict__ input,unsigned in) {
    unsigned row=blockIdx.x*blockDim.y+threadIdx.y;
    if (row>=group.channels()) return;
    auto [weight,out,stride,codes,scales]=group.locate(row);
    weight+=size_t(row)*in;
    float4 sum{};
    #pragma unroll 4
    for (unsigned i=threadIdx.x;i<in;i+=32) {
        const float4 x=input[i];
        const float a=float(weight[i]);
        sum.x+=a*x.x;
        sum.y+=a*x.y;
        sum.z+=a*x.z;
        sum.w+=a*x.w;
    }
    const float values[]={sum.x,sum.y,sum.z,sum.w};
    #pragma unroll
    for (unsigned i=0;i<4;++i) {
        float value=sum_warp(values[i]);
        if (!threadIdx.x) out[i*stride+row]=group.activation(value);
    }
}

inline bool normalized_four(Projections group,const float* input,Matrix norm,float* temp,
                            unsigned in,unsigned count,float eps) {
    if (count!=4 || packed(in) || group.first.codes || group.second.codes || group.third.codes ||
        reinterpret_cast<uintptr_t>(temp)%alignof(float4)) return false;
    if (group.bf16_activations) rms<float,true,true><<<4,256>>>(input,norm,temp,in,eps);
    else rms<float,true><<<4,256>>>(input,norm,temp,in,eps);
    project_four<<<(group.channels()+1)/2,dim3(32,2)>>>(
        group,reinterpret_cast<const float4*>(temp),in);
    return true;
}

// For common widths each thread can keep its columns and normalization
// weights in registers. Keep the same 256-thread summation order as rms.
template<int Items,bool Correct=false,bool Round=false,class Output>
__global__ void short_rms(const float* __restrict__ x, Matrix __restrict__ weight,
                          Output* __restrict__ y, float eps, unsigned rows=0) {
    constexpr bool pack=std::is_same_v<Output,B>;
    const unsigned plane=gridDim.x*256*Items;
    y += blockIdx.x*256*Items;
    if constexpr (pack) {
        if (blockIdx.x>=rows) {
            for (unsigned d=threadIdx.x;d<256*Items;d+=256) {
                y[d]=B(0.f);
                if constexpr (Correct) y[plane+d]=B(0.f);
            }
            return;
        }
    }
    x += blockIdx.x*256*Items;
    float sum=0;
    float values[Items];
    Weight factors[Items];
    #pragma unroll
    for (unsigned i=0;i<Items;++i) {
        unsigned d=i*256+threadIdx.x;
        values[i]=x[d];
        factors[i]=weight[d];
        sum += values[i]*values[i];
    }
    __shared__ float partial[8];
    sum = sum_warp(sum);
    if (!(threadIdx.x % 32)) partial[threadIdx.x/32] = sum;
    __syncthreads();
    float total = sum_warp(threadIdx.x % 32 < 8 ? partial[threadIdx.x%32] : 0);
    float scale = rsqrtf(total/(Items*256)+eps);
    if constexpr (pack) {
        // Keep the reduction order. A stride of 36 lets a warp read
        // four columns from each of eight rows without bank conflicts.
        __shared__ float tile[Items][8][36];
        const unsigned tid=threadIdx.x;
        #pragma unroll
        for (unsigned i=0;i<Items;++i)
            tile[i][tid/32][tid%32]=values[i]*scale*__bfloat162float(factors[i]);
        __syncthreads();
        #pragma unroll
        for (unsigned i=0;i<Items;++i) {
            const float v=tile[i][tid%8][tid/8];
            const unsigned d=i*256+tid;
            const B high=__float2bfloat16(v);
            y[d]=high;
            if constexpr (Correct) y[plane+d]=__float2bfloat16(v-__bfloat162float(high));
        }
    } else {
        #pragma unroll
        for (unsigned i=0;i<Items;++i)
            y[i*256+threadIdx.x]=Round ? float(B(values[i]*scale*float(factors[i])))
                                       : values[i]*scale*float(factors[i]);
    }
}

template<bool Round=false>
inline void normalize_as(const float* x, Matrix weight, float* y, unsigned n, unsigned rows, float eps) {
    switch(n) {
    case 1024: short_rms<4,false,Round><<<rows,256>>>(x,weight,y,eps); break;
    case 2048: short_rms<8,false,Round><<<rows,256>>>(x,weight,y,eps); break;
    case 2560: short_rms<10,false,Round><<<rows,256>>>(x,weight,y,eps); break;
    default: rms<float,false,Round><<<rows,256>>>(x,weight,y,n,eps);
    }
}

inline void normalize(const float* x, Matrix weight, float* y, unsigned n, unsigned rows,
                      float eps, bool round=false) {
    if (round) normalize_as<true>(x,weight,y,n,rows,eps);
    else normalize_as<false>(x,weight,y,n,rows,eps);
}

// The caller guarantees a width divisible by 256 and a whole tile
// of scratch per 32 rows. Other widths keep the existing two launches.
template<bool Correct>
inline void normalize_packed(const float* x, Matrix weight, B* out, float* temp,
                             unsigned width, unsigned rows, float eps) {
    const unsigned padded=(rows+31)/32*32;
    switch (width) {
    case 1024: short_rms<4,Correct><<<padded,256>>>(x,weight,out,eps,rows); break;
    case 2048: short_rms<8,Correct><<<padded,256>>>(x,weight,out,eps,rows); break;
    case 2560: short_rms<10,Correct><<<padded,256>>>(x,weight,out,eps,rows); break;
    default:
        normalize(x,weight,temp,width,rows,eps);
        split<true,Correct><<<padded*width/256,256>>>(temp,out,rows*width,padded*width);
    }
}

// Q and K have the same head size. Normalize both in the same launch
// as split-half rotation while retaining the original warp reduction order.
__global__ void prepare_heads(float* q, float* k, Matrix q_norm, Matrix k_norm,
                              const muxrt::cuda::Position* pos, unsigned heads,
                              float eps, float theta, bool round=false, FrequencyScaling frequencies={}) {
    const unsigned d = threadIdx.x, dim = blockDim.x;
    const bool query = blockIdx.y < heads;
    const unsigned stride = query ? heads : gridDim.y-heads;
    const unsigned head = query ? blockIdx.y : blockIdx.y-heads;
    float* x = (query ? q : k) + (blockIdx.x*stride+head)*dim;
    Matrix weight = query ? q_norm : k_norm;
    float value = x[d];
    __shared__ float data[128], partial[4];
    if (weight) {
        float sum = sum_warp(value*value);
        if (!(d%32)) partial[d/32] = sum;
        __syncthreads();
        float total = sum_warp(d%32 < dim/32 ? partial[d%32] : 0);
        value = value * rsqrtf(total/dim + eps) * __bfloat162float(weight[d]);
    }
    data[d] = round ? float(B(value)) : value;
    __syncthreads();
    const unsigned half_dim = dim/2;
    if (d < half_dim) {
        float s, c;
        sincosf(pos[blockIdx.x].index * frequencies.apply(powf(theta, -float(d)/half_dim)), &s, &c);
        const float a = data[d], b = data[d+half_dim];
        const float first=c*a-s*b, second=s*a+c*b;
        x[d] = round ? float(B(first)) : first;
        x[d+half_dim] = round ? float(B(second)) : second;
    }
}

__global__ void swiglu(float* gate, const float* up, unsigned n, bool round=false) {
    auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float value=(gate[i]/(1+expf(-gate[i])))*up[i];
        gate[i]=round ? float(B(value)) : value;
    }
}
} // namespace dense
