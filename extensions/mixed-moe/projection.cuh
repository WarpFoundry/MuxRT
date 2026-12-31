#pragma once
#ifdef MUXRT_EXPERIMENTAL_MATRIX
#include "matrix/prepare.cuh"
#endif
#include "layout.hpp"
#include <muxrt/program_memory.hpp>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#if __has_include(<cuda_fp4.h>)
#include <cuda_fp4.h>
#endif
#include <cuda_runtime.h>
#include <cmath>

namespace mixed_moe {
// Keep each reduction order fixed across prompt, tail and decode grants.
#ifdef MUXRT_UNIFORM_MATRIX
#ifndef MUXRT_EXPERIMENTAL_MATRIX
#error "uniform reductions require matrix execution"
#endif
inline constexpr bool uniform_matrix=true;
#else
inline constexpr bool uniform_matrix=false;
#endif
inline void checked(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

// Only active during construction on the worker thread. The fixed pool
// owns all borrowed allocations until worker teardown.
class LoadMemory {
    inline static thread_local muxrt::ProgramMemory* current_=nullptr;
public:
    explicit LoadMemory(muxrt::ProgramMemory& pool) {
        if (current_) throw std::logic_error("nested fixed load");
        current_=&pool;
    }
    LoadMemory(const LoadMemory&)=delete;
    ~LoadMemory() { current_=nullptr; }
    static muxrt::ProgramMemory* current() { return current_; }
};

template<class T> class Buffer {
    T* data_ = nullptr;
    bool owned_=true;
public:
    explicit Buffer(size_t count) {
        if (!count || count>SIZE_MAX/sizeof(T)) throw std::length_error("invalid device buffer");
        if (auto* pool=LoadMemory::current()) {
            data_=static_cast<T*>(pool->take(count*sizeof(T),"mixed decoder"));
            owned_=false;
        } else checked(cudaMalloc(&data_,count*sizeof(T)));
    }
    ~Buffer() { if (owned_) cudaFree(data_); }
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    T* data() const { return data_; }
};

// All formats are the checkpoint's original row-major bytes.
enum class Encoding { BF16, NVFP4, MXFP8 };
struct Projection {
    const uint8_t *values, *scales;
    unsigned rows, cols;
    Encoding encoding;
    float global;
    float input_gain=0;
};

// A provisional image has a single owner on each side. Each lane swaps
// one disjoint vector. The caller must finish the exchange before sharing
// either image with the CPU or the asynchronous restore queue.
static __global__ void exchange_vectors(uint4* resident,uint4* mapped,size_t count) {
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i>=count) return;
    uint4 a=resident[i],b=mapped[i];
    resident[i]=b;
    mapped[i]=a;
}

class Upload {
    Buffer<uint8_t> bytes_;
    size_t capacity_, offset_=0;
    std::vector<uint8_t>& staging_;
    const uint8_t* copy(const Tensor& t) {
        if (t.bytes>capacity_-offset_) throw std::length_error("projection storage exhausted");
        auto* out=bytes_.data()+offset_;
        for (size_t start=0;start<t.bytes;) {
            auto n=std::min<size_t>(8u<<20,t.bytes-start);
            staging_.resize(n);
            t.read(staging_.data(),start,n);
            checked(cudaMemcpy(out+start,staging_.data(),n,cudaMemcpyHostToDevice));
            start+=n;
        }
        offset_+=t.bytes;
        return out;
    }
public:
    Upload(size_t capacity, std::vector<uint8_t>& staging): bytes_(capacity), capacity_(capacity), staging_(staging) {}
    // Keep large allocations on the bounded streaming path.
    const uint8_t* base() const { return bytes_.data(); }
    bool exchange_pinned(uint8_t* host,size_t bytes) {
        if (bytes!=capacity_) throw std::logic_error("invalid exchange size");
        if (bytes%sizeof(uint4) || reinterpret_cast<uintptr_t>(bytes_.data())%alignof(uint4)) return false;
        cudaPointerAttributes attributes{};
        checked(cudaPointerGetAttributes(&attributes,host));
        auto mapped=static_cast<uint4*>(attributes.devicePointer);
        if (attributes.type!=cudaMemoryTypeHost || !mapped ||
            reinterpret_cast<uintptr_t>(mapped)%alignof(uint4)) return false;
        size_t count=bytes/sizeof(uint4);
        exchange_vectors<<<(count+255)/256,256>>>(reinterpret_cast<uint4*>(bytes_.data()),mapped,count);
        checked(cudaGetLastError());
        checked(cudaStreamSynchronize(cudaStreamPerThread));
        return true;
    }
    template<class Bytes>
    void restore(const Bytes& packed,cudaStream_t stream=nullptr) {
        if (packed.size()!=capacity_) throw std::logic_error("invalid packed slot");
        if (stream) checked(cudaMemcpyAsync(bytes_.data(),packed.data(),capacity_,cudaMemcpyHostToDevice,stream));
        else checked(cudaMemcpy(bytes_.data(),packed.data(),capacity_,cudaMemcpyHostToDevice));
    }
    void begin_slot() {
        offset_=0;
    }
    void finish_slot() {
        if (offset_!=capacity_) throw std::logic_error("incomplete slot");
    }
    template<class T> const T* parameter(const Tensor& t,const std::vector<size_t>& shape) {
        static_assert(std::is_same_v<T,float> || std::is_same_v<T,__nv_bfloat16>);
        if (t.shape!=shape || t.dtype!=(sizeof(T)==4 ? "F32" : "BF16") || offset_%alignof(T))
            throw std::invalid_argument("invalid parameter layout");
        return reinterpret_cast<const T*>(copy(t));
    }
    Projection dense(const Tensor& t, unsigned rows, unsigned cols) {
        if (t.dtype!="BF16" || t.shape!=std::vector<size_t>{rows,cols} || offset_%2)
            throw std::invalid_argument("expected BF16 projection");
        return {copy(t),nullptr,rows,cols,Encoding::BF16,1.f};
    }
    Projection mixed(const Matrix& m, unsigned rows, unsigned cols, Encoding kind) {
        return read_mixed(m,rows,cols,kind,[this](const Tensor& t){ return copy(t); });
    }
    template<class Copy>
    static Projection read_mixed(const Matrix& m,unsigned rows,unsigned cols,Encoding kind,Copy copy) {
        if (m.weight->shape[0]!=rows || m.columns!=cols || kind==Encoding::BF16 ||
            (kind==Encoding::NVFP4)!=(m.global!=nullptr))
            throw std::invalid_argument("wrong packed projection");
        float scale=1;
        if (m.global) m.global->read(&scale,0,sizeof(scale));
        if (!(scale>0 && std::isfinite(scale))) throw std::invalid_argument("invalid global scale");
        float gain=0;
        if (kind==Encoding::NVFP4 && m.input) {
            m.input->read(&gain,0,sizeof(gain));
            gain=1.f/gain;
            if (!(gain>0 && std::isfinite(gain))) throw std::invalid_argument("invalid input scale");
        }
        return {copy(*m.weight),copy(*m.blocks),rows,cols,kind,scale,gain};
    }
};

__device__ inline float e4m3(uint8_t raw) {
    __nv_fp8_e4m3 v;
    v.__x=raw;
    return float(v);
}

// Both E8M0 block scales and FP32 use bias 127. The smallest factor
// (2^-127) is a representable subnormal. Preserve the old exponent-128
// behavior for the reserved byte, even for zero. Round before any FMA.
__device__ inline float mx_scale(float x,unsigned biased) {
    if (biased==255) return __fmul_rn(x+x,0x1p127f);
    return __fmul_rn(x,__uint_as_float(max(biased<<23,1u<<22)));
}

__device__ inline float e2m1(unsigned nibble) {
    const float mag[8]={0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f};
    float x=mag[nibble&7];
    return nibble&8 ? -x : x;
}

// Shared MXFP8 projections round activations in groups of 32.
__global__ void mx_activation(const __nv_bfloat16* x, float* y, unsigned n) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    float v=float(x[i]), peak=fabsf(v);
    for (int d=16; d; d/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,d));
    int exponent=peak==0 ? 0 : max(-127,min(127,int(ceilf(log2f(peak/448.f)))));
    __nv_fp8_e4m3 code(ldexpf(v,-exponent));
    y[i]=ldexpf(float(code),exponent);
}

// Keep the E4M3 factor in the dot product and apply the global gain once.
// Midpoints round to the even E2M1 code, including the subnormal boundary.
__device__ inline float nv_round(float v,float gain) {
    float a=fabsf(v),peak=a;
    for (int d=8;d;d/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,d,16));
    float scale=float(__nv_fp8_e4m3(fminf(448.f,peak*gain/6.f)));
    float unit=scale/gain;
    unsigned code=(a>unit*.25f)+(a>=unit*.75f)+(a>unit*1.25f)+(a>=unit*1.75f)
                 +(a>unit*2.5f)+(a>=unit*3.5f)+(a>unit*5.f);
    return scale==0 ? 0.f : copysignf(e2m1(code)*scale,v);
}
__global__ void nv_activation(const __nv_bfloat16* x,float* y,unsigned n,float gain) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) y[i]=nv_round(float(x[i]),gain);
}

template<Encoding kind,bool a4=false,unsigned batch=1>
__device__ inline void dot_row(Projection p, const __nv_bfloat16* in, const float* rounded, float* out,unsigned row=blockIdx.x) {
    const unsigned tid=threadIdx.x;
    float sum[batch]={};
    for (unsigned j=tid;j<p.cols;j+=blockDim.x) {
        size_t i=size_t(row)*p.cols+j;
        float w;
        if constexpr (kind==Encoding::BF16)
            w=float(reinterpret_cast<const __nv_bfloat16*>(p.values)[i]);
        if constexpr (kind==Encoding::NVFP4) {
            auto code=p.values[i/2]>>((i%2)*4);
            w=float(__float2bfloat16(e2m1(code)*e4m3(p.scales[i/16])));
        }
        if constexpr (kind==Encoding::MXFP8)
            w=ldexpf(e4m3(p.values[i]),int(p.scales[i/32])-127);
        #pragma unroll
        for (unsigned b=0;b<batch;++b) {
            unsigned index=b*p.cols+j;
            sum[b]=fmaf(w,(kind==Encoding::MXFP8 || a4) ? rounded[index] : float(in[index]),sum[b]);
        }
    }
    __shared__ float partial[batch][4];
    #pragma unroll
    for (unsigned b=0;b<batch;++b) {
        for (int d=16;d;d/=2) sum[b]+=__shfl_down_sync(0xffffffff,sum[b],d);
        if (tid%32==0) partial[b][tid/32]=sum[b];
    }
    __syncthreads();
    if (tid<batch) {
        auto v=partial[tid];
        out[tid*p.rows+row]=((v[0]+v[1])+(v[2]+v[3]))*p.global;
    }
}

// Four consecutive columns per lane preserve the 128-column stride
// of dot_row. Each group of eight lanes represents one original warp.
__device__ inline float4 aligned_bf_quad(const __nv_bfloat16* ptr) {
    auto bits=*reinterpret_cast<const uint2*>(ptr);
    return {__uint_as_float(bits.x<<16),__uint_as_float(bits.x&0xffff0000u),
            __uint_as_float(bits.y<<16),__uint_as_float(bits.y&0xffff0000u)};
}
__device__ inline float4 bf_quad(const __nv_bfloat16* ptr) {
    if (reinterpret_cast<uintptr_t>(ptr)%8)
        return {float(ptr[0]),float(ptr[1]),float(ptr[2]),float(ptr[3])};
    return aligned_bf_quad(ptr);
}

template<Encoding kind,bool packed=false>
__device__ inline float4 weight_quad(Projection p,size_t i) {
    if constexpr (kind==Encoding::BF16)
        return bf_quad(reinterpret_cast<const __nv_bfloat16*>(p.values)+i);
    if constexpr (kind==Encoding::MXFP8) {
        __nv_fp8x4_e4m3 v;
        auto ptr=p.values+i;
        if (reinterpret_cast<uintptr_t>(ptr)%4) {
            // Preserve byte loads even when the compiler sees a packed
            // destination and an aligned vector load in the other branch.
            const volatile uint8_t* b=ptr;
            v.__x=unsigned(b[0])|(unsigned(b[1])<<8)|(unsigned(b[2])<<16)|(unsigned(b[3])<<24);
        } else v.__x=*reinterpret_cast<const unsigned*>(ptr);
        auto a=static_cast<float4>(v);
        int exp=int(p.scales[i/32])-127;
        return {ldexpf(a.x,exp),ldexpf(a.y,exp),ldexpf(a.z,exp),ldexpf(a.w,exp)};
    }
    if constexpr (kind==Encoding::NVFP4) {
        auto ptr=p.values+i/2;
#if __has_include(<cuda_fp4.h>) && __CUDA_ARCH__ >= 1000
        __nv_fp4x4_e2m1 v;
        if (!packed && reinterpret_cast<uintptr_t>(ptr)%2) {
            const volatile uint8_t* b=ptr;
            v.__x=unsigned(b[0])|(unsigned(b[1])<<8);
        } else v.__x=*reinterpret_cast<const unsigned short*>(ptr);
        if constexpr (packed) {
            // E2M1 times E4M3 has at most six significant bits. All nonzero
            // magnitudes are normal in half (2^-10 through 2688). Apply the
            // scale to pairs before widening for the original FP32 dot product.
            __half scale=__nv_cvt_fp8_to_halfraw(p.scales[i/16],__NV_E4M3);
            auto pair=__half2half2(scale);
            __half2 lo=__nv_cvt_fp4x2_to_halfraw2(uint8_t(v.__x),__NV_E2M1);
            __half2 hi=__nv_cvt_fp4x2_to_halfraw2(uint8_t(v.__x>>8),__NV_E2M1);
            auto a=__half22float2(__hmul2(lo,pair));
            auto b=__half22float2(__hmul2(hi,pair));
            return {a.x,a.y,b.x,b.y};
        }
        auto a=static_cast<float4>(v);
#else
        float4 a={e2m1(ptr[0]),e2m1(ptr[0]>>4),e2m1(ptr[1]),e2m1(ptr[1]>>4)};
#endif
        float scale=e4m3(p.scales[i/16]);
        // E2M1 times E4M3 needs at most six significant bits. Every
        // nonzero finite product lies in [2^-10, 2688] in magnitude,
        // so the scalar BF16 rounding is exact for every valid code.
        return {a.x*scale,a.y*scale,a.z*scale,a.w*scale};
    }
}

constexpr unsigned warps_per_block=4;
inline unsigned quad_grid(unsigned rows) { return (rows+warps_per_block-1)/warps_per_block; }
__device__ inline float quad_total(float4 s,int distance=4) {
    for (int d=distance;d;d/=2) {
        s.x+=__shfl_down_sync(0xffffffff,s.x,d,8);
        s.y+=__shfl_down_sync(0xffffffff,s.y,d,8);
        s.z+=__shfl_down_sync(0xffffffff,s.z,d,8);
        s.w+=__shfl_down_sync(0xffffffff,s.w,d,8);
    }
    float total=(s.x+s.z)+(s.y+s.w);
    total+=__shfl_down_sync(0xffffffff,total,8);
    total+=__shfl_down_sync(0xffffffff,total,16);
    return total;
}

template<Encoding kind,bool a4=false>
__device__ inline void dot_quad(Projection p,const __nv_bfloat16* in,const float* rounded,float* out,
                                unsigned block=blockIdx.x) {
    const unsigned row=block*warps_per_block+threadIdx.x/32;
    if (row>=p.rows) return;
    const unsigned lane=threadIdx.x%32;
    float4 s={};
    for (unsigned j=lane*4;j<p.cols;j+=128) {
        auto w=weight_quad<kind>(p,size_t(row)*p.cols+j);
        float4 a;
        if constexpr (kind==Encoding::MXFP8 || a4)
            a=*reinterpret_cast<const float4*>(rounded+j);
        else a=bf_quad(in+j);
        s.x=fmaf(w.x,a.x,s.x);
        s.y=fmaf(w.y,a.y,s.y);
        s.z=fmaf(w.z,a.z,s.z);
        s.w=fmaf(w.w,a.w,s.w);
    }
    float total=quad_total(s);
    if (!lane) out[row]=total*p.global;
}

template<Encoding kind,bool a4=false>
__global__ void matvec(Projection p, const __nv_bfloat16* in, const float* rounded, float* out) {
    if constexpr (kind==Encoding::BF16) {
        in+=size_t(blockIdx.y)*p.cols;
        out+=size_t(blockIdx.y)*p.rows;
    }
    dot_row<kind,a4>(p,in,rounded,out);
}

// Reuse each decoded weight across a full tile. Keep the original
// per-token FMA and warp reduction order, including on a short tail.
constexpr unsigned tile_rows=8;
constexpr unsigned grid_rows=512;
inline unsigned grid_capacity(size_t available) {
    return unsigned(std::min<size_t>(grid_rows,available))/tile_rows*tile_rows;
}
inline unsigned projection_span(unsigned remaining,unsigned capacity) {
    auto n=std::min(remaining,capacity);
    return n<tile_rows ? n : n-n%tile_rows;
}
inline bool valid_span(unsigned n) {
    return n && n<=grid_rows && (n<tile_rows || n%tile_rows==0);
}
// Keep adjacent columns in separate FMA chains for both dense encodings.
template<Encoding kind,unsigned batch=tile_rows,unsigned fixed_cols=0>
__device__ inline void paired_channels(Projection p,const __nv_bfloat16* in,const float* rounded,float* out,unsigned block) {
    unsigned tid=threadIdx.x,first=block*4;
    // A known row stride lets the compiler fold the offsets for all
    // four channels. Keep the same 128 chains and reduction tree.
    if constexpr (fixed_cols) p.cols=fixed_cols;
    static_assert(batch==tile_rows || batch==2*tile_rows);
    constexpr unsigned outputs=4*batch;
    float2 sums[outputs]={};
    #pragma unroll (fixed_cols ? 2 : 1)
    for (unsigned j=tid*2;j<p.cols;j+=128) {
        float2 x[batch];
        #pragma unroll
        for (unsigned b=0;b<batch;++b)
            if constexpr (kind==Encoding::BF16)
                x[b]=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(in+size_t(b)*p.cols+j));
            else x[b]=*reinterpret_cast<const float2*>(rounded+size_t(b)*p.cols+j);
        #pragma unroll
        for (unsigned c=0;c<4;++c) {
            size_t i=size_t(first+c)*p.cols+j;
            float2 pair;
            if constexpr (kind==Encoding::BF16) {
                pair=__bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(p.values)[i/2]);
            } else {
                __nv_fp8x2_e4m3 v;
                v.__x=*reinterpret_cast<const unsigned short*>(p.values+i);
                pair=static_cast<float2>(v);
                auto scale=p.scales[i/32];
                pair={mx_scale(pair.x,scale),mx_scale(pair.y,scale)};
            }
            #pragma unroll
            for (unsigned t=0;t<batch;++t) {
                auto& s=sums[t*4+c];
                s.x=fmaf(pair.x,x[t].x,s.x);
                s.y=fmaf(pair.y,x[t].y,s.y);
            }
        }
    }
    // Reduce sets of 16 outputs per half warp. The final addition
    // combines the adjacent column chains in the original order.
    __shared__ float partial[4][outputs];
    #pragma unroll
    for (unsigned set=0;set<outputs;set+=16) {
        #pragma unroll
        for (unsigned d=8;d;d/=2) {
            #pragma unroll
            for (unsigned i=0;i<d;++i) {
                float2 lo=sums[set+i],hi=sums[set+i+d];
                float2 send=(tid&d) ? lo : hi, keep=(tid&d) ? hi : lo;
                sums[set+i]={keep.x+__shfl_xor_sync(0xffffffff,send.x,d),
                             keep.y+__shfl_xor_sync(0xffffffff,send.y,d)};
            }
        }
        partial[tid/16][set+tid%16]=sums[set].x+sums[set].y;
    }
    __syncthreads();
    if (tid<outputs) {
        float total=(partial[0][tid]+partial[1][tid])+(partial[2][tid]+partial[3][tid]);
        out[(tid/4)*p.rows+first+tid%4]=total*p.global;
    }
}
// All wide targets in a joint launch share the same block size.
inline unsigned channel_threads(Projection p,const float* scratch,const __nv_bfloat16* in) {
    if (p.encoding==Encoding::BF16)
        return p.cols%2==0 && reinterpret_cast<uintptr_t>(in)%4==0 &&
               reinterpret_cast<uintptr_t>(p.values)%4==0 ? 64 : 128;
    return p.encoding==Encoding::MXFP8 && p.cols%32==0 &&
           reinterpret_cast<uintptr_t>(scratch)%8==0 && reinterpret_cast<uintptr_t>(p.values)%2==0 ? 64 : 128;
}
// Reuse each input across several output channels as well as sharing
// each decoded weight across the input tile. Keep the 128 independent
// column chains and the two-stage reduction of dot_row unchanged.
template<Encoding kind,unsigned channels>
__device__ inline void channel_block(Projection p,const __nv_bfloat16* in,const float* rounded,float* out,unsigned block) {
    if constexpr ((kind==Encoding::MXFP8 || kind==Encoding::BF16) && channels==4) {
        if (blockDim.x==64) {
            paired_channels<kind>(p,in,rounded,out,block);
            return;
        }
    }
    const unsigned first=block*channels,tid=threadIdx.x;
    float sum[channels][tile_rows]={};
    for (unsigned j=tid;j<p.cols;j+=128) {
        float x[tile_rows];
        #pragma unroll
        for (unsigned b=0;b<tile_rows;++b) {
            unsigned k=b*p.cols+j;
            if constexpr (kind==Encoding::MXFP8) x[b]=rounded[k];
            else x[b]=float(in[k]);
        }
        #pragma unroll
        for (unsigned c=0;c<channels;++c) {
            size_t i=size_t(first+c)*p.cols+j;
            float w;
            if constexpr (kind==Encoding::MXFP8)
                w=mx_scale(e4m3(p.values[i]),p.scales[i/32]);
            else w=float(reinterpret_cast<const __nv_bfloat16*>(p.values)[i]);
            #pragma unroll
            for (unsigned b=0;b<tile_rows;++b) sum[c][b]=fmaf(w,x[b],sum[c][b]);
        }
    }
    // Fold 32 outputs together. At each stage the lane keeps the half
    // matching its bit and sends the other half to its XOR partner.
    // The surviving sums follow the same 16,8,4,2,1 tree as dot_row.
    static_assert(channels*tile_rows==32);
    float values[32];
    #pragma unroll
    for (unsigned i=0;i<32;++i) values[i]=sum[i%channels][i/channels];
    #pragma unroll
    for (unsigned d=16;d;d/=2) {
        #pragma unroll
        for (unsigned i=0;i<d;++i) {
            float lo=values[i],hi=values[i+d];
            float peer=__shfl_xor_sync(0xffffffff,(tid&d) ? lo : hi,d);
            values[i]=((tid&d) ? hi : lo)+peer;
        }
    }
    __shared__ float partial[4][32];
    partial[tid/32][tid%32]=values[0];
    __syncthreads();
    if (tid<channels*tile_rows) {
        float total=(partial[0][tid]+partial[1][tid])+(partial[2][tid]+partial[3][tid]);
        out[(tid/channels)*p.rows+first+tid%channels]=total*p.global;
    }
}
template<Encoding kind,unsigned channels,unsigned batch=tile_rows,unsigned fixed_cols=0>
__global__ void channel_tile(Projection p,const __nv_bfloat16* in,const float* rounded,float* out) {
    unsigned offset=blockIdx.y*batch;
    if constexpr (fixed_cols) p.cols=fixed_cols;
    if constexpr (kind==Encoding::MXFP8) rounded+=offset*p.cols;
    if constexpr (batch!=tile_rows || fixed_cols)
        paired_channels<kind,batch,fixed_cols>(p,in+offset*p.cols,rounded,out+offset*p.rows,blockIdx.x);
    else channel_block<kind,channels>(p,in+offset*p.cols,rounded,out+offset*p.rows,blockIdx.x);
}
__host__ __device__ inline bool wide_tile(Projection p) {
    return p.rows>=(p.encoding==Encoding::BF16 ? 256 : 512) && p.rows%4==0;
}
template<Encoding kind,unsigned batch>
__global__ void tile_dot(Projection p,const __nv_bfloat16* in,const float* rounded,float* out) {
    unsigned offset=blockIdx.y*batch;
    if constexpr (kind==Encoding::MXFP8) rounded+=offset*p.cols;
    if constexpr (batch==1) dot_quad<kind>(p,in+offset*p.cols,rounded,out+offset*p.rows);
    else dot_row<kind,false,batch>(p,in+offset*p.cols,rounded,out+offset*p.rows);
}
template<Encoding kind>
inline void prepared_project(Projection p,const __nv_bfloat16* in,float* out,float* scratch,unsigned rows) {
    // Specialize the common output and mixer strides only on complete,
    // aligned spans. The generic grid still handles arbitrary dimensions.
    constexpr unsigned stride=kind==Encoding::MXFP8 ? 4096 : 256;
    const bool paired=rows>=2*tile_rows && rows%(2*tile_rows)==0 &&
                      wide_tile(p) && channel_threads(p,scratch,in)==64;
    if (paired && p.cols==stride)
        channel_tile<kind,4,2*tile_rows,stride><<<dim3(p.rows/4,rows/(2*tile_rows)),64>>>(p,in,scratch,out);
    else if (paired && kind==Encoding::MXFP8 && rows>2*tile_rows)
        channel_tile<kind,4,2*tile_rows><<<dim3(p.rows/4,rows/(2*tile_rows)),64>>>(p,in,scratch,out);
    else if (rows>=tile_rows && wide_tile(p))
        channel_tile<kind,4><<<dim3(p.rows/4,rows/tile_rows),channel_threads(p,scratch,in)>>>(p,in,scratch,out);
    else if (rows>=tile_rows)
        tile_dot<kind,tile_rows><<<dim3(p.rows,rows/tile_rows),128>>>(p,in,scratch,out);
    else if (p.cols%4==0)
        tile_dot<kind,1><<<dim3(quad_grid(p.rows),rows),128>>>(p,in,scratch,out);
    else matvec<kind><<<dim3(p.rows,rows),128>>>(p,in,scratch,out);
    checked(cudaGetLastError());
}
#ifdef MUXRT_EXPERIMENTAL_MATRIX
#include "matrix/mx_span.cuh"
#endif

template<Encoding kind>
inline void tile_project(Projection p,const __nv_bfloat16* in,float* out,float* scratch,unsigned rows) {
    if (p.encoding!=kind || !valid_span(rows)) throw std::invalid_argument("invalid projection tile");
#ifdef MUXRT_EXPERIMENTAL_MATRIX
    if constexpr (kind==Encoding::MXFP8) {
        if ((uniform_matrix || rows>=128) && mx_span::eligible(p))
            return mx_span::apply(p,mx_span::pack(in,scratch,rows*p.cols),out,rows);
    }
#endif
    if constexpr (kind==Encoding::MXFP8)
        mx_activation<<<(rows*p.cols+127)/128,128>>>(in,scratch,rows*p.cols);
    prepared_project<kind>(p,in,out,scratch,rows);
}

// Independent projections with the same input share one rounding pass.
// Group blocks by reduction layout without packing or moving weights.
struct Target { Projection p; float* out; };
template<unsigned N> struct Fanout { Target items[N]; };

template<Encoding kind,unsigned N>
__global__ void joint_project(const __grid_constant__ Fanout<N> group,const __nv_bfloat16* in,
                              const float* rounded) {
    unsigned block=blockIdx.x;
    for (unsigned i=0;i<N;++i) {
        auto t=group.items[i];
        unsigned blocks=(t.p.rows+warps_per_block-1)/warps_per_block;
        if (block<blocks) {
            unsigned offset=blockIdx.y*t.p.cols;
            if constexpr (kind==Encoding::MXFP8) rounded+=offset;
            dot_quad<kind>(t.p,in+offset,rounded,t.out+blockIdx.y*t.p.rows,block);
            return;
        }
        block-=blocks;
    }
}

// Full tiles use distinct grids for scalar and four-channel blocks.
// Keep the scalar register footprint independent of the wide reduction.
template<Encoding kind,bool wide,unsigned N,unsigned fixed_cols=0>
__global__ void joint_tile(const __grid_constant__ Fanout<N> group,const __nv_bfloat16* in,
                           const float* rounded) {
    unsigned block=blockIdx.x;
    #pragma unroll
    for (unsigned i=0;i<N;++i) {
        const auto& t=group.items[i];
        if (wide_tile(t.p)!=wide) continue;
        unsigned blocks=wide ? t.p.rows/4 : t.p.rows;
        if (block<blocks) {
            unsigned offset=blockIdx.y*tile_rows;
            unsigned cols=fixed_cols ? fixed_cols : t.p.cols;
            if constexpr (kind==Encoding::MXFP8) rounded+=offset*cols;
            auto dst=t.out+offset*t.p.rows;
            in+=offset*cols;
            if constexpr (fixed_cols) paired_channels<kind,tile_rows,fixed_cols>(t.p,in,rounded,dst,block);
            else if constexpr (wide) channel_block<kind,4>(t.p,in,rounded,dst,block);
            else dot_row<kind,false,tile_rows>(t.p,in,rounded,dst,block);
            return;
        }
        block-=blocks;
    }
}

template<Encoding kind,unsigned N>
inline void fanout(const __nv_bfloat16* in,float* scratch,unsigned rows,const Target (&targets)[N]) {
    static_assert(kind==Encoding::BF16 || kind==Encoding::MXFP8);
    unsigned cols=targets[0].p.cols,blocks=0,wide=0,threads=64;
    Fanout<N> group;
    for (unsigned i=0;i<N;++i) {
        auto t=targets[i];
        if (t.p.encoding!=kind || t.p.cols!=cols || !valid_span(rows))
            throw std::invalid_argument("incompatible projection group");
        group.items[i]=t;
        if (rows<tile_rows) blocks+=quad_grid(t.p.rows);
        else if (wide_tile(t.p)) {
            wide+=t.p.rows/4;
            threads=std::max(threads,channel_threads(t.p,scratch,in));
        }
        else blocks+=t.p.rows;
    }
#ifdef MUXRT_EXPERIMENTAL_MATRIX
    if constexpr (kind==Encoding::MXFP8) {
        bool aligned=true;
        for (auto t:targets) aligned &=mx_span::eligible(t.p);
        if ((uniform_matrix || rows>=128) && aligned) {
            auto packed=mx_span::pack(in,scratch,rows*cols);
            if (uniform_matrix && cols==2048) return mx_span::dispatch_2048(group,packed,rows);
            for (auto t:targets) mx_span::apply(t.p,packed,t.out,rows);
            return;
        }
    }
#endif
    if constexpr (kind==Encoding::MXFP8)
        mx_activation<<<(rows*cols+127)/128,128>>>(in,scratch,rows*cols);
    if (rows>=tile_rows) {
        if (blocks) joint_tile<kind,false><<<dim3(blocks,rows/tile_rows),128>>>(group,in,scratch);
        if (wide) {
            // Reuse decoded weights across two full tiles on long aligned
            // spans. All targets still share one activation rounding pass.
            constexpr unsigned stride=kind==Encoding::MXFP8 ? 2048 : 8192;
            constexpr unsigned batch=2*tile_rows;
            if (threads==64 && cols==stride && rows>=128 && rows%batch==0) {
                for (auto t:targets) if (wide_tile(t.p))
                    channel_tile<kind,4,batch,stride><<<dim3(t.p.rows/4,rows/batch),64>>>(t.p,in,scratch,t.out);
                checked(cudaGetLastError());
                return;
            }
            dim3 grid(wide,rows/tile_rows);
            if (threads==64 && cols==2048)
                joint_tile<kind,true,N,2048><<<grid,64>>>(group,in,scratch);
            else if (kind==Encoding::BF16 && threads==64 && cols==8192)
                joint_tile<kind,true,N,8192><<<grid,64>>>(group,in,scratch);
            else joint_tile<kind,true><<<grid,threads>>>(group,in,scratch);
        }
        checked(cudaGetLastError());
    } else if (cols%4) {
        for (auto t:targets) prepared_project<kind>(t.p,in,t.out,scratch,rows);
    } else {
        joint_project<kind><<<dim3(blocks,rows),128>>>(group,in,scratch);
        checked(cudaGetLastError());
    }
}

inline void project_a4(Projection p,const __nv_bfloat16* x,float* out,float* scratch) {
    if (p.encoding!=Encoding::NVFP4 || !(p.input_gain>0))
        throw std::invalid_argument("A4 requires calibrated NVFP4");
    nv_activation<<<(p.cols+127)/128,128>>>(x,scratch,p.cols,p.input_gain);
    p.global/=p.input_gain;
    matvec<Encoding::NVFP4,true><<<p.rows,128>>>(p,nullptr,scratch,out);
    checked(cudaGetLastError());
}

inline void project(Projection p, const __nv_bfloat16* x, float* out, float* scratch) {
    if (p.encoding==Encoding::MXFP8) {
        mx_activation<<<(p.cols+127)/128,128>>>(x,scratch,p.cols);
        tile_dot<Encoding::MXFP8,1><<<quad_grid(p.rows),128>>>(p,x,scratch,out);
    } else if (p.encoding==Encoding::NVFP4)
        matvec<Encoding::NVFP4><<<p.rows,128>>>(p,x,nullptr,out);
    else matvec<Encoding::BF16><<<p.rows,128>>>(p,x,nullptr,out);
    checked(cudaGetLastError());
}
} // namespace mixed_moe
