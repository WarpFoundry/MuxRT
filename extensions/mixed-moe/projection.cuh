#pragma once
#include "layout.hpp"
#include <muxrt/program_memory.hpp>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>

namespace mixed_moe {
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

class Upload {
    Buffer<uint8_t> bytes_;
    size_t capacity_, offset_=0;
    bool deferred_=false;
    std::vector<uint8_t>& staging_;
    const uint8_t* copy(const Tensor& t) {
        if (t.bytes>capacity_-offset_) throw std::length_error("projection storage exhausted");
        auto* out=bytes_.data()+offset_;
        if (deferred_) {
            t.read(staging_.data()+offset_,0,t.bytes);
            offset_+=t.bytes;
            return out;
        }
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
    // A small cache slot can stage all projections before one H2D transfer.
    // Keep large allocations on the bounded streaming path.
    const uint8_t* base() const { return bytes_.data(); }
    void restore(const std::vector<uint8_t>& packed) {
        if (packed.size()!=capacity_) throw std::logic_error("invalid packed slot");
        checked(cudaMemcpy(bytes_.data(),packed.data(),capacity_,cudaMemcpyHostToDevice));
    }
    void begin_slot() {
        offset_=0;
        deferred_=capacity_<=(8u<<20);
        if (deferred_) staging_.resize(capacity_);
    }
    void finish_slot() {
        if (offset_!=capacity_) throw std::logic_error("incomplete slot");
        if (deferred_) checked(cudaMemcpy(bytes_.data(),staging_.data(),offset_,cudaMemcpyHostToDevice));
        deferred_=false;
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
__device__ inline void dot_row(Projection p, const __nv_bfloat16* in, const float* rounded, float* out) {
    const unsigned row=blockIdx.x, tid=threadIdx.x;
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
template<Encoding kind,unsigned batch>
__global__ void tile_dot(Projection p,const __nv_bfloat16* in,const float* rounded,float* out) {
    unsigned offset=blockIdx.y*batch;
    if constexpr (kind==Encoding::MXFP8) rounded+=offset*p.cols;
    dot_row<kind,false,batch>(p,in+offset*p.cols,rounded,out+offset*p.rows);
}
template<Encoding kind>
inline void tile_project(Projection p,const __nv_bfloat16* in,float* out,float* scratch,unsigned rows) {
    if (p.encoding!=kind || !rows || rows>tile_rows) throw std::invalid_argument("invalid projection tile");
    if constexpr (kind==Encoding::MXFP8)
        mx_activation<<<(rows*p.cols+127)/128,128>>>(in,scratch,rows*p.cols);
    if (rows==tile_rows)
        tile_dot<kind,tile_rows><<<p.rows,128>>>(p,in,scratch,out);
    else tile_dot<kind,1><<<dim3(p.rows,rows),128>>>(p,in,scratch,out);
    checked(cudaGetLastError());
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
        matvec<Encoding::MXFP8><<<p.rows,128>>>(p,x,scratch,out);
    } else if (p.encoding==Encoding::NVFP4)
        matvec<Encoding::NVFP4><<<p.rows,128>>>(p,x,nullptr,out);
    else matvec<Encoding::BF16><<<p.rows,128>>>(p,x,nullptr,out);
    checked(cudaGetLastError());
}
} // namespace mixed_moe
