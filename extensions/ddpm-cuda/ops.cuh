#pragma once
#include <cuda_runtime.h>
#include <stdexcept>

namespace ddpm {
inline void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

__device__ float silu(float x) { return x / (1.f + expf(-x)); }

// Each Z plane operates on one cursor's buffers. A single row has no
// dynamic lookup and passes only its own pointers as kernel arguments.
constexpr int max_rows=8;
template<class Row, int Count>
struct Requests {
    Row rows[Count];
    __device__ Row get() const { return rows[Count==1 ? 0 : blockIdx.z]; }
};

template<class Input>
struct Spatial {
    Input x;
    float* y;
    const float* extra; // Optional residual or per-channel time bias.
};

struct Attention {
    const float *q, *k, *v;
    float* y;
};

// CHW layout. Sampling convolutions use right/bottom zero padding only.
template<class Rows>
__global__ void unfold(const __grid_constant__ Rows rows, int side, int stride, int size) {
    auto [x,y,unused]=rows.get();
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= size) return;
    int width = side/stride, at = i/(width*width);
    int u = (i%width)*stride + at%3 - (stride==1);
    int v = (i/width%width)*stride + at/3%3 - (stride==1);
    y[i] = u<0 || u>=side || v<0 || v>=side ? 0 : x[(at/9*side+v)*side+u];
}

// A CHW channel join is two contiguous ranges in flattened element order.
struct ChannelView {
    const float *first, *second;
    int boundary;
    __device__ float operator[](int i) const {
        return i<boundary ? first[i] : second[i-boundary];
    }
};

// Each block forms a 64 x 32 tile of W[out,in] X[in,pixels].
template<class Input>
__device__ __forceinline__ void gemm_tile(const float* w, Input x, float* y, const float* bias,
                     int out, int in, int pixels, const float* skip, bool activate) {
    __shared__ float a[64][17], b[16][32];
    int col=blockIdx.x*32+threadIdx.x, row=blockIdx.y*64+threadIdx.y;
    float sum[8]={};
    for (int k=0; k<in; k+=16) {
        int tid=threadIdx.y*32+threadIdx.x;
        for (int i=tid; i<1024; i+=256) {
            int r=blockIdx.y*64+i/16;
            a[i/16][i%16] = r<out && k+i%16<in ? w[r*in+k+i%16] : 0;
        }
        for (int i=threadIdx.y; i<16; i+=8)
            b[i][threadIdx.x] = k+i<in && col<pixels ? x[(k+i)*pixels+col] : 0;
        __syncthreads();
        #pragma unroll
        for (int d=0; d<16; ++d)
            for (int j=0; j<8; ++j)
                sum[j] += a[threadIdx.y+8*j][d]*b[d][threadIdx.x];
        __syncthreads();
    }
    for (int j=0; j<8; ++j) {
        int r=row+j*8, i=r*pixels+col;
        if (r<out && col<pixels) {
            float v=sum[j]+bias[r];
            if (skip) v+=skip[i];
            y[i]=activate ? silu(v) : v;
        }
    }
}

__device__ float total(float v) {
    __shared__ float values[256];
    values[threadIdx.x]=v;
    __syncthreads();
    for (int n=128; n; n/=2) {
        if (threadIdx.x<n) values[threadIdx.x]+=values[threadIdx.x+n];
        __syncthreads();
    }
    float result=values[0];
    __syncthreads();
    return result;
}

template<class Rows>
__global__ void gemm(const float* w, const __grid_constant__ Rows rows, const float* bias,
                     int out, int in, int pixels, bool activate) {
    auto [x,y,skip]=rows.get();
    gemm_tile(w,x,y,bias,out,in,pixels,skip,activate);
}

template<class Rows>
__global__ void norm(const __grid_constant__ Rows rows, const float* gamma, const float* bias,
                     int count, int pixels, bool activate) {
    auto [x,y,time]=rows.get();
    int start=blockIdx.x*count;
    float sum=0;
    for (int i=start+threadIdx.x; i<start+count; i+=256) {
        float v=x[i]+(time ? time[i/pixels] : 0);
        y[i]=v;
        sum+=v;
    }
    float mean=total(sum)/count;
    sum=0;
    for (int i=start+threadIdx.x; i<start+count; i+=256) {
        float v=y[i]-mean;
        sum+=v*v;
    }
    float scale=rsqrtf(total(sum)/count+1e-6f);
    for (int i=start+threadIdx.x; i<start+count; i+=256) {
        float v=(y[i]-mean)*scale*gamma[i/pixels]+bias[i/pixels];
        y[i]=activate ? silu(v) : v;
    }
}

// The checkpoint uses one full-channel attention head.
template<class Rows>
__global__ void attend(const __grid_constant__ Rows rows, int pixels) {
    auto [q,k,v,y]=rows.get();
    __shared__ float prob[256];
    int t=threadIdx.x, r=blockIdx.x;
    float s=0;
    if (t<pixels) {
        for (int c=0; c<256; ++c) s+=q[c*pixels+r]*k[c*pixels+t];
        prob[t]=s/16.f;
    }
    __syncthreads();
    if (!t) {
        float peak=prob[0], sum=0;
        for (int j=1; j<pixels; ++j) peak=fmaxf(peak,prob[j]);
        for (int j=0; j<pixels; ++j) sum+=(prob[j]=expf(prob[j]-peak));
        for (int j=0; j<pixels; ++j) prob[j]/=sum;
    }
    __syncthreads();
    s=0;
    for (int j=0; j<pixels; ++j) s+=prob[j]*v[t*pixels+j];
    y[t*pixels+r]=s;
}

template<class Rows>
__global__ void nearest(const __grid_constant__ Rows rows, int side, int size) {
    auto [x,y,unused]=rows.get();
    int i=blockIdx.x*256+threadIdx.x;
    if (i<size) y[i]=x[(i/(4*side))*side+i%(2*side)/2];
}

__global__ void advance(const float* x, const float* noise, float* y, float alpha, float prev) {
    int i=blockIdx.x*256+threadIdx.x;
    float original=(x[i]-sqrtf(1-alpha)*noise[i])/sqrtf(alpha);
    y[i]=sqrtf(prev)*fminf(1,fmaxf(-1,original))+sqrtf(1-prev)*noise[i];
}
} // namespace ddpm
