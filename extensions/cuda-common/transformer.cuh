#pragma once
#include <cuda_fp16.h>
#include <mma.h>

namespace muxrt_cuda {
__global__ void layernorm(const half* x,half* y,const half* w,const half* b,int channels,float eps) {
    __shared__ float scratch[256];
    int i=threadIdx.x,offset=blockIdx.x*channels;
    float mean=0;
    for (int pass=0;pass<2;++pass) {
        float sum=0;
        for (int c=i;c<channels;c+=256) {
            float f=float(x[offset+c])-mean;
            sum+=pass ? f*f : f;
        }
        scratch[i]=sum;
        __syncthreads();
        for (int stride=128;stride;stride/=2) {
            if (i<stride) scratch[i]+=scratch[i+stride];
            __syncthreads();
        }
        if (!pass) mean=scratch[0]/channels;
        __syncthreads();
    }
    float inv=rsqrtf(scratch[0]/channels+eps);
    for (int c=i;c<channels;c+=256)
        y[offset+c]=__float2half((float(x[offset+c])-mean)*inv*float(w[c])+float(b[c]));
}

inline int blocks(int n) { return (n+255)/256; }

// One block computes a 64x64 tile of A B^T. For attention, z indexes
// independent heads. Each input row starts on a 16-byte boundary.
__global__ void product(const half* a,const half* b,half* dst,const half* bias,
                        int m,int n,int k,int lda,int ldb,int ldc,
                        int da,int db,int dc,float scale) {
    using namespace nvcuda;
    int h=blockIdx.z;
    a+=h*da; b+=h*db; dst+=h*dc;
    __shared__ __align__(32) half left[64][24],right[64][24];
    __shared__ __align__(32) float tile[4][256];
    int tid=threadIdx.x,warp=tid/32,lane=tid%32;
    int row=blockIdx.y*64,col=blockIdx.x*64;
    int u=warp/2*32,v=warp%2*32;
    wmma::fragment<wmma::accumulator,16,16,16,float> acc[2][2];
    for(int i=0;i<2;i++) for(int j=0;j<2;j++) wmma::fill_fragment(acc[i][j],0.f);
    for(int z=0;z<k;z+=16) {
        int r=tid/2,d=tid%2*8;
        int4 zero={};
        *reinterpret_cast<int4*>(&left[r][d])=row+r<m && z+d<k ?
            *reinterpret_cast<const int4*>(a+(row+r)*lda+z+d) : zero;
        *reinterpret_cast<int4*>(&right[r][d])=col+r<n && z+d<k ?
            *reinterpret_cast<const int4*>(b+(col+r)*ldb+z+d) : zero;
        __syncthreads();
        wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> x[2];
        wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> y[2];
        for(int i=0;i<2;i++) {
            wmma::load_matrix_sync(x[i],&left[u+i*16][0],24);
            wmma::load_matrix_sync(y[i],&right[v+i*16][0],24);
        }
        for(int i=0;i<2;i++) for(int j=0;j<2;j++)
            wmma::mma_sync(acc[i][j],x[i],y[j],acc[i][j]);
        __syncthreads();
    }
    for(int i=0;i<2;i++) for(int j=0;j<2;j++) {
        wmma::store_matrix_sync(tile[warp],acc[i][j],16,wmma::mem_row_major);
        __syncwarp();
        for(int p=lane;p<256;p+=32) {
            int r=row+u+i*16+p/16,c=col+v+j*16+p%16;
            if(r<m && c<n) dst[r*ldc+c]=__float2half(tile[warp][p]*scale+(bias?float(bias[c]):0.f));
        }
        __syncwarp();
    }
}

__device__ float reduce(float value,bool maximum=false) {
    __shared__ float buf[256];
    int t=threadIdx.x;
    buf[t]=value;
    __syncthreads();
    for(int k=128;k;k/=2) {
        if(t<k) buf[t]=maximum ? fmaxf(buf[t],buf[t+k]) : buf[t]+buf[t+k];
        __syncthreads();
    }
    float result=buf[0];
    __syncthreads();
    return result;
}

__global__ void softmax(half* x,int valid,int stride,const int* prefix=nullptr) {
    if(prefix) valid=stride=*prefix;
    x+=blockIdx.x*stride;
    float peak=-INFINITY;
    for(int i=threadIdx.x;i<valid;i+=256) peak=fmaxf(peak,float(x[i]));
    peak=reduce(peak,true);
    float sum=0;
    for(int i=threadIdx.x;i<valid;i+=256) sum+=expf(float(x[i])-peak);
    sum=reduce(sum);
    for(int i=threadIdx.x;i<stride;i+=256)
        x[i]=__float2half(i<valid ? expf(float(x[i])-peak)/sum : 0.f);
}

__global__ void transpose(const half* x,half* y,int valid,int stride,int c,int size) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i<size) y[i]=i%stride<valid ? x[(i/stride/c*valid+i%stride)*c+i/stride%c] : half(0);
}

__global__ void add(half* x,const half* y,int size,int period) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i<size) x[i]+=y[i%period];
}
} // namespace muxrt_cuda
