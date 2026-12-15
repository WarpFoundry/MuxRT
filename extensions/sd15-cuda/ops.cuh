#pragma once
#include "clip.cuh"

namespace sd15::ops {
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

// Latent projections have only four input channels.
__global__ void small(const half* a,const half* b,half* dst,const half* bias,int size,int n,int k) {
    int idx=blockIdx.x*256+threadIdx.x;
    if(idx>=size) return;
    float sum=float(bias[idx%n]);
    for(int d=0;d<k;++d) sum+=float(a[idx/n*k+d])*float(b[idx%n*k+d]);
    dst[idx]=__float2half(sum);
}

__global__ void reorder(const half* src,half* dst,int in,int size) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i<size) dst[i]=src[i/(9*in)*(9*in)+i%in*9+i/in%9];
}

template<int width>
__global__ void patches(const half* x,half* y,int c,int side,int stride,int start,int size) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=size) return;
    int step=c/width,at=i/step,p=start+at/9,d=side/stride;
    int r=(p/d%d)*stride+at/3%3-1,s=(p%d)*stride+at%3-1;
    int j=((p/(d*d)*side+r)*side+s)*step+i%step;
    using Vec=typename std::conditional<width==8,int4,int2>::type;
    reinterpret_cast<Vec*>(y)[i]=r>=0 && r<side && s>=0 && s<side ?
        reinterpret_cast<const Vec*>(x)[j] : Vec{};
}

__global__ void up(const half* x,half* y,int c,int side,int size) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=size) return;
    int p=i/c;
    int old=(p/(side*2)/2)*side+(p%(side*2))/2;
    y[i]=x[old*c+i%c];
}

__global__ void concat(const half* a,const half* b,half* y,int ca,int cb,int size) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=size) return;
    int p=i/(ca+cb),c=i%(ca+cb);
    y[i]=c<ca ? a[p*ca+c] : b[p*cb+c-ca];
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

__global__ void group(const half* x,half* y,const half* w,const half* b,
                      int pixels,int c,float eps,bool activate) {
    int g=c/32,start=blockIdx.x/32*pixels*c+blockIdx.x%32*g;
    float mean=0,inv=0;
    for(int pass=0;pass<2;pass++) {
        float sum=0;
        for(int i=threadIdx.x;i<pixels*g;i+=256) {
            float v=float(x[start+i/g*c+i%g])-mean;
            sum+=pass ? v*v : v;
        }
        float value=reduce(sum)/(pixels*g);
        if(pass) inv=rsqrtf(value+eps);
        else mean=value;
    }
    for(int i=threadIdx.x;i<pixels*g;i+=256) {
        int idx=start+i/g*c+i%g;
        float v=(float(x[idx])-mean)*inv*float(w[idx%c])+float(b[idx%c]);
        y[idx]=__float2half(activate ? v/(1.f+expf(-v)) : v);
    }
}

__global__ void softmax(half* x,int valid,int stride) {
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
__global__ void silu(half* x,int size) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i<size) {float v=x[i];x[i]=__float2half(v/(1.f+expf(-v)));}
}
__global__ void geglu(const half* x,half* y,int c,int size) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=size) return;
    int j=i/c*2*c+i%c;
    float v=x[j+c];
    y[i]=__float2half(float(x[j])*v*0.5f*(1.f+erff(v*0.70710678f)));
}
}
