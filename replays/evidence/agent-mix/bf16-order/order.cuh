#pragma once
namespace dense {
__global__ void grouped_rms(const float* x,Matrix weight,float* y,float eps) {
    unsigned lane=threadIdx.x;
    unsigned d=lane*8;
    unsigned offset=blockIdx.x*2560+d;
    float v[8]={};
    if (d<2560) {
        #pragma unroll
        for (int i=0;i<8;++i) v[i]=x[offset+i];
    }
    float a[8];
    #pragma unroll
    for (int i=0;i<8;++i) a[i]=__fmul_rn(v[i],v[i]);
    #pragma unroll
    for(int step : {2,4,1}) {
        #pragma unroll
        for (int i=0;i<8;++i) if(!(i&step)) a[i]+=a[i+step];
    }
    float total=a[0];
    #pragma unroll
    for(int step=16;step;step/=2) total+=__shfl_xor_sync(0xffffffff,total,step);
    __shared__ float sums[16];
    if (lane%32==0) sums[lane/32]=total;
    __syncthreads();
    total=sums[lane%16];
    #pragma unroll
    for(int step=8;step;step/=2) total+=__shfl_xor_sync(0xffffffff,total,step);
    float scale=rsqrtf(__fdividef(total,2560.f)+eps);
    if (d<2560) {
        #pragma unroll
        for (int i=0;i<8;++i)
            y[offset+i]=bf(v[i]*scale*__bfloat162float(weight[d+i]));
    }
}
__global__ void post_rms(const float* x,Matrix weight,float* y,float eps) {
    const unsigned d=threadIdx.x*4;
    x+=blockIdx.x*2560;
    y+=blockIdx.x*2560;
    float a[4];
    #pragma unroll
    for(int i=0;i<4;++i) {
        float first=x[d+i],second=x[d+i+1024];
        float sum=__fmaf_rn(first,first,__fmul_rn(second,second));
        if(d<512) {
            float last=x[d+i+2048];
            sum=__fmaf_rn(last,last,sum);
        }
        a[i]=sum;
    }
    float total=(a[0]+a[2])+(a[1]+a[3]);
    #pragma unroll
    for(int step=16;step;step/=2) total+=__shfl_xor_sync(0xffffffff,total,step);
    __shared__ float sums[8];
    if (threadIdx.x%32==0) sums[threadIdx.x/32]=total;
    __syncthreads();
    total=sums[threadIdx.x%8];
    #pragma unroll
    for(int step=4;step;step/=2) total+=__shfl_xor_sync(0xffffffff,total,step);
    float scale=rsqrtf(__fdividef(total,2560.f)+eps);
    #pragma unroll
    for (int j=0;j<3;++j) for(int i=0;i<4;++i) {
        unsigned t=j*1024+d+i;
        if(t<2560) y[t]=bf(x[t]*scale*__bfloat162float(weight[t]));
    }
}
} // namespace dense
