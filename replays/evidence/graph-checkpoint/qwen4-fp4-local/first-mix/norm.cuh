// Diagnostic for four contiguous groups of 2048 BF16 values.
// One aligned vector per lane. Sum adjacent pairs before reducing
// neighbors, first within each warp and then over eight warp sums.
__global__ void paired_norm(const B* x,const float* weight,B* y,int width) {
    const int t=threadIdx.x, lane=t%32;
    const int col=blockIdx.x*width+8*t;
    const int offset=blockIdx.y*8192+col;
    B data[8];
    for(int i=0;i<8;++i)data[i]=x[offset+i];
    float sum=0.f;
    #pragma unroll
    for(int i=0;i<8;i+=2){
        const float a=float(data[i]),b=float(data[i+1]);
        sum+=a*a+b*b;
    }
    for(int d=1;d<32;d*=2)sum+=__shfl_xor_sync(0xffffffff,sum,d);
    __shared__ float partial[8];
    if(!lane)partial[t/32]=sum;
    __syncthreads();
    sum=lane<8 ? partial[lane] : 0.f;
    for(int d=1;d<8;d*=2)sum+=__shfl_xor_sync(0xffffffff,sum,d);
    float rms=__shfl_sync(0xffffffff,sum,0)/2048.f+1.e-6f;
    float scale;
    asm("rsqrt.approx.f32 %0,%1;" : "=f"(scale) : "f"(rms));
    #pragma unroll
    for(int i=0;i<8;++i)
        data[i]=__float2bfloat16(float(data[i])*scale*(1.f+weight[col+i]));
    for(int i=0;i<8;++i)y[offset+i]=data[i];
}
