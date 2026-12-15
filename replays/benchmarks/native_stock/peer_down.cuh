// One warp owns an output row and keeps the 32-lane FP32 reduction
// independent for each request.
template<unsigned K>
__global__ void peer_down(const B* w,const B* x,B* y,unsigned rows) {
    static_assert(K%32==0);
    const unsigned lane=threadIdx.x;
    w+=blockIdx.x*K;
    float a=0,b=0;
    #pragma unroll 16
    for(unsigned i=lane;i<K;i+=32) {
        float value=float(__ldcs(w+i));
        a=__fmaf_rn(value,float(x[i]),a);
        b=__fmaf_rn(value,float(x[K+i]),b);
    }
    #pragma unroll
    for(int step=16;step;step/=2) {
        a+=__shfl_xor_sync(0xffffffff,a,step);
        b+=__shfl_xor_sync(0xffffffff,b,step);
    }
    if(!lane) {
        y[blockIdx.x]=B(a);
        y[rows+blockIdx.x]=B(b);
    }
}
