// Reuse each BF16 weight across two requests while preserving the
// independent 16-lane reduction trees of the single-request kernel.
template<unsigned K>
__global__ void peer_vector(const B* w,const B* x,B* y,unsigned rows) {
    static_assert(K%16==0);
    unsigned lane=threadIdx.x%16,row=blockIdx.x*2+threadIdx.x/16;
    w+=row*K;
    float a=0,b=0;
    #pragma unroll 16
    for(unsigned i=lane;i<K;i+=16) {
        float value=float(__ldcs(w+i));
        a=__fmaf_rn(value,float(x[i]),a);
        b=__fmaf_rn(value,float(x[K+i]),b);
    }
    #pragma unroll
    for(int step=8;step;step/=2) {
        a+=__shfl_xor_sync(0xffffffff,a,step);
        b+=__shfl_xor_sync(0xffffffff,b,step);
    }
    if(!lane) {
        y[row]=B(a);
        y[rows+row]=B(b);
    }
}
