// Consume each cached tile once for both independent gate/up vectors.
template<unsigned K,unsigned Rows>
__global__ void peer_gate(const unsigned* packed,const B* original,const B* x,B* y) {
    static_assert(K%16==0 && Rows%64==0);
    unsigned lane=threadIdx.x%32,c=lane%4,g=lane/4;
    unsigned warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    unsigned row=warp*16+g;
    auto source=reinterpret_cast<const unsigned*>(original);
    float acc[2][4][2]={};
    #pragma unroll 4
    for(unsigned i=0;i<K/16;++i) {
        auto a=muxrt::cuda::bf16_pair::load<K,Rows>(packed,source,warp,row,lane,i);
        #pragma unroll
        for(int j=0;j<4;++j) {
            __nv_bfloat162 b;
            memcpy(&b,&a.x[j],4);
            float2 w=__bfloat1622float2(b);
            #pragma unroll
            for(int r=0;r<2;++r) {
                auto v=__bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(x+r*K)[i*8+c+j/2*4]);
                acc[r][j][0]=__fmaf_rn(w.x,v.x,acc[r][j][0]);
                acc[r][j][1]=__fmaf_rn(w.y,v.y,acc[r][j][1]);
            }
        }
    }
    #pragma unroll
    for(int r=0;r<2;++r) {
        #pragma unroll
        for(int j=0;j<2;++j) {
            float a=acc[r][j][0]+acc[r][j+2][0], b=acc[r][j][1]+acc[r][j+2][1];
            #pragma unroll
            for(int step=2;step;step/=2) {
                a+=__shfl_xor_sync(0xffffffff,a,step);
                b+=__shfl_xor_sync(0xffffffff,b,step);
            }
            if(!c) y[r*Rows+row+j*8]=B(a+b);
        }
    }
}
