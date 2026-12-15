// Positive summands allow FastTwoSum with the larger leading term first.
// Keep the low terms through both reduction levels and the reciprocal root.
namespace stable {
__device__ inline float2 merge(float2 a,float2 b) {
    float hi=fmaxf(a.x,b.x), lo=fminf(a.x,b.x);
    float sum=__fadd_rn(hi,lo);
    float error=__fadd_rn(__fsub_rn(hi,sum),lo);
    return make_float2(sum,__fadd_rn(error,__fadd_rn(a.y,b.y)));
}

template<unsigned First>
__device__ inline float2 reduce(float2 value) {
    #pragma unroll
    for (int delta=First; delta; delta/=2) {
        float x=__shfl_xor_sync(0xffffffff,value.x,delta);
        float y=__shfl_xor_sync(0xffffffff,value.y,delta);
        value=merge(value,make_float2(x,y));
    }
    return value;
}
} // namespace stable

// One 320-thread block consumes a complete 2560-channel row.
template<bool Post,bool Add=false,bool Pack=false>
__global__ void stable_rms(float* x,Matrix weight,B* y,float eps,const B* add=nullptr,float global=0.f) {
    const unsigned lane=threadIdx.x, d=lane*8, offset=blockIdx.x*2560+d;
    float values[8];
    auto src=reinterpret_cast<float4*>(x+offset);
    float4 lo=src[0],hi=src[1];
    memcpy(values,&lo,16);
    memcpy(values+4,&hi,16);
    if constexpr(Add) {
        B inc[8];
        uint4 word=*reinterpret_cast<const uint4*>(add+offset);
        memcpy(inc,&word,16);
        #pragma unroll
        for (int i=0;i<8;++i)
            values[i]=(Post ? bf(values[i]) : values[i])+float(inc[i]);
        memcpy(&lo,values,16);
        memcpy(&hi,values+4,16);
        src[0]=lo;
        src[1]=hi;
    }

    float2 terms[8];
    #pragma unroll
    for (int i=0;i<8;++i) {
        float v=values[i], square=__fmul_rn(v,v);
        terms[i]=make_float2(square,__fmaf_rn(v,v,-square));
    }
    #pragma unroll
    for (int step=4;step;step/=2) {
        #pragma unroll
        for (int i=0;i<step;++i) terms[i]=stable::merge(terms[i],terms[i+step]);
    }
    float2 sum=stable::reduce<16>(terms[0]);
    __shared__ float2 warp[10];
    if (lane%32==0) warp[lane/32]=sum;
    __syncthreads();
    sum=stable::reduce<8>(lane%16<10 ? warp[lane%16] : make_float2(0.f,0.f));
    float2 scale=refined_rms(sum.x,eps,sum.y);
    B weights[8],normalized[8];
    uint4 packed=*reinterpret_cast<const uint4*>(weight+d);
    memcpy(weights,&packed,16);
    #pragma unroll
    for (int i=0;i<8;++i) {
        float xw=values[i]*float(weights[i]);
        // Adding a zero correction can turn negative zero into positive
        // zero. E2M1 preserves this sign bit through packing.
        normalized[i]=B(copysignf(weighted(values[i],float(weights[i]),scale),xw));
    }
    if constexpr(Pack) return pack_norm(y,normalized,d,global);
    memcpy(&packed,normalized,16);
    *reinterpret_cast<uint4*>(y+offset)=packed;
}
