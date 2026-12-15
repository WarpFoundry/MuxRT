// Probe-only FP32 correction. Track the division and reciprocal root
// residuals separately, then apply a relative correction at the output.
__device__ inline float2 refined_rms(float total,float eps,float low=0.f) {
    const float mean=__fmaf_rn(total,1.f/2560.f,eps);
    const float r=rsqrtf(mean);
    const float product=__fmul_rn(mean,r);
    const float remainder=__fmaf_rn(-mean,r,product);
    const float error=__fmaf_rn(remainder,r,__fmaf_rn(-product,r,1.f));
    const float bias=(__fmaf_rn(-2560.f,eps,__fmaf_rn(mean,2560.f,-total))-low)*(1.f/2560.f);
    return make_float2(r,0.5f*__fmaf_rn(bias,r*r,error));
}

__device__ inline float weighted(float x,float w,float2 scale) {
    const float a=__fmul_rn(x,w);
    const float b=__fmul_rn(a,scale.x);
    const float lo=__fmaf_rn(__fmaf_rn(x,w,-a),scale.x,__fmaf_rn(a,scale.x,-b));
    const float correction=__fmaf_rn(b,scale.y,lo);
    const float y=__fadd_rn(b,correction);
    const float tail=__fadd_rn(__fsub_rn(b,y),correction);
    // Resolve a BF16 halfway case with the remaining signed product error.
    if ((__float_as_uint(y)&65535u)!=32768u || tail==0.f) return y;
    return __uint_as_float(__float_as_uint(y)+((tail>0.f)==(y>0.f) ? 1u : -1u));
}
