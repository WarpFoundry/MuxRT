#pragma once
// The unscaled path preserves the original CUDA frequency evaluation.
namespace dense {
struct FrequencyScaling {
    float factor=1, original=0, low=0, high=0;
#ifdef __CUDACC__
    __host__ __device__
#endif
    float apply(float inverse) const {
        if (factor==1) return inverse;
        const float cycles=original*inverse/6.283185307179586f;
        if (cycles>=high) return inverse;
        if (cycles<=low) return inverse/factor;
        const float weight=(cycles-low)/(high-low);
        return (1-weight)*inverse/factor + weight*inverse;
    }
};
}
