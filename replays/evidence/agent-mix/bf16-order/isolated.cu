#include <stdexcept>
#include "ops.cuh"
#include "order.cuh"

using namespace dense;
extern "C" void run(int layer, const muxrt::cuda::Position* pos, float* q, float* k,
                    Matrix wq, Matrix wk, const float* hidden, Matrix wi, float* input,
                    const float* residual, Matrix wp, float* post, float* gate, float* up) {
    prepare_heads<<<dim3(192,40),128>>>(q,k,wq,wk,pos,32,1.e-6f,1.e6f);
    if (layer) grouped_rms<<<192,512>>>(hidden,wi,input,1.e-6f);
    else post_rms<<<192,256>>>(hidden,wi,input,1.e-6f);
    post_rms<<<192,256>>>(residual,wp,post,1.e-6f);
    swiglu<<<192*9728/256,256>>>(gate,up,192*9728);
}
