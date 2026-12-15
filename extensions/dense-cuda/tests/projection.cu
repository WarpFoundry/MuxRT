// Compare tiled GEMV against the original accumulation order, including
// unaligned widths, partial blocks, embedding lookup and residuals.
#include <stdexcept>
#include "../ops.cuh"
#include <cmath>
#include <cstdio>
#include <vector>

using namespace dense;

template<typename T>
T* managed(size_t n) {
    T* ptr;
    check(cudaMallocManaged(&ptr, n*sizeof(T)));
    return ptr;
}

int main() {
    constexpr unsigned out = 19, count = 16;
    for (unsigned in : {576u, 1024u, 2560u}) {
        auto w = managed<Weight>(in*out);
        auto x = managed<float>(in*count);
        auto y = managed<float>(out*count);
        auto tokens = managed<int>(count);
        std::vector<float> reference(in*out);
        for (unsigned i=0; i<in*out; ++i) {
            w[i] = __float2bfloat16(float(sin(1.7*i)));
            reference[i] = __bfloat162float(w[i]);
        }
        for (unsigned i=0; i<count; ++i) tokens[i] = (i*7)%out;
        if (packed(in)) pack<<<in*out/256,256>>>(w);
        embed<<<count,256>>>(w,tokens,x,in);
        check(cudaDeviceSynchronize());
        for (unsigned i=0; i<in*count; ++i) {
            if (x[i] != reference[tokens[i/in]*in+i%in])
                throw std::runtime_error("incorrect embedding");
            x[i] = float(cos(0.23*i));
        }
        std::vector<float> expected(out*count);
        for (unsigned t=0; t<count; ++t) {
            for (unsigned r=0; r<out; ++r) {
                float lane[32] = {};
                for (unsigned i=0; i<in; ++i)
                    lane[i%32] = std::fma(reference[r*in+i], x[t*in+i], lane[i%32]);
                for (unsigned stride=16; stride; stride/=2)
                    for (unsigned i=0; i<stride; ++i) lane[i] += lane[i+stride];
                expected[t*out+r] = lane[0];
            }
        }
        for (unsigned n=1; n<=count; ++n) {
            for (bool residual : {false,true}) {
                for (unsigned i=0; i<out*count; ++i) y[i] = 0.5f;
                linear(w,x,y,in,out,n,residual);
                check(cudaDeviceSynchronize());
                for (unsigned i=0; i<out*count; ++i) {
                    float want = i < n*out ? expected[i]+(residual ? 0.5f : 0.f) : 0.5f;
                    if (y[i] != want) throw std::runtime_error("incorrect projection");
                }
            }
        }
        check(cudaFree(tokens)); check(cudaFree(w)); check(cudaFree(x)); check(cudaFree(y));
    }
    for (unsigned n : {576u,1024u,2048u,2560u}) {
        constexpr unsigned rows=17;
        auto weights=managed<Weight>(n);
        auto x=managed<float>(rows*n), a=managed<float>(rows*n), b=managed<float>(rows*n);
        for (unsigned i=0; i<n; ++i) weights[i]=__float2bfloat16(float(sin(0.31*i)));
        for (unsigned i=0; i<rows*n; ++i) x[i]=float(cos(0.17*i))*(1+i%7);
        rms<<<rows,256>>>(x,weights,a,n,1e-6f);
        normalize(x,weights,b,n,rows,1e-6f);
        check(cudaDeviceSynchronize());
        for (unsigned i=0; i<rows*n; ++i)
            if (a[i]!=b[i]) throw std::runtime_error("RMS reduction changed");
        check(cudaFree(weights)); check(cudaFree(x)); check(cudaFree(a)); check(cudaFree(b));
    }
    puts("96 projection and four RMS width cases passed");
}
