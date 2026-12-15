// Compare decode and vector prefill packing, including partially filled scale tiles.
#include <muxrt/nvfp4.cuh>
#include <cmath>
#include <cstdio>

using namespace muxrt::cuda::nvfp4;
static void check(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<bool Gated>
void verify(unsigned m,unsigned k) {
    __nv_bfloat16* input;
    unsigned char *a,*b;
    const unsigned codes=m*k/2, bytes=codes+((m+127)/128)*128*k/16;
    check(cudaMallocManaged(&input,m*k*(Gated ? 2 : 1)*sizeof(*input)));
    check(cudaMallocManaged(&a,bytes));
    check(cudaMallocManaged(&b,bytes));
    for(unsigned i=0;i<m*k*(Gated ? 2 : 1);++i)
        input[i]=__nv_bfloat16(i%256<16 ? 0.f : sinf(i*0.038f)*float(i%73));
    for(float scale : {0.25f,1.f,47.f}) {
        check(cudaMemset(a,0,bytes));
        check(cudaMemset(b,0,bytes));
        pack<Gated,4><<<m*(k/512),128>>>(input,a,a+codes,m,k/16,scale);
        pack<Gated,8><<<m*(k/512),64>>>(input,b,b+codes,m,k/16,scale);
        check(cudaDeviceSynchronize());
        if(std::memcmp(a,b,bytes)) throw std::runtime_error("NVFP4 codes or scales differ");
    }
    check(cudaFree(input));
    check(cudaFree(a));
    check(cudaFree(b));
}

int main() {
    for(unsigned n : {16,127,128,129,513}) {
        verify<false>(n,2560);
        verify<false>(n,4096);
        verify<true>(n,9728);
    }
    puts("NVFP4 vector packing matched 45 scalar cases");
}
