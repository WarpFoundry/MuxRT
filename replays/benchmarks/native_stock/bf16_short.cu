// Check every active width against the full-reduction worker path.
#include "bf16_fixture.cuh"
#include <muxrt/bf16_gemm.cuh>
#include <muxrt/bf16_short.cuh>
#include <cstdio>

template<unsigned m,unsigned k,bool Down> void verify() {
    using Gemm=muxrt::cuda::Bf16Gemm;
    constexpr unsigned max_tokens=256;
    auto workspace=alloc<char>(Gemm::workspace_bytes);
    auto w=alloc<B>(m*k),x=alloc<B>(max_tokens*k);
    auto ref=alloc<B>(max_tokens*m),out=alloc<B>((max_tokens+1)*m);
    auto errors=alloc<unsigned>(1);
    {
        Gemm gemm;
        // Row-cache plans use no workspace to keep reductions stable.
        gemm.prepare(m==2560 ? workspace : nullptr,true);
        for(unsigned seed:{71u,1023u,8129721u}) {
            init<<<m*k/256,256>>>(w,seed);
            init<<<max_tokens*k/256,256>>>(x,123456789+seed);
            for(unsigned n=32;n<=max_tokens;++n) {
                gemm.product(w,x,ref,m,k,n);
                check(cudaMemsetAsync(out,0xff,(n+1)*m*sizeof(B)));
                muxrt::cuda::short_bf16_product(w,x,out,m,n,k,Down);
                check(cudaMemsetAsync(errors,0,sizeof(unsigned)));
                compare<<<m*n/256,256>>>(out,ref,errors);
                unsigned diff;
                check(cudaMemcpy(&diff,errors,sizeof(diff),cudaMemcpyDeviceToHost));
                unsigned short guard[m];
                check(cudaMemcpy(guard,out+n*m,sizeof(guard),cudaMemcpyDeviceToHost));
                for(auto word:guard) if(word!=0xffff) throw std::runtime_error("overrun");
                if(diff) {
                    fprintf(stderr,"seed %u, n=%u, %u differences\n",seed,n,diff);
                    throw std::runtime_error("different BF16 products");
                }
            }
        }
    }
    for(auto p:{w,x,ref,out}) check(cudaFree(p));
    check(cudaFree(errors));
    check(cudaFree(workspace));
    printf("%u x %u: 675 matrices matched bit for bit with intact guard rows\n",m,k);
}

int main() {
    // QKV, output, gate/up and down projections for each row-cache plan.
    verify<4096,1024,false>();
    verify<1024,2048,false>();
    verify<6144,1024,false>();
    verify<1024,3072,true>();
    verify<6144,2048,false>();
    verify<2048,2048,false>();
    verify<16384,2048,false>();
    verify<2048,8192,true>();
    verify<2560,9728,true>();
}
