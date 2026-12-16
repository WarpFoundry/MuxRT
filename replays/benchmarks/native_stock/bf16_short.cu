// Check every active width against the full-reduction worker path.
#include "bf16_fixture.cuh"
#include <muxrt/bf16_gemm.cuh>
#include <muxrt/bf16_short_plan.cuh>
#include <cassert>
#include <cstdio>

template<unsigned m,unsigned k,bool Down> void verify() {
    using Gemm=muxrt::cuda::Bf16Gemm;
    constexpr unsigned max_tokens=512;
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
    printf("%u x %u: 1443 matrices matched bit for bit with intact guard rows\n",m,k);
}

// Two lengths and two reductions sharing the same output dimensions.
// A probe must stay on the reference path until its turn completes.
void verify_plan() {
    using muxrt::cuda::short_timing_bucket;
    for (unsigned rows=32;rows<256;++rows) {
        const bool same=short_timing_bucket(rows)==short_timing_bucket(rows+1);
        assert(same==(rows%8!=0));
    }
    constexpr unsigned m=1024,n=64,k=3072;
    muxrt::cuda::Bf16Gemm gemm;
    gemm.prepare(nullptr,true);
    muxrt::cuda::ShortBf16Plan<2> plan;
    auto w=alloc<B>(m*k),x=alloc<B>(n*k),out=alloc<B>(2*n*m+2);
    init<<<m*k/256,256>>>(w,71);
    init<<<n*k/256,256>>>(x,1023);
    auto run=[&](unsigned columns,unsigned tokens) {
        return plan.try_product(gemm,w,x,out,m,columns,tokens);
    };
    assert(!run(k,n));
    plan.prepare(2*n*m+2);
    plan.begin();
    assert(!run(k,n+1)); // Insufficient comparison workspace.
    assert(run(k,n));
    assert(!run(k,n));
    assert(run(2048,n));
    assert(!run(1024,n)); // Both shape slots are in use.
    check(cudaDeviceSynchronize());
    plan.begin(); // Discard both probes without publishing either.
    assert(run(k,n));
    assert(!run(k,n));
    assert(run(2048,n));
    check(cudaDeviceSynchronize());
    plan.finish();
    plan.begin();
    for (unsigned i=0;i<6;++i) {
        assert(run(k,n));
        assert(run(2048,n));
    }
    assert(run(k,n/2));
    assert(!run(k,n/2));
    check(cudaDeviceSynchronize());
    plan.finish();
    // N-1 shares timing with N. A primary winner can bypass validation.
    // A tile winner must still probe N-1 before serving it from the tile.
    plan.begin();
    const bool probed=run(k,n-1);
    assert(!run(k,n-1));
    check(cudaDeviceSynchronize());
    plan.finish();
    plan.begin();
    assert(run(k,n-1)==probed);
    check(cudaDeviceSynchronize());
    plan.finish();
    // Cross two refresh cycles, checking every probe as well as the
    // cached launches against the same full-reduction cuBLAS product.
    auto ref=alloc<B>(m*n);
    auto errors=alloc<unsigned>(1);
    check(cudaMemsetAsync(errors,0,sizeof(unsigned)));
    for(unsigned turn=0;turn<132;++turn) {
        init<<<n*k/256,256>>>(x,1024+turn);
        gemm.product(w,x,ref,m,k,n);
        plan.begin();
        for(unsigned layer=0;layer<7;++layer) {
            assert(run(k,n));
            compare<<<m*n/256,256>>>(out,ref,errors);
        }
        check(cudaDeviceSynchronize());
        plan.finish();
    }
    unsigned diff;
    check(cudaMemcpy(&diff,errors,sizeof(diff),cudaMemcpyDeviceToHost));
    if(diff) throw std::runtime_error("BF16 refresh changed output");
    check(cudaFree(errors));
    for(auto p:{w,x,out,ref}) check(cudaFree(p));
}

int main() {
    verify_plan();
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
