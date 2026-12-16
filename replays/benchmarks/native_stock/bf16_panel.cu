// Exercise restored projections independently of the optional CUTLASS build.
#include "bf16_fixture.cuh"
#include <muxrt/bf16_panel.cuh>
#include <cassert>
#include <cstdio>

using Plan=muxrt::cuda::Bf16PanelPlan<1>;
namespace rows=muxrt::cuda::bf16_rows;

// Include exception tiles in every panel, with ordinary tiles between them.
__global__ void spills(B* w) {
    w[(blockIdx.x*blockDim.x+threadIdx.x)*4096]=B(0.f);
}

template<unsigned m,unsigned k,unsigned lanes>
void verify() {
    constexpr unsigned tiles=m*k/256,limit=512,capacity=2*m*limit+2;
    int cache;
    check(cudaDeviceGetAttribute(&cache,cudaDevAttrL2CacheSize,0));
    if (!Plan::panel_rows(m,k,cache)) {
        printf("%u x %u fits L2 or has no eligible panel\n",m,k);
        return;
    }
    auto w=alloc<B>(m*k),scratch=alloc<B>(m*k),x=alloc<B>(limit*k);
    auto ref=alloc<B>(limit*m),out=alloc<B>(capacity+2);
    auto packed=alloc<unsigned>(tiles*129),used=alloc<unsigned>(1),errors=alloc<unsigned>(1);
    init<<<tiles,256>>>(w,71);
    spills<<<m*k/4096/128,128>>>(w);
    check(cudaMemset(used,0,4));
    rows::encode_standalone<lanes><<<tiles/4,128>>>(w,packed,tiles,k,used,tiles);
    unsigned count;
    check(cudaMemcpy(&count,used,4,cudaMemcpyDeviceToHost));
    assert(count && count<tiles);
    muxrt::cuda::Bf16Gemm gemm;
    gemm.prepare(nullptr,true);
    Plan plan;
    plan.prepare(0,capacity);
    assert(!plan.try_product<lanes>(gemm,packed,scratch,x,out,m,k,limit+1));
    check(cudaMemset(errors,0,4));
    for(unsigned n=2;n<=limit;++n) {
        plan.begin();
        check(cudaMemsetAsync(out+2*n*m+2,0xff,4));
        for(unsigned layer=0;layer<4;++layer) {
            init<<<n*k/256,256>>>(x,9213+layer*1337+n);
            gemm.product(w,x,ref,m,k,n);
            if(!plan.try_product<lanes>(gemm,packed,scratch,x,out,m,k,n))
                throw std::runtime_error("unexpected panel fallback");
            compare<<<n*m/256,256>>>(out,ref,errors);
        }
        unsigned guard;
        check(cudaMemcpy(&guard,out+2*n*m+2,4,cudaMemcpyDeviceToHost));
        assert(guard==~0u);
        plan.finish();
    }
    unsigned diff;
    check(cudaMemcpy(&diff,errors,4,cudaMemcpyDeviceToHost));
    if(diff) throw std::runtime_error("panel BF16 mismatch");
    printf("%u x %u: widths 2 through %u matched with intact guards\n",m,k,limit);
    for(auto p:{w,scratch,x,ref,out}) check(cudaFree(p));
    for(auto p:{packed,used,errors}) check(cudaFree(p));
}

int main() {
    constexpr size_t cache=32u<<20;
    assert(!Plan::panel_rows(6144,1024,cache));
    assert(!Plan::panel_rows(16384,2048,0));
    assert(Plan::panel_rows(16384,2048,cache)==4096);
    assert(Plan::panel_rows(2048,8192,cache)==1024);
    verify<16384,2048,16>();
    verify<2048,8192,32>();
}
