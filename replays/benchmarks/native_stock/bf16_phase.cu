// Hold weights and input rows fixed across the prefill/decode transition.
#include "bf16_fixture.cuh"
#include "bf16_narrow.cuh"
#include <muxrt/bf16_dual.cuh>
#include <muxrt/bf16_gemm.cuh>
#include <muxrt/bf16_rows.cuh>
#include <cstdio>
#include <algorithm>

namespace tiles=muxrt::cuda::bf16_rows;
namespace raw=muxrt::cuda::bf16_dual;

template<class Launch> float measure(Launch launch) {
    cudaEvent_t begin,end;
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    float samples[5];
    for(auto& us:samples) {
        launch();
        check(cudaEventRecord(begin));
        for(int i=0;i<50;++i) launch();
        check(cudaEventRecord(end));
        check(cudaEventSynchronize(end));
        check(cudaEventElapsedTime(&us,begin,end));
        us*=1000.f/50;
    }
    check(cudaEventDestroy(begin));
    check(cudaEventDestroy(end));
    std::sort(samples,samples+5);
    return samples[2];
}

template<unsigned M,unsigned K,unsigned Lanes,unsigned N>
void probe(const B* w,const B* x,const unsigned* packed,const B* ref,B* out,B* row,unsigned* errors) {
    constexpr unsigned blocks=M*Lanes/128;
    auto original=[&]{ raw::product<K,Lanes,N><<<blocks,128>>>(w,x,row,M); };
    auto cached=[&]{ tiles::product<K,M,Lanes,N,true,true><<<blocks,128>>>(packed,nullptr,x,out); };
    auto candidate=[&]{ phase::narrow<M,K,N><<<M/8,32>>>(w,x,out); };
    auto diff=[&](const B* a,const B* b) {
        check(cudaMemsetAsync(errors,0,sizeof(unsigned)));
        compare<<<N*M/256,256>>>(a,b,errors);
        unsigned count;
        check(cudaMemcpy(&count,errors,sizeof(count),cudaMemcpyDeviceToHost));
        return count;
    };
    original();
    cached();
    if(diff(row,out)) throw std::runtime_error("packed and resident decode differ");
    unsigned changed=diff(row,ref);
    check(cudaMemsetAsync(out,0xff,(N+1)*M*sizeof(B)));
    candidate();
    unsigned mismatch=diff(out,ref);
    unsigned short guard[M];
    check(cudaMemcpy(guard,out+N*M,sizeof(guard),cudaMemcpyDeviceToHost));
    for(auto v:guard) if(v!=0xffff) throw std::runtime_error("output overrun");
    float base=measure(original),mma=measure(candidate);
    printf("%u,%u,%u,%u,%u,%.2f,%.2f\n",M,K,N,changed,mismatch,base,mma);
    if(mismatch) throw std::runtime_error("MMA differs from prefill");
}

template<unsigned M,unsigned K,unsigned Lanes=16>
void shape(muxrt::cuda::Bf16Gemm& gemm) {
    constexpr unsigned count=M*K/256;
    auto w=alloc<B>(M*K),x=alloc<B>(64*K),ref=alloc<B>(64*M);
    auto out=alloc<B>(5*M),row=alloc<B>(4*M);
    auto packed=alloc<unsigned>(count*(tiles::fixed_words+tiles::spill_words));
    auto counter=alloc<unsigned>(1);
    init<<<count,256>>>(w,421);
    init<<<64*K/256,256>>>(x,12345);
    check(cudaMemsetAsync(counter,0,sizeof(unsigned)));
    tiles::encode_standalone<Lanes><<<count/4,128>>>(w,packed,count,K,counter,count);
    gemm.product(w,x,ref,M,K,64);
    probe<M,K,Lanes,1>(w,x,packed,ref,out,row,counter);
    probe<M,K,Lanes,2>(w,x,packed,ref,out,row,counter);
    probe<M,K,Lanes,3>(w,x,packed,ref,out,row,counter);
    probe<M,K,Lanes,4>(w,x,packed,ref,out,row,counter);
    for(auto p:{w,x,ref,out,row}) check(cudaFree(p));
    check(cudaFree(packed));
    check(cudaFree(counter));
}

int main() {
    muxrt::cuda::Bf16Gemm gemm;
    gemm.prepare(nullptr,true);
    puts("outputs,columns,width,row_diff,mma_diff,row_us,mma_us");
    shape<4096,1024>(gemm);
    shape<1024,2048>(gemm);
    shape<6144,1024>(gemm);
    shape<1024,3072,32>(gemm);
    shape<6144,2048>(gemm);
    shape<2048,2048>(gemm);
    shape<16384,2048>(gemm);
    shape<2048,8192,32>(gemm);
}
