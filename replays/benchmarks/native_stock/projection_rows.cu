// Cycle six layers to avoid repeatedly benchmarking one hot matrix.
// Each line is M K input_count cache_threads differences median_us.
// Zero selects the original uncached control for wide and the current
// 128-thread cached path for small and mha.
#include "bf16_fixture.cuh"
#include <muxrt/bf16_dual.cuh>
#include <muxrt/bf16_rows.cuh>
#include <muxrt/bf16_vector.cuh>
#include <cstdio>
#include <string>
#include <algorithm>
#include <vector>

namespace mc=muxrt::cuda;
constexpr int layers=6;
template<int M,int K,int L,bool Adaptive=false,bool Wide=false>
void run() {
    constexpr unsigned step=M*K,tiles=step/256,words=tiles*97;
    auto w=alloc<B>(layers*step),x=alloc<B>(4*K);
    auto packed=alloc<unsigned>(layers*words),errors=alloc<unsigned>(1);
    auto ref=alloc<B>(M*4*layers),out=alloc<B>(M*4*layers);
    std::vector<B> data(step);
    for(unsigned i=0;i<layers;++i) {
        if(fread(data.data(),sizeof(B),step,stdin)!=step) throw std::runtime_error("short read");
        check(cudaMemcpy(w+i*step,data.data(),step*sizeof(B),cudaMemcpyHostToDevice));
    }
    for(int i=0;i<layers;++i)
        mc::bf16_rows::encode<L,Adaptive><<<tiles/4,128>>>(w+i*step,packed+i*words,tiles,K);
    init<<<4*K/256,256>>>(x,98732);
    cudaEvent_t a,b;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));
    auto test=[&](auto inputs) {
        constexpr int N=decltype(inputs)::value;
        auto launch=[&](int threads,B* dest) {
            for(int i=0;i<layers;++i) {
                auto y=dest+i*M*N;
                if(threads || !Wide) {
                    int block=threads ? threads : 128;
                    mc::bf16_rows::product<K,M,L,N,Adaptive><<<M*L/block,block>>>(
                        packed+i*words,w+i*step,x,y);
                }
                else if constexpr(N==1)
                    mc::bf16_vector_product<K><<<M/2,32>>>(w+i*step,x,y);
                else mc::bf16_dual::product<K,L,N><<<M*L/(L==16?32:128),L==16?32:128>>>(w+i*step,x,y,M);
            }
        };
        launch(0,ref);
        for(int threads:{0,32,64,128,256,0}) {
            launch(threads,out);
            check(cudaMemset(errors,0,4));
            compare<<<M*N*layers/256,256>>>(out,ref,errors);
            unsigned count;
            check(cudaMemcpy(&count,errors,4,cudaMemcpyDeviceToHost));
            if(count) throw std::runtime_error("projection output mismatch");
            std::vector<float> times(7);
            for(auto& us:times) {
                check(cudaEventRecord(a));
                for(int i=0;i<8;++i) launch(threads,out);
                check(cudaEventRecord(b));
                check(cudaEventSynchronize(b));
                check(cudaEventElapsedTime(&us,a,b));
                us*=1000.f/(8*layers);
            }
            std::sort(times.begin(),times.end());
            printf("%d %d %d %d %u %.2f\n",M,K,N,threads,count,times[3]);
        }
    };
    if constexpr(L==16 || !Wide) test(std::integral_constant<int,1>{});
    test(std::integral_constant<int,2>{});
    test(std::integral_constant<int,3>{});
    test(std::integral_constant<int,4>{});
    check(cudaEventDestroy(a));check(cudaEventDestroy(b));
    for(auto p:{w,x,ref,out}) check(cudaFree(p));
    check(cudaFree(packed));check(cudaFree(errors));
}
int main(int argc,char** argv) {
    std::string profile=argc==1 ? "wide" : argv[1];
    if(profile=="wide") {
        run<6144,2560,16,false,true>();run<2560,4096,16,false,true>();
        run<2560,9728,32,false,true>();
    } else if(profile=="small-fixed") {
        run<4096,1024,16>();run<1024,2048,16>();
        run<1024,3072,32>();run<6144,1024,16>();
    } else if(profile=="small") {
        run<4096,1024,16,true>();run<1024,2048,16,true>();
        run<1024,3072,32,true>();run<6144,1024,16,true>();
    } else if(profile=="mha") {
        run<6144,2048,16,true>();run<2048,2048,16,true>();
        run<2048,8192,32,true>();run<16384,2048,16,true>();
    } else return 1;
}
