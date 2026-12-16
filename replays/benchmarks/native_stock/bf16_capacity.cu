// CUDA event measurements over rotating matrices, outside the service.
#include "bf16_fixture.cuh"
#include <muxrt/bf16_gemm.cuh>
#include <muxrt/bf16_dual.cuh>
#include <utility>
#include <cstdio>
#include <numeric>
#include <vector>

namespace pair_ops=muxrt::cuda::bf16_pair;
namespace dual=muxrt::cuda::bf16_dual;
constexpr unsigned K=2560, M=19456, layers=36, tiles=M*K/256;
constexpr unsigned words=pair_ops::bytes(M,K)/4;

// Force all reads to contribute to a checksum with one store per warp.
__global__ void scan(const uint4* data,unsigned* sums) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned sum=0;
    #pragma unroll
    for(int j=0;j<4;++j) {
        auto v=data[i+j*gridDim.x*blockDim.x];
        sum^=v.x^v.y^v.z^v.w;
    }
    for(int step=16;step;step/=2) sum^=__shfl_xor_sync(~0u,sum,step);
    if(!(i%32)) sums[i/32]=sum;
}

struct Timer {
    cudaEvent_t start,end;
    Timer() { check(cudaEventCreate(&start)); check(cudaEventCreate(&end)); }
    ~Timer() { cudaEventDestroy(start); cudaEventDestroy(end); }
    template<class F> void run(const char* name,unsigned m,unsigned k,unsigned n,unsigned threads,
                               unsigned count,F launch) {
        check(cudaEventRecord(start));
        for(unsigned i=0;i<count;++i) launch(i);
        check(cudaGetLastError());
        check(cudaEventRecord(end));
        check(cudaEventSynchronize(end));
        float ms;
        check(cudaEventElapsedTime(&ms,start,end));
        printf("%s %u %u %u %u %.6f\n",name,m,k,n,threads,ms*1000/count);
    }
};

int main() {
    cudaDeviceProp info;
    check(cudaGetDeviceProperties(&info,0));
    printf("gpu %d %d %d %d %s\n",info.major,info.minor,info.multiProcessorCount,info.l2CacheSize,info.name);
    auto raw=alloc<B>(M*K*layers);
    auto packed=alloc<unsigned>(words*layers);
    auto x=alloc<B>(4096*4096),y=alloc<B>(1024*M);
    auto reference=alloc<B>(4*M*layers);
    auto errors=alloc<unsigned>(1);
    check(cudaMemset(errors,0,4));
    auto sums=alloc<unsigned>(M*K/1024);
    init<<<4096*4096/256,256>>>(x,123456789);
    std::vector<B> w(M*K);
    std::vector<unsigned> flags(tiles);
    for(unsigned l=0;l<layers;++l) {
        if(fread(w.data(),sizeof(B),w.size(),stdin)!=w.size()) return 2;
        auto original=raw+l*M*K;
        auto cache=packed+l*words;
        check(cudaMemcpy(original,w.data(),w.size()*sizeof(B),cudaMemcpyHostToDevice));
        pair_ops::encode<<<tiles/4,128>>>(original,cache,tiles,K);
        check(cudaMemcpy(flags.data(),cache+96*tiles,tiles*4,cudaMemcpyDeviceToHost));
        printf("fallback %u %u %u\n",l,std::accumulate(flags.begin(),flags.end(),0u),tiles);
    }
    muxrt::cuda::Bf16Gemm gemm;
    gemm.prepare(alloc<char>(gemm.workspace_bytes),true);
    muxrt::cuda::Bf16Gemm scratchless;
    scratchless.prepare(nullptr,true);
    Timer timer;
    auto gate=[&](unsigned l,unsigned width,unsigned threads,B* dst) {
        auto kernel=width==1 ? pair_ops::vector_product<K,M> : dual::cached_product<K,M,4>;
        kernel<<<M*2/threads,threads>>>(packed+l*words,raw+l*M*K,x,dst);
    };
    for(unsigned width:{1,4}) for(unsigned l=0;l<layers;++l) {
        gate(l,width,128,reference+l*4*M);
        for(unsigned threads:{32,64,256}) {
            gate(l,width,threads,y);
            compare<<<width*M/256,256>>>(y,reference+l*4*M,errors);
        }
    }
    unsigned mismatch;
    check(cudaMemcpy(&mismatch,errors,4,cudaMemcpyDeviceToHost));
    printf("mismatch %u\n",mismatch);
    if(mismatch) return 3;
    for(unsigned pass=0;pass<8;++pass) {
        printf("pass %u\n",pass);
        auto read=[&](unsigned l) {
            scan<<<M*K/32/256,256>>>(reinterpret_cast<const uint4*>(raw+l*M*K),sums);
        };
        timer.run("scan",M,K,0,256,layers,read);
        for(unsigned width:{1,4}) for(unsigned j=0;j<4;++j) {
            unsigned threads=32u<<((pass+j)%4);
            timer.run("gate",M,K,width,threads,layers,[&](unsigned l){gate(l,width,threads,y);});
        }
        // The other profiles reuse the same initialized storage as synthetic
        // GEMM operands. A full layer cycle exceeds L2 even for small weights.
        auto project=[&](unsigned m,unsigned k,unsigned n,bool no_scratch) {
            auto& op=no_scratch ? scratchless : gemm;
            unsigned count=m*k<8*1024*1024 ? layers : 8;
            timer.run(no_scratch ? "scratchless" : "gemm",m,k,n,0,count,[&](unsigned l){
                op.product(raw+l*m*k,x,y,m,k,n);
            });
        };
        for(unsigned n:{128,512,1024}) {
            for(auto [m,k]: {std::pair{6144,2560},std::pair{2560,4096},
                             std::pair{19456,2560},std::pair{2560,9728}})
                project(m,k,n,false);
            for(auto [m,k]: {std::pair{6144,2048},std::pair{2048,2048},
                             std::pair{16384,2048},std::pair{2048,8192},
                             std::pair{4096,1024},std::pair{1024,2048},
                             std::pair{6144,1024},std::pair{1024,3072}})
                project(m,k,n,true);
        }
        project(4096,4096,4096,false);
        fflush(stdout);
    }
}
