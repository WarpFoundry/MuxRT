// Diagnostic for strict BF16 projection selection and cached layout reuse.
#include <muxrt/bf16_gemm.cuh>
#include <muxrt/bf16_lt.cuh>
#include "ops.cuh"
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
using B=__nv_bfloat16;
void check(cudaError_t status) {
    if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
struct Buffer {
    B* data;
    explicit Buffer(size_t elements) { check(cudaMalloc(&data,elements*sizeof(B))); }
    Buffer(const Buffer&)=delete;
    ~Buffer() { cudaFree(data); }
};
}
int main() try {
    muxrt::cuda::Bf16Gemm reference;
    reference.prepare(nullptr,true);
    muxrt::cuda::Bf16Lt plans;
    int compared=0,skipped=0,partial=0;
    std::mt19937 rng(211);
    std::vector<B> input(8<<20);
    for(auto& value:input) value=B((int(rng()%65536)-32768)/32768.f);
    Buffer w(input.size()),x(input.size()),y(input.size()),z(input.size());
    check(cudaMemcpy(w.data,input.data(),input.size()*sizeof(B),cudaMemcpyHostToDevice));
    check(cudaMemcpy(x.data,input.data(),input.size()*sizeof(B),cudaMemcpyHostToDevice));
    if(plans.product(w.data,x.data+1,y.data,256,32,128))
        throw std::runtime_error("accepted an unaligned view");
    for(auto [m,k]:std::vector<std::pair<int,int>>{{256,128},{768,768},{2048,1024},{3584,1024},
                                                   {1024,3584},{6144,1024},{1536,2560},{1024,2048}}) {
        for(int rows:{16,17,31,48,63,128,129,130,131,132,133,134,135,136,
                      137,138,139,140,141,142,143,240,255,384,511,512}) {
            const size_t bytes=size_t(m)*rows*sizeof(B);
            std::vector<B> actual(m*rows),expected(m*rows);
            for(int offset:{0,256}) {
                if(!plans.product(w.data+offset,x.data+offset,y.data+offset,m,rows,k)) {
                    ++skipped;
                    continue;
                }
                reference.product(w.data+offset,x.data+offset,z.data,m,k,rows);
                check(cudaMemcpy(actual.data(),y.data+offset,bytes,cudaMemcpyDeviceToHost));
                check(cudaMemcpy(expected.data(),z.data,bytes,cudaMemcpyDeviceToHost));
                if(std::memcmp(actual.data(),expected.data(),bytes))
                    throw std::runtime_error("projection result differs");
                if(int tail=rows%16) {
                    // A shorter scheduling grant can split the same window.
                    // Compare the unsplit result with GEMM plus exact live rows.
                    int bulk=rows-tail;
                    reference.product(w.data+offset,x.data+offset,z.data,m,k,bulk);
                    hybrid::matrix_tail(x.data+offset+bulk*k,w.data+offset,z.data+bulk*m,tail,m,k);
                    check(cudaMemcpy(expected.data(),z.data,bytes,cudaMemcpyDeviceToHost));
                    if(std::memcmp(actual.data(),expected.data(),bytes))
                        throw std::runtime_error("split projection result differs");
                    ++partial;
                }
                ++compared;
            }
        }
    }
    printf("%d bitwise matches, %d partial tiles, %d fallbacks\n",compared,partial,skipped);
    return partial ? 0 : 2;
} catch(const std::exception& e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
