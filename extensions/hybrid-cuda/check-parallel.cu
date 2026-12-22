// Exercise repeated scratch reuse, including an interrupted submission.
#include "parallel.cuh"
#include <cstdio>

namespace {
void check(cudaError_t e) {
    if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
__global__ void branch(int* data,int slot) {
    data[slot]=data[0]+slot;
}
__global__ void verify(int* data,int turn) {
    if(data[1]!=turn+1 || data[2]!=turn+2) data[3]=1;
    data[0]=turn+1;
}
struct Stop {};
}

int main() try {
    int device;
    check(cudaGetDevice(&device));
    hybrid::Parallel parallel;
    parallel.prepare(device);
    if(!parallel.available()) return 77;
    int* data;
    check(cudaMalloc(&data,4*sizeof(int)));
    check(cudaMemsetAsync(data,0,4*sizeof(int),cudaStreamPerThread));
    for(int turn=0;turn<128;turn++) {
        auto left=[&](cudaStream_t stream) {branch<<<1,1,0,stream>>>(data,1);};
        auto right=[&] {branch<<<1,1,0,cudaStreamPerThread>>>(data,2);};
        if(turn%8==0) {
            cudaStream_t observed=nullptr;
            try {
                parallel.run([&](cudaStream_t stream) {
                    observed=stream;
                    left(stream);
                    if(turn%16==0) throw Stop{};
                },[]{throw Stop{};});
                return 1;
            } catch(const Stop&) {
                check(cudaStreamQuery(observed));
            }
        }
        parallel.run(left,right);
        verify<<<1,1,0,cudaStreamPerThread>>>(data,turn);
    }
    int result[4];
    check(cudaStreamSynchronize(cudaStreamPerThread));
    check(cudaMemcpy(result,data,sizeof(result),cudaMemcpyDeviceToHost));
    check(cudaFree(data));
    if(result[0]!=128 || result[3]) return 1;
    puts("128 joins and 16 interrupted submissions passed");
} catch(const std::exception& e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
