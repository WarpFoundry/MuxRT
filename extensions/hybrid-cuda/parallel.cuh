#pragma once
#include <cuda_runtime.h>
#include <stdexcept>

namespace hybrid {
// One side stream belongs to one worker. Both tasks share the lifetime
// of the current scratch allocation. No later row may observe an open fork.
class Parallel {
    cudaStream_t side=nullptr;
    cudaEvent_t start=nullptr,done=nullptr;
    static void check(cudaError_t e) {
        if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
    }
public:
    Parallel()=default;
    Parallel(const Parallel&)=delete;
    Parallel& operator=(const Parallel&)=delete;
    ~Parallel() {
        if(side) cudaStreamDestroy(side);
        if(done) cudaEventDestroy(done);
        if(start) cudaEventDestroy(start);
    }
    void prepare(int device) {
        int concurrent=0;
        check(cudaDeviceGetAttribute(&concurrent,cudaDevAttrConcurrentKernels,device));
        if(!concurrent) return;
        check(cudaEventCreateWithFlags(&start,cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));
        check(cudaStreamCreateWithFlags(&side,cudaStreamNonBlocking));
    }
    bool available() const {return side!=nullptr;}
    template<class Left,class Right>
    void run(Left left,Right right) {
        check(cudaEventRecord(start,cudaStreamPerThread));
        check(cudaStreamWaitEvent(side,start));
        try {
            left(side);
            check(cudaEventRecord(done,side));
            right();
            check(cudaStreamWaitEvent(cudaStreamPerThread,done));
        } catch(...) {
            cudaStreamSynchronize(side);
            throw;
        }
    }
};
}
