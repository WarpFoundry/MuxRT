#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace muxrt::cuda::upload {
// Owned by one worker thread. Copies and consumers use its default stream.
// Recycle host storage only after that lane's DMA has completed. The caller
// retains ownership of each destination and orders its reuse on this stream.
class Ring {
    struct Lane {
        cudaEvent_t done=nullptr;
        ~Lane() {
            if (done) {
                cudaEventSynchronize(done);
                cudaEventDestroy(done);
            }
        }
    };
    struct Storage {
        uint8_t* data=nullptr;
        ~Storage() { if (data) cudaFreeHost(data); }
    } storage_;
    static constexpr size_t count=3;
    Lane lanes_[count]; // drained before storage_ is released
    size_t width_=0,next_=0;
    static void check(cudaError_t rc) {
        if (rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
    }
public:
    Ring()=default;
    Ring(const Ring&)=delete;
    Ring& operator=(const Ring&)=delete;
    size_t bytes() const { return count*width_; }

    void reserve(size_t width,size_t budget) {
        if (!width || width>budget/count) return;
        if (storage_.data) throw std::logic_error("upload ring already allocated");
        auto rc=cudaMallocHost(&storage_.data,count*width);
        if (rc==cudaErrorMemoryAllocation) {
            cudaGetLastError();
            return;
        }
        check(rc);
        for (auto& lane:lanes_) check(cudaEventCreateWithFlags(&lane.done,cudaEventDisableTiming));
        width_=width;
    }

    void copy(void* dst,const void* src,size_t bytes) {
        if (!width_ || bytes>width_) {
            check(cudaMemcpy(dst,src,bytes,cudaMemcpyHostToDevice));
            return;
        }
        auto done=lanes_[next_].done;
        auto host=storage_.data+next_*width_;
        check(cudaEventSynchronize(done));
        std::memcpy(host,src,bytes);
        check(cudaMemcpyAsync(dst,host,bytes,cudaMemcpyHostToDevice));
        auto rc=cudaEventRecord(done);
        if (rc!=cudaSuccess) {
            cudaStreamSynchronize(nullptr);
            check(rc);
        }
        next_=(next_+1)%count;
    }
};
}
