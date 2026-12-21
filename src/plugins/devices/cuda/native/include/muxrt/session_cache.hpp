#pragma once
#include <muxrt/program_memory.hpp>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <memory>
#include <stdexcept>

namespace muxrt::cuda {

// One serial CUDA worker owns its context and per-thread stream. Hint only
// the live session arena, never the weights or unrelated pool allocations.
class SessionCache final : public ProgramMemory {
    std::shared_ptr<ProgramMemory> pool;
    size_t previous = 0;
    size_t window = 0;
    void* current = nullptr;

    static void check(cudaError_t rc) {
        if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
    }

public:
    SessionCache(std::shared_ptr<ProgramMemory> backing, size_t bytes) : pool(std::move(backing)) {
        int device, capacity, maximum;
        check(cudaGetDevice(&device));
        check(cudaDeviceGetAttribute(&capacity, cudaDevAttrMaxPersistingL2CacheSize, device));
        check(cudaDeviceGetAttribute(&maximum, cudaDevAttrMaxAccessPolicyWindowSize, device));
        if (!bytes || bytes > size_t(std::min(capacity, maximum))) return;
        check(cudaDeviceGetLimit(&previous, cudaLimitPersistingL2CacheSize));
        if (bytes > previous) {
            auto rc = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, bytes);
            if (rc == cudaErrorUnsupportedLimit || rc == cudaErrorNotSupported) {
                cudaGetLastError();
                return;
            }
            check(rc);
        }
        window = bytes;
    }
    SessionCache(const SessionCache&) = delete;
    ~SessionCache() override {
        if (window > previous) cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, previous);
    }
    void* take(uint64_t bytes, const std::string& purpose) override {
        void* ptr = pool->take(bytes, purpose);
        if (!current && window && bytes == window) {
            cudaStreamAttrValue hint{};
            hint.accessPolicyWindow = {ptr, window, 1.f, cudaAccessPropertyPersisting, cudaAccessPropertyNormal};
            auto rc = cudaStreamSetAttribute(cudaStreamPerThread, cudaStreamAttributeAccessPolicyWindow, &hint);
            if (rc != cudaSuccess) {
                pool->release(ptr);
                check(rc);
            }
            current = ptr;
        }
        return ptr;
    }
    void release(void* ptr) override {
        if (current == ptr) {
            cudaStreamAttrValue disabled{};
            check(cudaStreamSetAttribute(cudaStreamPerThread, cudaStreamAttributeAccessPolicyWindow, &disabled));
            current = nullptr;
        }
        pool->release(ptr);
    }
    uint64_t used_bytes() const override { return pool->used_bytes(); }
    uint64_t grant_bytes() const override { return pool->grant_bytes(); }
    uint64_t high_water_bytes() const override { return pool->high_water_bytes(); }
};

} // namespace muxrt::cuda
