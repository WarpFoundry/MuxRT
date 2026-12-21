// Optional device adapter for native CUDA workers using stream-ordered allocation.
#pragma once
#include <muxrt/step_program.hpp>
#include <cuda_runtime_api.h>
#include <algorithm>
#include "nvml.hpp"
#include <unordered_set>
#include <unistd.h>

namespace muxrt {
class CudaFixedPool final : public FixedDeviceMemory, public ProgramMemory {
public:
    enum class Lifetime { Dynamic, LoadOnly, Pending };
    explicit CudaFixedPool(Lifetime policy = Lifetime::Dynamic) : lifetime(policy) {}
    CudaFixedPool(const CudaFixedPool&) = delete;
    CudaFixedPool& operator=(const CudaFixedPool&) = delete;

private:
    Lifetime lifetime;
    bool sealed = false;
    cudaMemPool_t pool{};
    std::string domain;
    uint64_t peak_mib = 0, limit = 0;
    std::unordered_set<void*> taken;

    static void checked(cudaError_t rc) {
        if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
    }
    uint64_t attribute(cudaMemPoolAttr attr) const {
        uint64_t n;
        checked(cudaMemPoolGetAttribute(pool, attr, &n));
        return n;
    }
    uint64_t process_mib() const {
        if (domain.compare(0,5,"cuda:")!=0) throw std::runtime_error("invalid CUDA domain");
        const auto usage=cuda::nvml::Driver().processes(domain.substr(5));
        auto current=usage.find(std::to_string(getpid()));
        if (current!=usage.end()) return current->get<uint64_t>();
        throw std::runtime_error("missing CUDA worker memory reading on " + domain);
    }

public:
    // Inspectors count live allocations before a CUDA context exists. The
    // actual grant is checked against measured context usage in prepare().
    static uint64_t resident_mib(uint64_t bytes) {
        constexpr uint64_t MiB = 1u << 20;
        constexpr uint64_t context = 192, outside = 192, rounding = 32, alignment = 32;
        return bytes / MiB + (bytes % MiB != 0) + context + outside + rounding + alignment;
    }

    ~CudaFixedPool() override {
        for (auto* p : taken) cudaFreeAsync(p, 0);
        if (pool) {
            cudaDeviceSynchronize();
            cudaMemPoolDestroy(pool);
        }
    }
    void prepare(const Json& grant) override {
        if (pool) throw std::runtime_error("fixed CUDA pool already prepared");
        domain = grant.at("domain").get<std::string>();
        peak_mib = grant.at("peak_mib").get<uint64_t>();
        const uint64_t outside = grant.at("outside_pool_mib").get<uint64_t>();
        checked(cudaSetDevice(0));
        checked(cudaFree(nullptr));
        const auto context = process_mib();
        if (context >= peak_mib || outside >= peak_mib - context)
            throw std::runtime_error("fixed peak cannot cover CUDA context and driver headroom");
        // CUDA backs the async allocator in coarse chunks. Leave the remainder outside.
        const auto mib = (peak_mib - context - outside) / 32 * 32;
        if (mib == 0 || mib > (UINT64_MAX >> 20)) throw std::runtime_error("invalid fixed CUDA pool size");
        limit = mib << 20;
        cudaMemPoolProps props{};
        props.allocType = cudaMemAllocationTypePinned;
        props.location.type = cudaMemLocationTypeDevice;
        props.location.id = 0;
        props.maxSize = limit;
        checked(cudaMemPoolCreate(&pool, &props));
        checked(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &limit));
        // Load-only workers explicitly allocate every live block from this
        // private pool before ready(). No runtime growth needs pre-backing.
        if (lifetime == Lifetime::Dynamic) reserve_dynamic();
    }
    // The graph worker receives the grant before its execution plan.
    // Resolve exactly once, before loading any model or workspace.
    void select_lifetime(Lifetime selected) {
        if (!pool || lifetime != Lifetime::Pending || selected == Lifetime::Pending)
            throw std::logic_error("invalid CUDA allocation policy transition");
        lifetime = selected;
        if (selected == Lifetime::Dynamic) reserve_dynamic();
    }
private:
    void reserve_dynamic() {
        checked(cudaDeviceSetMemPool(0, pool));
        void* reservation = nullptr;
        checked(cudaMallocAsync(&reservation, limit, 0));
        checked(cudaFreeAsync(reservation, 0));
        checked(cudaDeviceSynchronize());
        // The reservation is not program memory; start the high-water mark after it.
        uint64_t zero = 0;
        checked(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &zero));
    }
public:
    Json ready(const Json& peak) override {
        if (lifetime == Lifetime::Pending) throw std::logic_error("missing CUDA allocation policy");
        if (!pool || peak.at(domain) != peak_mib) throw std::runtime_error("fixed grant changed");
        checked(cudaDeviceSynchronize());
        const auto backing = attribute(cudaMemPoolAttrReservedMemCurrent);
        const auto usage = process_mib();
        const auto used = used_bytes();
        const bool fixed = lifetime == Lifetime::LoadOnly;
        if (usage > peak_mib || (fixed ? (!used || backing < used || backing > limit) : backing < limit))
            throw std::runtime_error("CUDA backing outside fixed grant: pool " + std::to_string(backing) + " of " +
                                     std::to_string(limit) + " bytes, process " + std::to_string(usage) +
                                     " of " + std::to_string(peak_mib) + " MiB");
        sealed = fixed;
        // A sealed pool cannot promise the unallocated portion of the grant.
        return {{"backend","cuda-private-async"},{"sealed",sealed},{"backed_bytes",backing},
                {"pool_limit_bytes",sealed ? backing : limit},{"used_bytes",used},
                {"high_water_bytes",attribute(cudaMemPoolAttrUsedMemHigh)},{"driver_mib",usage},{"peak_mib",peak_mib}};
    }
    void* take(uint64_t bytes, const std::string& purpose) override {
        if (!pool || lifetime == Lifetime::Pending) throw std::runtime_error("fixed CUDA pool is not prepared");
        if (sealed) throw std::logic_error("cannot allocate after fixed CUDA readiness");
        void* p = nullptr;
        const auto rc = cudaMallocFromPoolAsync(&p, bytes, pool, 0);
        if (rc != cudaSuccess) {
            cudaGetLastError();
            throw std::runtime_error(purpose + " needs " + std::to_string(bytes) + " bytes beyond the fixed grant of " +
                                     std::to_string(limit) + " (" + cudaGetErrorString(rc) + ")");
        }
        taken.insert(p);
        checked(cudaStreamSynchronize(0));
        return p;
    }
    // A temporary block is valid only for work enqueued by use on this
    // stream. It never enters the persistent allocation table. Only a
    // refused reservation returns false, before any callback has run.
    template<class Use>
    bool with_workspace(size_t bytes, cudaStream_t stream, Use&& use) {
        if (!pool || lifetime == Lifetime::Pending) throw std::logic_error("fixed CUDA pool is not prepared");
        if (sealed && bytes) return false;
        checked(cudaPeekAtLastError());
        cudaStreamCaptureStatus capture;
        checked(cudaStreamIsCapturing(stream, &capture));
        if (capture != cudaStreamCaptureStatusNone)
            throw std::logic_error("temporary workspace cannot outlive graph capture");
        if (bytes > limit) return false;
        void* block = nullptr;
        if (bytes) {
            auto rc = cudaMallocFromPoolAsync(&block, bytes, pool, stream);
            if (rc == cudaErrorMemoryAllocation) {
                // Clear only this allocation failure before a smaller retry.
                auto error = cudaGetLastError();
                if (error != cudaErrorMemoryAllocation) checked(error);
                return false;
            }
            checked(rc);
        }
        try {
            use(block);
        } catch (...) {
            if (block) checked(cudaFreeAsync(block, stream));
            throw;
        }
        if (block) checked(cudaFreeAsync(block, stream));
        return true;
    }

    // Returns a block taken from this pool; throws on any other pointer.
    void release(void* block) override {
        if (!taken.erase(block)) throw std::runtime_error("block was not taken from the fixed CUDA pool");
        checked(cudaFreeAsync(block, 0));
        checked(cudaStreamSynchronize(0));
    }
    bool owns(void* block) const { return taken.count(block) != 0; }
    uint64_t used_bytes() const override { return attribute(cudaMemPoolAttrUsedMemCurrent); }
    uint64_t grant_bytes() const override { return limit; }
    uint64_t high_water_bytes() const override { return attribute(cudaMemPoolAttrUsedMemHigh); }
};
} // namespace muxrt
