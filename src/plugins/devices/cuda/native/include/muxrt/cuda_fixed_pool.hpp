// Optional device adapter for native CUDA workers using stream-ordered allocation.
#pragma once
#include <muxrt/step_program.hpp>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <unordered_set>
#include <sstream>

namespace muxrt {
class CudaFixedPool final : public FixedDeviceMemory, public ProgramMemory {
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
        using Pipe = std::unique_ptr<FILE, decltype(&pclose)>;
        Pipe pipe(popen("nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv,noheader,nounits", "r"), pclose);
        if (!pipe) throw std::runtime_error("cannot query CUDA context usage");
        std::array<char, 512> buf{};
        while (fgets(buf.data(), buf.size(), pipe.get())) {
            std::string row(buf.data());
            std::replace(row.begin(), row.end(), ',', ' ');
            std::istringstream fields(row);
            std::string uuid;
            long pid;
            uint64_t mib;
            if (fields >> uuid >> pid >> mib && pid == getpid() && domain == "cuda:" + uuid)
                return mib;
        }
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
        checked(cudaDeviceSetMemPool(0, pool));
        void* reservation = nullptr;
        checked(cudaMallocAsync(&reservation, limit, 0));
        checked(cudaFreeAsync(reservation, 0));
        checked(cudaDeviceSynchronize());
        // The reservation is not program memory; start the high-water mark after it.
        uint64_t zero = 0;
        checked(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &zero));
    }
    Json ready(const Json& peak) override {
        if (!pool || peak.at(domain) != peak_mib) throw std::runtime_error("fixed grant changed");
        checked(cudaDeviceSynchronize());
        const auto backing = attribute(cudaMemPoolAttrReservedMemCurrent);
        const auto usage = process_mib();
        if (backing < limit || usage > peak_mib)
            throw std::runtime_error("CUDA backing outside fixed grant: pool " + std::to_string(backing) + " of " +
                                     std::to_string(limit) + " bytes, process " + std::to_string(usage) +
                                     " of " + std::to_string(peak_mib) + " MiB");
        return {{"backend","cuda-private-async"},{"backed_bytes",backing},{"pool_limit_bytes",limit},
                {"used_bytes",attribute(cudaMemPoolAttrUsedMemCurrent)},
                {"high_water_bytes",attribute(cudaMemPoolAttrUsedMemHigh)},{"driver_mib",usage},{"peak_mib",peak_mib}};
    }
    void* take(uint64_t bytes, const std::string& purpose) override {
        if (!pool) throw std::runtime_error("fixed CUDA pool is not prepared");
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
