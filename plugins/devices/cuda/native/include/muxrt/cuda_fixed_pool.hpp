// Optional device adapter for native CUDA workers using stream-ordered allocation.
#pragma once
#include <muxrt/model_worker.hpp>
#include <cuda_runtime_api.h>
#include <array>
#include <sstream>

namespace muxrt {
class CudaFixedPool final : public FixedDeviceMemory {
    cudaMemPool_t pool{};
    std::string domain;
    uint64_t peak_mib = 0, limit = 0;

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
    ~CudaFixedPool() override {
        if (pool) cudaMemPoolDestroy(pool);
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
    }
    Json ready(const Json& peak) override {
        if (!pool || peak.at(domain) != peak_mib) throw std::runtime_error("fixed grant changed");
        checked(cudaDeviceSynchronize());
        const auto backing = attribute(cudaMemPoolAttrReservedMemCurrent);
        const auto usage = process_mib();
        if (backing < limit || usage > peak_mib) throw std::runtime_error("CUDA backing outside fixed grant");
        return {{"backend","cuda-private-async"},{"backed_bytes",backing},{"pool_limit_bytes",limit},
                {"used_bytes",attribute(cudaMemPoolAttrUsedMemCurrent)},{"driver_mib",usage},{"peak_mib",peak_mib}};
    }
};
} // namespace muxrt
