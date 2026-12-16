// Linux CUDA virtual memory backing for live, graph-addressed storage.
#pragma once
#include <muxrt/model_worker.hpp>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <memory>

namespace muxrt::cuda {
// Whole segments move at safe points. The model owns their layout. Graphs
// retain the same virtual addresses, including after a partial repayment.
class SwappableArena final : public ResidentPool {
    static constexpr uint64_t MiB = 1ull << 20;
    static constexpr uint64_t segment = 16 * MiB;
    const std::string domain;
    const uint64_t bytes, capacity;
    uint64_t mapped = 0, evicted = 0, credit = 0;
    CUdeviceptr base = 0;
    CUmemAllocationProp prop{};
    struct FreeHost {
        void operator()(unsigned char* ptr) const noexcept { cudaFreeHost(ptr); }
    };
    std::unique_ptr<unsigned char,FreeHost> host;

    static void* driver() {
        static void* library = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
        return library;
    }
    template<class Fn> static Fn symbol(const char* name) {
        auto fn = driver() ? reinterpret_cast<Fn>(dlsym(driver(), name)) : nullptr;
        if (!fn) throw std::runtime_error(std::string("CUDA VMM unavailable: ") + name);
        return fn;
    }
    decltype(&cuMemAddressReserve) reserve = symbol<decltype(reserve)>("cuMemAddressReserve");
    decltype(&cuMemAddressFree) free_range = symbol<decltype(free_range)>("cuMemAddressFree");
    decltype(&cuMemCreate) create = symbol<decltype(create)>("cuMemCreate");
    decltype(&cuMemRelease) release = symbol<decltype(release)>("cuMemRelease");
    decltype(&cuMemMap) map = symbol<decltype(map)>("cuMemMap");
    decltype(&cuMemUnmap) unmap = symbol<decltype(unmap)>("cuMemUnmap");
    decltype(&cuMemSetAccess) access = symbol<decltype(access)>("cuMemSetAccess");

    static void check(CUresult rc) {
        if (rc != CUDA_SUCCESS)
            throw std::runtime_error("CUDA VMM error " + std::to_string(int(rc)));
    }
    static void check(cudaError_t rc) {
        if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
    }
    void validate(const std::string& key) const {
        if (domain != key) throw std::invalid_argument("wrong swap domain");
    }
    void attach(uint64_t offset) {
        CUmemGenericAllocationHandle handle{};
        check(create(&handle, segment, &prop, 0));
        const auto status = map(base + offset, segment, 0, handle, 0);
        release(handle); // the mapping owns the remaining reference
        check(status);
        CUmemAccessDesc desc{};
        desc.location = prop.location;
        desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        const auto rc = access(base + offset, segment, &desc, 1);
        if (rc != CUDA_SUCCESS) {
            unmap(base + offset, segment);
            check(rc);
        }
    }
    void clear() noexcept {
        if (!base) return;
        cudaDeviceSynchronize();
        for (auto offset = evicted; offset < mapped; offset += segment)
            unmap(base + offset, segment);
        free_range(base, bytes);
        base = 0;
    }

public:
    SwappableArena(std::string key, uint64_t size, uint64_t host_mib)
        : domain(std::move(key)), bytes(size), capacity(host_mib * MiB) {
        if (domain.empty() || !capacity || host_mib > bytes / MiB ||
            capacity % segment || bytes % segment)
            throw std::invalid_argument("invalid swap capacity or alignment");
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        check(cudaGetDevice(&prop.location.id));
        size_t granularity = 0;
        auto granule = symbol<decltype(&cuMemGetAllocationGranularity)>("cuMemGetAllocationGranularity");
        check(granule(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
        if (!granularity || segment % granularity)
            throw std::runtime_error("unsupported CUDA allocation granularity");
        // Pay pinning and first-touch costs at load, within the plan's
        // explicit host reservation, not on the competing request's path.
        void* buffer = nullptr;
        check(cudaMallocHost(&buffer, capacity));
        host.reset(static_cast<unsigned char*>(buffer));
        check(reserve(&base, bytes, 0, 0, 0));
        try {
            for (; mapped < bytes; mapped += segment) attach(mapped);
            check(cudaMemset(reinterpret_cast<void*>(base), 0, bytes));
            check(cudaDeviceSynchronize());
        } catch (...) {
            clear();
            throw;
        }
    }
    ~SwappableArena() override { clear(); }
    void* address(uint64_t offset) const {
        if (offset >= bytes || evicted) throw std::logic_error("unavailable swap arena");
        return reinterpret_cast<void*>(base + offset);
    }
    bool ready() const { return evicted == 0; }
    Json wait() const {
        return {{"phase","cache_wait"}, {"telemetry", {{"cache_wait_domain",domain},
                                                       {"cache_debt_target_mib",0}}}};
    }
    Json report() const override {
        return {{domain, {{"quota",bytes - evicted + credit}, {"allocated",bytes - evicted},
                          {"restore_before_step",true},
                          {"cache_reclaimable_mib",(capacity - evicted) / MiB}}}};
    }
    Json reclaimable_mib() const override { return {{domain,(capacity - evicted) / MiB}}; }
    uint64_t revoke(const std::string& key, uint64_t) override { validate(key); return 0; }
    uint64_t trim(const std::string& key, uint64_t mib) override {
        validate(key);
        check(cudaDeviceSynchronize());
        const auto start = evicted;
        while (evicted < capacity && (evicted - start) / MiB < mib) {
            try {
                check(cudaMemcpy(host.get() + evicted, reinterpret_cast<void*>(base + evicted),
                                 segment, cudaMemcpyDeviceToHost));
                check(unmap(base + evicted, segment));
            } catch (...) {
                if (evicted == start) throw;
                break; // acknowledge only segments that have actually been unmapped
            }
            evicted += segment;
        }
        return (evicted - start) / MiB;
    }
    void grow(const std::string& key, uint64_t mib) override {
        validate(key);
        if (mib > (evicted - credit) / MiB)
            throw std::invalid_argument("swap grant exceeds debt");
        const auto paid = credit + mib * MiB;
        auto start = evicted;
        try {
            while (evicted - start + segment <= paid) {
                attach(start - segment);
                start -= segment;
                check(cudaMemcpy(reinterpret_cast<void*>(base + start), host.get() + start,
                                 segment, cudaMemcpyHostToDevice));
            }
            check(cudaDeviceSynchronize());
        } catch (...) {
            // Keep all original host copies and the previous credit on failure.
            cudaDeviceSynchronize();
            for (auto pos = start; pos < evicted; pos += segment) unmap(base + pos, segment);
            throw;
        }
        credit = paid - (evicted - start);
        evicted = start;
    }
};
} // namespace muxrt::cuda
