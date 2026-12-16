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
class SwappableArena final : public ResidentPool, public SessionStorage {
    static constexpr uint64_t MiB = 1ull << 20;
    const uint64_t segment;
    struct Slot { uint64_t last = 0, start = 0; bool active = false; };
    std::vector<Slot> state;
    std::vector<uint32_t> order;
    uint64_t clock = 0;
    // Device layout is stripe-major. Spill storage is slot-major, with
    // inactive slots first. Freeze the permutation until all grants return.
    void rank_slots() {
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            if (state[a].active != state[b].active) return !state[a].active;
            if (state[a].last != state[b].last) return state[a].last < state[b].last;
            return a > b;
        });
        for (size_t i = 0; i < order.size(); ++i)
            state[order[i]].start = i * (bytes / order.size());
    }
    uint64_t offset_of(uint64_t pos) const {
        const auto span = bytes / order.size();
        return (pos % span) * order.size() + order[pos / span] * segment;
    }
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
            unmap(base + (evicted ? offset_of(offset) : offset), segment);
        free_range(base, bytes);
        base = 0;
    }

public:
    SwappableArena(std::string key, uint64_t size, uint64_t host_mib,
                   uint32_t partitions = 1, uint64_t stripe = 16 * MiB)
        : segment(stripe), domain(std::move(key)), bytes(size), capacity(host_mib * MiB) {
        if (domain.empty() || !capacity || host_mib > bytes / MiB || !segment ||
            segment % MiB || !partitions || bytes % partitions ||
            capacity % segment || (bytes / partitions) % segment)
            throw std::invalid_argument("invalid swap capacity or alignment");
        state.resize(partitions);
        for (uint32_t i = 0; i < partitions; ++i) order.push_back(i);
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
    uint32_t slots() const override { return static_cast<uint32_t>(state.size()); }
    void touch(uint32_t slot, bool active) noexcept override {
        state[slot].active = active;
        state[slot].last = ++clock;
    }
    bool available(uint32_t slot) const override { return evicted <= state.at(slot).start; }
    Json wait_for(uint32_t slot) const override {
        return {{"phase","cache_wait"}, {"telemetry", {{"cache_wait_domain",domain},
                            {"cache_debt_target_mib",state.at(slot).start / MiB}}}};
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
        if (!evicted) rank_slots();
        const auto start = evicted;
        while (evicted < capacity && (evicted - start) / MiB < mib) {
            try {
                check(cudaMemcpy(host.get() + evicted, reinterpret_cast<void*>(base + offset_of(evicted)),
                                 segment, cudaMemcpyDeviceToHost));
                check(unmap(base + offset_of(evicted), segment));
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
                attach(offset_of(start - segment));
                start -= segment;
                check(cudaMemcpy(reinterpret_cast<void*>(base + offset_of(start)), host.get() + start,
                                 segment, cudaMemcpyHostToDevice));
            }
            check(cudaDeviceSynchronize());
        } catch (...) {
            // Keep all original host copies and the previous credit on failure.
            cudaDeviceSynchronize();
            for (auto pos = start; pos < evicted; pos += segment) unmap(base + offset_of(pos), segment);
            throw;
        }
        credit = paid - (evicted - start);
        evicted = start;
    }
};
} // namespace muxrt::cuda
