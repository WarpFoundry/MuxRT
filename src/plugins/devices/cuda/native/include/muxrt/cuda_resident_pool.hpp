// Native CUDA allocations with a host-adjustable quota. For workers that
// allocate at safe points; fixed pools retain their separate readiness ABI.
#pragma once
#include <muxrt/step_program.hpp>
#include <cuda_runtime_api.h>
#include <iterator>
#include <map>
#include <unordered_map>

namespace muxrt {
class CudaResidentPool final : public ProgramMemory, public ResidentPool {
    static constexpr uint64_t MiB = 1ull << 20;
    const std::string domain;
    const uint64_t ceiling;
    uint64_t limit, used = 0, peak = 0;
    std::unordered_map<void*, uint64_t> blocks;

    // Live pointers and relinquished blocks are disjoint. Both count toward
    // the allocation and its peak until cudaFree has actually succeeded.
    std::multimap<uint64_t, void*> idle;
    uint64_t cached = 0;
    bool recycling = false;

    uint64_t discard(std::multimap<uint64_t, void*>::iterator it) {
        check(cudaFree(it->second));
        const auto bytes = it->first;
        idle.erase(it);
        used -= bytes;
        cached -= bytes;
        return bytes;
    }
    static void check(cudaError_t result) {
        if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
    }
    void validate(const std::string& key) const {
        if (key != domain) throw std::invalid_argument("wrong CUDA pool domain");
    }

public:
    // The plan budgets context and non-pool bytes separately. The optional
    // growth allowance is a ceiling, not an initial grant.
    CudaResidentPool(std::string key, uint64_t initial_mib, uint64_t growth_mib = 0)
        : domain(std::move(key)), ceiling(initial_mib + growth_mib), limit(initial_mib * MiB) {
        if (domain.empty() || ceiling < initial_mib || ceiling > UINT64_MAX / MiB)
            throw std::invalid_argument("invalid CUDA resident pool");
    }
    CudaResidentPool(const CudaResidentPool&) = delete;
    CudaResidentPool& operator=(const CudaResidentPool&) = delete;
    ~CudaResidentPool() override {
        for (const auto& item : idle) cudaFree(item.second);
        for (const auto& item : blocks) cudaFree(item.first);
    }
    void* take(uint64_t bytes, const std::string& purpose) override {
        if (!bytes || bytes > limit - (used - cached))
            throw std::runtime_error("CUDA resident quota exceeded: " + purpose);
        if (auto it = idle.find(bytes); it != idle.end()) {
            auto* block = it->second;
            blocks.emplace(block, bytes);
            idle.erase(it);
            cached -= bytes;
            return block;
        }
        while (bytes > limit - used) discard(std::prev(idle.end()));
        void* block = nullptr;
        check(cudaMalloc(&block, bytes));
        try {
            blocks.emplace(block, bytes);
        } catch (...) {
            cudaFree(block);
            throw;
        }
        used += bytes;
        peak = std::max(peak, used);
        return block;
    }
    void release(void* block) override {
        auto it = blocks.find(block);
        if (it == blocks.end()) throw std::invalid_argument("unknown CUDA resident block");
        check(cudaFree(block));
        used -= it->second;
        blocks.erase(it);
    }
    // Caller has finished all device access and gives up ownership. Only
    // whole MiB blocks can be returned under the ABI 1 credit protocol.
    void recycle(void* block) {
        auto it = blocks.find(block);
        if (it == blocks.end() || it->second % MiB)
            throw std::invalid_argument("expected a live whole-MiB CUDA block");
        idle.emplace(it->second, block);
        cached += it->second;
        blocks.erase(it);
        recycling = true;
    }
    Json reclaimable_mib() const override {
        if (!recycling) return nullptr;
        return {{domain, cached / MiB}};
    }
    uint64_t trim(const std::string& key, uint64_t mib) override {
        validate(key);
        uint64_t released = 0;
        while (released < mib && !idle.empty()) {
            // Choose the smallest block covering the gap, or the largest
            // available. Never split a device allocation or touch live data.
            const auto need = std::min(mib - released, cached / MiB);
            auto it = idle.lower_bound(need * MiB);
            if (it == idle.end()) it = std::prev(idle.end());
            const auto bytes = discard(it);
            limit -= bytes;
            released += bytes / MiB;
        }
        return released;
    }
    uint64_t used_bytes() const override { return used; }
    uint64_t grant_bytes() const override { return limit; }
    uint64_t high_water_bytes() const override { return peak; }
    Json report() const override {
        Json row = {{"quota", limit}, {"allocated", used},
                    {"revocable_mib", (limit - used) / MiB}};
        if (recycling) row["cache_reclaimable_mib"] = cached / MiB;
        return {{domain, std::move(row)}};
    }
    uint64_t revoke(const std::string& key, uint64_t mib) override {
        validate(key);
        const auto returned = std::min(mib, (limit - used) / MiB);
        limit -= returned * MiB;
        return returned;
    }
    void grow(const std::string& key, uint64_t mib) override {
        validate(key);
        if (mib > ceiling - limit / MiB)
            throw std::invalid_argument("CUDA grant exceeds plan ceiling");
        limit += mib * MiB;
    }
};
} // namespace muxrt
