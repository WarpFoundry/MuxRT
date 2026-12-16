// Native CUDA allocations with a host-adjustable quota. For workers that
// allocate at safe points; fixed pools retain their separate readiness ABI.
#pragma once
#include <muxrt/step_program.hpp>
#include <cuda_runtime_api.h>
#include <unordered_map>

namespace muxrt {
class CudaResidentPool final : public ProgramMemory, public ResidentPool {
    static constexpr uint64_t MiB = 1ull << 20;
    const std::string domain;
    const uint64_t ceiling;
    uint64_t limit, used = 0, peak = 0;
    std::unordered_map<void*, uint64_t> blocks;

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
        for (const auto& item : blocks) cudaFree(item.first);
    }
    void* take(uint64_t bytes, const std::string& purpose) override {
        if (!bytes || bytes > limit - used)
            throw std::runtime_error("CUDA resident quota exceeded: " + purpose);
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
    uint64_t used_bytes() const override { return used; }
    uint64_t grant_bytes() const override { return limit; }
    uint64_t high_water_bytes() const override { return peak; }
    Json report() const override {
        return {{domain, {{"quota", limit}, {"allocated", used},
                          {"revocable_mib", (limit - used) / MiB}}}};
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
