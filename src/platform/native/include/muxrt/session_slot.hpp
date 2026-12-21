#pragma once
#include <muxrt/program_memory.hpp>
#include <memory>
#include <stdexcept>
#include <utility>

namespace muxrt {
// Reserve one physical arena for a serial executor. Only the storage
// survives a lease. BufferArena rebuilds the allocation map and all
// logical state on each request. The executor fences work before reuse.
class SessionSlot final : public ProgramMemory {
    std::shared_ptr<ProgramMemory> backing;
    uint64_t capacity;
    void* storage;
    bool leased = false;

public:
    SessionSlot(std::shared_ptr<ProgramMemory> pool, uint64_t bytes)
        : backing(std::move(pool)), capacity(bytes) {
        if (!backing || !capacity || capacity > backing->grant_bytes())
            throw std::invalid_argument("invalid serial session reservation");
        storage = backing->take(capacity, "serial execution session");
        if (!storage) throw std::bad_alloc();
    }
    SessionSlot(const SessionSlot&) = delete;
    SessionSlot& operator=(const SessionSlot&) = delete;
    ~SessionSlot() override {
        try { backing->release(storage); }
        catch (...) { /* The backing pool owns outstanding blocks at teardown. */ }
    }
    void* take(uint64_t bytes, const std::string&) override {
        if (leased || bytes != capacity)
            throw std::logic_error("serial session unavailable or wrong size");
        leased = true;
        return storage;
    }
    void release(void* ptr) override {
        if (!leased || ptr != storage) throw std::logic_error("invalid serial session release");
        leased = false;
    }
    uint64_t used_bytes() const override { return leased ? capacity : 0; }
    uint64_t grant_bytes() const override { return capacity; }
    uint64_t high_water_bytes() const override { return capacity; }
};
} // namespace muxrt
