// Shape-only inspection and execution use identical first-fit placement.
// The caller owns the backing grant and must keep it live through all uses.
#pragma once
#include "buffer_ranges.hpp"
#include <algorithm>
#include <memory>

namespace muxrt::execution {
template<class T>
class FixedWorkspace {
    using Ranges = detail::BufferRanges;
    static_assert(256 % alignof(T) == 0);
    std::shared_ptr<Ranges> ranges;
    uint64_t limit, extent = 0;
    unsigned char* base = nullptr;
public:
    explicit FixedWorkspace(uint64_t ceiling)
        : ranges(std::make_shared<Ranges>(0, ceiling)), limit(ceiling) {
        if (!ceiling || ceiling > SIZE_MAX) throw std::invalid_argument("invalid workspace capacity");
    }
    FixedWorkspace(const FixedWorkspace&) = delete;
    FixedWorkspace& operator=(const FixedWorkspace&) = delete;
    explicit operator bool() const { return base != nullptr; }
    uint64_t bytes() const { return base ? limit : extent; }

    void bind(void* ptr, uint64_t capacity) {
        if (base || !extent || ranges.use_count() != 1) throw std::logic_error("unfinished workspace inspection");
        if (!ptr || reinterpret_cast<uintptr_t>(ptr) % 256 || capacity < extent || capacity > limit)
            throw std::invalid_argument("invalid workspace grant");
        ranges = std::make_shared<Ranges>(0, capacity);
        base = static_cast<unsigned char*>(ptr);
        limit = capacity;
    }
    std::shared_ptr<T> take(uint64_t count) {
        if (count > limit/sizeof(T)) throw std::length_error("workspace request exceeds grant");
        auto span = ranges->take(count*sizeof(T), Ranges::Fit::first);
        if (span == ranges->end()) throw std::runtime_error("workspace has no contiguous space");
        extent = std::max(extent, span->offset+span->size);
        // A null inspection address still carries a lease for every alias.
        auto ptr = base ? reinterpret_cast<T*>(base+span->offset) : nullptr;
        return {ptr, [owner=ranges,span](T*) mutable noexcept { owner->release(span); owner.reset(); }};
    }
};
} // namespace muxrt::execution
