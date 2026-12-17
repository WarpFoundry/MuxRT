#pragma once
#include <cstdint>
#include <string>

namespace muxrt {
// Memory a step program draws from. `take` throws instead of growing past the grant.
// `release` returns a block for reuse; memory that cannot reuse blocks keeps them counted.
class ProgramMemory {
public:
    virtual ~ProgramMemory() = default;
    virtual void* take(uint64_t bytes, const std::string& purpose) = 0;
    virtual void release(void* block) = 0;
    // Bytes currently taken and not released.
    virtual uint64_t used_bytes() const = 0;
    virtual uint64_t grant_bytes() const = 0;
    virtual uint64_t high_water_bytes() const = 0;
};
} // namespace muxrt
