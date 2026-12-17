#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace muxrt {
// A bucket is a physical extent. Only operators with explicit padding and
// masking semantics may substitute it for the request's logical extent.
inline uint32_t bucket_for_rows(const std::vector<uint32_t>& sorted, uint64_t rows) {
    auto it = std::lower_bound(sorted.begin(), sorted.end(), rows);
    if (it == sorted.end())
        throw std::runtime_error("no step program bucket holds " + std::to_string(rows) + " rows");
    return *it;
}

class ShapeBuckets {
    std::vector<uint32_t> extents;
public:
    explicit ShapeBuckets(std::vector<uint32_t> sizes) : extents(std::move(sizes)) {
        std::sort(extents.begin(), extents.end());
        if (extents.empty() || !extents.front() ||
            std::adjacent_find(extents.begin(), extents.end()) != extents.end())
            throw std::invalid_argument("expected distinct positive shape buckets");
    }
    uint32_t operator()(uint64_t rows) const {
        if (!rows) throw std::invalid_argument("empty row extent");
        return bucket_for_rows(extents, rows);
    }
};
} // namespace muxrt
