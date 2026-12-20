// Device-independent suballocation. The caller serializes access and orders
// device work before reusing a released range.
#pragma once
#include <cstdint>
#include <iterator>
#include <list>
#include <stdexcept>

namespace muxrt::execution::detail {
class BufferRanges {
public:
    struct Span { uint64_t offset, size; bool free; bool fixed = false; uint64_t holders = 0; };
    using Spans = std::list<Span>;
    using Iter = Spans::iterator;
    enum class Fit { first, best };

    static uint64_t charge(uint64_t bytes) {
        if (!bytes || bytes > UINT64_MAX - 255) throw std::length_error("invalid execution buffer size");
        return (bytes + 255) & ~uint64_t(255);
    }
    BufferRanges(uint64_t offset, uint64_t bytes) {
        if (offset % 256 || bytes % 256 || bytes > UINT64_MAX-offset)
            throw std::invalid_argument("invalid execution range");
        if (bytes) spans.push_back({offset, bytes, true});
    }
    Iter end() { return spans.end(); }

    // Stable iterators let leases outlive their producers. Split only
    // after selecting the range, and never allocate metadata on release.
    Iter take(uint64_t bytes, Fit fit) {
        const auto size = charge(bytes);
        auto best = spans.end();
        for (auto it = spans.begin(); it != spans.end(); ++it) {
            if (!it->free || it->size < size) continue;
            if (best == spans.end() || best->size > it->size) best = it;
            if (fit == Fit::first || it->size == size) break;
        }
        if (best != spans.end()) {
            if (best->size > size) {
                spans.insert(std::next(best), {best->offset + size, best->size - size, true});
                best->size = size;
            }
            best->free = false;
        }
        return best;
    }
    void release(Iter it) noexcept {
        it->free = true;
        auto next = std::next(it);
        if (next != spans.end() && next->free) {
            it->size += next->size;
            spans.erase(next);
        }
        if (it != spans.begin() && std::prev(it)->free) {
            std::prev(it)->size += it->size;
            spans.erase(it);
        }
    }
private:
    Spans spans;
};
} // namespace muxrt::execution::detail
