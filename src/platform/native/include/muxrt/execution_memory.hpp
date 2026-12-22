// One reservation per execution cursor. All accesses and releases are serialized
// by the worker. Device providers must order reuse on a single stream or fence it.
#pragma once
#include "model_worker.hpp"
#include "program_memory.hpp"
#include <exception>
#include "buffer_ranges.hpp"
#include <limits>
#include <vector>

namespace muxrt::execution {

inline uint64_t workspace_sum(uint64_t used, uint64_t extra) {
    if (extra>UINT64_MAX-used) throw std::overflow_error("execution workspace overflow");
    return used+extra;
}

struct BufferStats {
    uint64_t capacity = 0, live = 0, peak = 0, allocations = 0, pressure = 0;
};

class SessionMemory {
    struct Source {
        std::shared_ptr<ProgramMemory> memory;
        uint64_t bytes;
        std::string domain;
        std::exception_ptr failure;
        std::vector<uint64_t> scratch;
    };
    std::shared_ptr<Source> source;
    friend class BufferArena;

public:
    SessionMemory() = default;
    SessionMemory(const Json& plan, const std::string& domain,
                  std::shared_ptr<ProgramMemory> memory, uint64_t bytes,
                  std::vector<uint64_t> scratch = {}) {
        const auto& budget = plan.at("session_mib").at(domain);
        if (!memory || !budget.is_number_integer() || budget < 0 || !bytes ||
            bytes > std::numeric_limits<size_t>::max() || bytes % 256 ||
            (bytes - 1) / (1ull << 20) >= budget.get<uint64_t>() ||
            bytes > memory->grant_bytes())
            throw std::invalid_argument("invalid execution session reservation");
        auto remaining = bytes;
        for (auto size : scratch) {
            if (!size || size % 256 || size > remaining)
                throw std::invalid_argument("invalid execution scratch layout");
            remaining -= size;
        }
        source = std::make_shared<Source>(Source{std::move(memory), bytes, domain, {}, std::move(scratch)});
    }
};

class BufferArena {
    using Ranges = detail::BufferRanges;
    using Iter = Ranges::Iter;

    struct Storage {
        std::shared_ptr<SessionMemory::Source> source;
        BufferStats stats;
        Ranges spans;
        Ranges::Spans fixed;
        std::vector<Iter> slots;
        unsigned char* base;
        explicit Storage(std::shared_ptr<SessionMemory::Source> s)
            : source(std::move(s)), stats{source->bytes}, spans(0, 0) {
            if (source->failure) std::rethrow_exception(source->failure);
            uint64_t offset = 0;
            for (auto size : source->scratch) {
                slots.push_back(fixed.insert(fixed.end(), {offset, size, true, true}));
                offset += size;
            }
            spans = Ranges(offset, source->bytes-offset);
            base = static_cast<unsigned char*>(source->memory->take(source->bytes, "execution session"));
            if (!base) throw std::bad_alloc();
        }
        ~Storage() {
            try { source->memory->release(base); }
            catch (...) { source->failure = std::current_exception(); }
        }
        void release(Iter it) noexcept {
            stats.live -= it->size;
            if (it->fixed) it->free = true;
            else spans.release(it);
        }
    };
    std::shared_ptr<Storage> storage;
public:
    class Buffer {
        friend class BufferArena;
        // Span iterators stay valid until the last handle returns the range.
        // The worker serializes handle changes, including snapshot release.
        std::shared_ptr<Storage> owner;
        Iter span;
        uint64_t length;
        Buffer(std::shared_ptr<Storage> s, Iter it, uint64_t bytes) noexcept
            : owner(std::move(s)), span(it), length(bytes) { ++span->holders; }
    public:
        Buffer(const Buffer& other) noexcept
            : owner(other.owner), span(other.span), length(other.length) {
            if (owner) ++span->holders;
        }
        Buffer(Buffer&&) noexcept = default;
        Buffer& operator=(Buffer other) noexcept {
            owner.swap(other.owner);
            std::swap(span, other.span);
            std::swap(length, other.length);
            return *this;
        }
        ~Buffer() {
            if (owner && !--span->holders) owner->release(span);
        }
        uint64_t size() const { return length; }
        const std::string& domain() const { return owner->source->domain; }
        const void* data() const { return owner->base + span->offset; }
        void* writable() {
            if (span->holders != 1) throw std::logic_error("shared execution buffer");
            return owner->base + span->offset;
        }
    };

    explicit BufferArena(const SessionMemory& config) {
        if (config.source) storage = std::make_shared<Storage>(config.source);
    }
    const std::string& domain() const {
        if (!storage) throw std::logic_error("no session memory configured");
        return storage->source->domain;
    }
    static uint64_t charge(uint64_t bytes) { return Ranges::charge(bytes); }
    std::weak_ptr<const void> reservation() const { return storage; }
    bool owns(const Buffer& b) const { return b.owner == storage; }
    BufferStats stats() const { return storage ? storage->stats : BufferStats{}; }

private:
    Buffer acquire(Iter span, uint64_t bytes) const {
        auto& s = *storage;
        s.stats.live += span->size;
        s.stats.peak = std::max(s.stats.peak, s.stats.live);
        ++s.stats.allocations;
        return Buffer(storage, span, bytes);
    }
public:
    // A fixed slot never participates in page allocation or coalescing.
    Buffer claim(size_t slot, uint64_t bytes) const {
        if (!storage) throw std::logic_error("no session memory configured");
        auto span = storage->slots.at(slot);
        if (!span->free) throw std::logic_error("scratch slot still live");
        if (!bytes || bytes > span->size) throw std::length_error("scratch slot too small");
        span->free = false;
        return acquire(span, bytes);
    }

    // A recurrent writer must never overwrite a committed or pinned value.
    // Select by actual lease ownership, independent of token count and retries.
    Buffer claim_pair(size_t first, uint64_t bytes) const {
        if (!storage || first >= storage->slots.size() || storage->slots.size()-first < 2)
            throw std::invalid_argument("invalid recurrent slot pair");
        return claim(storage->slots[first]->free ? first : first+1,bytes);
    }

    template<class Evict>
    Buffer allocate(uint64_t bytes, Evict evict) {
        if (!storage) throw std::logic_error("no session memory configured");
        auto& s = *storage;
        if (!bytes || bytes > s.stats.capacity)
            throw std::length_error("invalid execution buffer size");
        for (int attempt = 0; attempt < 2; ++attempt) {
            auto span = s.spans.take(bytes, Ranges::Fit::best);
            if (span != s.spans.end()) return acquire(span, bytes);
            if (!attempt) {
                ++s.stats.pressure;
                evict();
            }
        }
        throw std::runtime_error("execution session has no contiguous space");
    }
};
using Buffer = BufferArena::Buffer;
} // namespace muxrt::execution
