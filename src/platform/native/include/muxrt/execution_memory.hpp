// One reservation per execution cursor. All accesses and releases are serialized
// by the worker. Device providers must order reuse on a single stream or fence it.
#pragma once
#include "model_worker.hpp"
#include "program_memory.hpp"
#include <exception>
#include <iterator>
#include <list>
#include <limits>
#include <vector>

namespace muxrt::execution {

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
    struct Span { uint64_t offset, size; bool free; bool fixed = false; };
    using Spans = std::list<Span>;
    using Iter = Spans::iterator;

    struct Storage {
        std::shared_ptr<SessionMemory::Source> source;
        BufferStats stats;
        Spans spans, fixed;
        std::vector<Iter> slots;
        unsigned char* base;
        explicit Storage(std::shared_ptr<SessionMemory::Source> s)
            : source(std::move(s)), stats{source->bytes} {
            if (source->failure) std::rethrow_exception(source->failure);
            uint64_t offset = 0;
            for (auto size : source->scratch) {
                slots.push_back(fixed.insert(fixed.end(), {offset, size, true, true}));
                offset += size;
            }
            if (offset < source->bytes) spans.push_back({offset, source->bytes-offset, true});
            base = static_cast<unsigned char*>(source->memory->take(source->bytes, "execution session"));
            if (!base) throw std::bad_alloc();
        }
        ~Storage() {
            try { source->memory->release(base); }
            catch (...) { source->failure = std::current_exception(); }
        }
        void release(Iter it) noexcept {
            stats.live -= it->size;
            it->free = true;
            if (it->fixed) return;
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
    };
    struct Lease {
        std::shared_ptr<Storage> owner;
        Iter span;
        Lease(std::shared_ptr<Storage> s, Iter it) : owner(std::move(s)), span(it) {}
        ~Lease() { owner->release(span); }
    };
    std::shared_ptr<Storage> storage;
public:
    class Buffer {
        friend class BufferArena;
        std::shared_ptr<Lease> lease;
        uint64_t length;
        Buffer(std::shared_ptr<Lease> l, uint64_t bytes) : lease(std::move(l)), length(bytes) {}
    public:
        uint64_t size() const { return length; }
        const std::string& domain() const { return lease->owner->source->domain; }
        const void* data() const { return lease->owner->base + lease->span->offset; }
        void* writable() {
            if (!lease.unique()) throw std::logic_error("shared execution buffer");
            return lease->owner->base + lease->span->offset;
        }
    };

    explicit BufferArena(const SessionMemory& config) {
        if (config.source) storage = std::make_shared<Storage>(config.source);
    }
    const std::string& domain() const {
        if (!storage) throw std::logic_error("no session memory configured");
        return storage->source->domain;
    }
    static uint64_t charge(uint64_t bytes) {
        if (!bytes || bytes > UINT64_MAX - 255) throw std::length_error("invalid execution buffer size");
        return (bytes + 255) & ~uint64_t(255);
    }
    std::weak_ptr<const void> reservation() const { return storage; }
    bool owns(const Buffer& b) const { return b.lease->owner == storage; }
    BufferStats stats() const { return storage ? storage->stats : BufferStats{}; }

private:
    Buffer acquire(Iter span, uint64_t bytes) const {
        auto& s = *storage;
        span->free = false;
        s.stats.live += span->size;
        try {
            auto lease = std::make_shared<Lease>(storage, span);
            s.stats.peak = std::max(s.stats.peak, s.stats.live);
            ++s.stats.allocations;
            return Buffer(std::move(lease), bytes);
        } catch (...) {
            s.release(span);
            throw;
        }
    }
public:
    // A fixed slot never participates in page allocation or coalescing.
    Buffer claim(size_t slot, uint64_t bytes) const {
        if (!storage) throw std::logic_error("no session memory configured");
        auto span = storage->slots.at(slot);
        if (!span->free) throw std::logic_error("scratch slot still live");
        if (!bytes || bytes > span->size) throw std::length_error("scratch slot too small");
        return acquire(span, bytes);
    }

    template<class Evict>
    Buffer allocate(uint64_t bytes, Evict evict) {
        if (!storage) throw std::logic_error("no session memory configured");
        auto& s = *storage;
        if (!bytes || bytes > s.stats.capacity)
            throw std::length_error("invalid execution buffer size");
        const uint64_t size = charge(bytes);
        for (int attempt = 0; attempt < 2; ++attempt) {
            auto best = s.spans.end();
            for (auto it = s.spans.begin(); it != s.spans.end(); ++it) {
                if (!it->free || it->size < size) continue;
                if (best == s.spans.end() || best->size > it->size) best = it;
                if (it->size == size) break;
            }
            if (best != s.spans.end()) {
                if (best->size > size) {
                    s.spans.insert(std::next(best), {best->offset + size, best->size - size, true});
                    best->size = size;
                }
                return acquire(best, bytes);
            }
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
