// Per-worker, single-threaded, immutable KV checkpoints. The serving
// application owns the trust boundary and chooses the reuse scope.
#pragma once
#include <muxrt/page_table.hpp>
#include <list>
#include <string>

namespace muxrt::llm {
class PrefixCache {
    struct Entry {
        std::string scope;
        uint32_t chunk;
        std::vector<int32_t> ids;
        PageTable pages;
        Entry(PagePool& pool, const std::string& key, uint32_t cap,
              const std::vector<int32_t>& prompt, uint32_t n, const PageTable& source)
            : scope(key), chunk(cap), ids(prompt.begin(), prompt.begin()+n), pages(pool) {
            pages.share_prefix(source,n);
        }
    };
    PagePool& pool_;
    const uint32_t capacity_;
    std::list<Entry> entries_;
    uint64_t evictions_ = 0;

    auto find(const std::string& scope, uint32_t chunk, const std::vector<int32_t>& ids, uint32_t n) {
        return std::find_if(entries_.begin(),entries_.end(),[&](const Entry& entry) {
            return entry.chunk == chunk && entry.scope == scope && entry.ids.size() == n &&
                   std::equal(entry.ids.begin(),entry.ids.end(),ids.begin());
        });
    }
public:
    PrefixCache(PagePool& pool, uint32_t entries) : pool_(pool), capacity_(entries) {
        if (!entries || entries > 64) throw std::invalid_argument("invalid KV prefix capacity");
    }
    uint32_t capacity() const { return capacity_; }
    uint64_t evictions() const { return evictions_; }

    bool acquire(PageTable& target, const std::string& scope, uint32_t chunk,
                 const std::vector<int32_t>& ids, uint32_t n, bool promote) {
        if (scope.empty() || !n || n>=ids.size() || n%pool_.width())
            throw std::invalid_argument("invalid KV prefix range");
        auto found = find(scope,chunk,ids,n);
        if (found == entries_.end()) return false;
        target.share_prefix(found->pages,n);
        if (promote) entries_.splice(entries_.begin(),entries_,found);
        return true;
    }
    void publish(const PageTable& source, const std::string& scope, uint32_t chunk,
                 const std::vector<int32_t>& ids, uint32_t n) {
        if (scope.empty() || !n || n>=ids.size() || n%pool_.width())
            throw std::invalid_argument("invalid KV prefix range");
        if (find(scope,chunk,ids,n)!=entries_.end()) return;
        entries_.emplace_front(pool_,scope,chunk,ids,n,source);
        if (entries_.size()>capacity_) {
            entries_.pop_back();
            ++evictions_;
        }
    }
    // Dropping cache ownership cannot reclaim pages held by a live reader.
    void make_room(uint32_t need) {
        auto cursor = entries_.end();
        while (pool_.available() < need && cursor != entries_.begin()) {
            --cursor;
            if (!cursor->pages.reclaimable_pages()) continue;
            cursor = entries_.erase(cursor);
            ++evictions_;
        }
    }
};
} // namespace muxrt::llm
