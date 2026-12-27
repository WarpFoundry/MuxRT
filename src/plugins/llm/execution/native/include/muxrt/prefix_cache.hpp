// Per-worker, single-threaded, immutable KV checkpoints. The serving
// application owns the trust boundary and chooses the reuse scope.
#pragma once
#include <muxrt/prefix_host.hpp>
#include <list>
#include <string>

namespace muxrt::llm {
class PrefixCache {
    struct Entry {
        std::string scope;
        uint32_t chunk;
        std::vector<int32_t> ids;
        PageTable pages;
        double ns_per_page = 0, base = 0;
        uint64_t prefill_ns = 0;
        unsigned weight = 1;
        double priority() const { return base + weight * ns_per_page; }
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

    std::unique_ptr<PrefixHost> host_;
    const bool cost_;
    double age_ = 0;

    // Entries own disjoint sets of whole pages. Under pressure, a live
    // reader pins the entire set. At the entry limit we can drop a lease
    // even if its physical pages will outlive the cache entry.
    bool evict(bool pressure) {
        auto victim = entries_.end();
        for (auto it = entries_.end(); it != entries_.begin();) {
            --it;
            if (pressure && !it->pages.reclaimable_pages()) continue;
            if (victim == entries_.end() || it->priority() < victim->priority())
                victim = it;
            if (!cost_) break;
        }
        if (victim == entries_.end()) return false;
        if (host_) host_->save(victim->scope,victim->chunk,victim->ids,
                               victim->pages.committed_view(),victim->prefill_ns);
        if (cost_) age_ = std::max(age_,victim->priority());
        entries_.erase(victim);
        ++evictions_;
        return true;
    }

    auto find(const std::string& scope, uint32_t chunk, const std::vector<int32_t>& ids, uint32_t n) {
        return std::find_if(entries_.begin(),entries_.end(),[&](const Entry& entry) {
            return entry.chunk == chunk && entry.scope == scope && entry.ids.size() == n &&
                   std::equal(entry.ids.begin(),entry.ids.end(),ids.begin());
        });
    }
public:
    PrefixCache(PagePool& pool, uint32_t entries, bool cost = false)
        : pool_(pool), capacity_(entries), cost_(cost) {
        if (!entries || entries > 64) throw std::invalid_argument("invalid KV prefix capacity");
    }
    void enable_host(PrefixTransfer& transfer, size_t limit, size_t page_bytes) {
        host_ = std::make_unique<PrefixHost>(transfer,limit,page_bytes);
    }
    size_t host_limit() const { return host_ ? host_->limit() : 0; }
    size_t host_used() const { return host_ ? host_->used() : 0; }
    bool restore(PageTable& target, const std::string& scope, uint32_t chunk,
                 const std::vector<int32_t>& ids, uint32_t n, bool promote, uint64_t& prefill_ns) {
        if (!host_ || !n || n>=ids.size() || n%pool_.width() || !target.belongs_to(pool_) ||
            target.length() || n/pool_.width()>pool_.available()) return false;
        return host_->restore(target,scope,chunk,ids,n,promote,prefill_ns);
    }
    bool cost_aware() const { return cost_; }
    uint32_t capacity() const { return capacity_; }
    uint64_t evictions() const { return evictions_; }

    bool acquire(PageTable& target, const std::string& scope, uint32_t chunk,
                 const std::vector<int32_t>& ids, uint32_t n, bool promote) {
        if (scope.empty() || !n || n>=ids.size() || n%pool_.width())
            throw std::invalid_argument("invalid KV prefix range");
        auto found = find(scope,chunk,ids,n);
        if (found == entries_.end()) return false;
        target.share_prefix(found->pages,n);
        if (promote) {
            found->base = age_;
            found->weight = std::min(4u,found->weight+1);
            entries_.splice(entries_.begin(),entries_,found);
        }
        return true;
    }
    void publish(const PageTable& source, const std::string& scope, uint32_t chunk,
                 const std::vector<int32_t>& ids, uint32_t n, uint64_t prefill_ns = 0) {
        if (scope.empty() || !n || n>=ids.size() || n%pool_.width())
            throw std::invalid_argument("invalid KV prefix range");
        if (find(scope,chunk,ids,n)!=entries_.end()) return;
        // Acquire the lease before replacing anything so failed inserts
        // cannot discard a valid entry.
        std::list<Entry> incoming;
        incoming.emplace_front(pool_,scope,chunk,ids,n,source);
        if (entries_.size() == capacity_) evict(false);
        auto& entry = incoming.front();
        entry.prefill_ns = prefill_ns;
        entry.base = age_;
        entry.ns_per_page = double(prefill_ns) / (n / pool_.width());
        entries_.splice(entries_.begin(),incoming);
    }
    // Dropping cache ownership cannot reclaim pages held by a live reader.
    void make_room(uint32_t need) {
        while (pool_.available() < need && evict(true)) {}
    }
};
} // namespace muxrt::llm
