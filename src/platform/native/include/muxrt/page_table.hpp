// Fixed-capacity logical pages for single-threaded cooperative workers.
// The backend owns storage and must finish access before commit or rollback.
#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace muxrt {
class PageTable;
class PagePool {
    friend class PageTable;
    std::vector<uint32_t> free_;
    const uint32_t width_, first_, capacity_;
    // Additional owners beyond the original lease. Allocated on first share.
    std::vector<uint32_t> extra_;
    void release(uint32_t id) noexcept {
        if (!extra_.empty() && extra_[id - first_]) --extra_[id - first_];
        else free_.push_back(id);
    }
public:
    PagePool(uint32_t pages, uint32_t width, uint32_t first = 0) : width_(width), first_(first), capacity_(pages) {
        if (!pages || !width) throw std::invalid_argument("empty page pool");
        if (pages - 1 > UINT32_MAX - first) throw std::length_error("page range overflow");
        free_.reserve(pages);
        while (pages) free_.push_back(first + --pages);
    }
    PagePool(const PagePool&) = delete;
    PagePool& operator=(const PagePool&) = delete;
    uint32_t available() const { return static_cast<uint32_t>(free_.size()); }
    uint32_t width() const { return width_; }
};

// Views are borrowed only for the current operation. Indices address pages
// within one instance's backing allocation, never raw device pointers.
struct PageView {
    const uint32_t* ids;
    uint32_t count;
    uint32_t width;
    uint32_t committed;
    uint32_t pending;
};

class PageTable {
    PagePool& pool_;
    std::vector<uint32_t> pages_;
    uint32_t length_ = 0;
    uint32_t pending_ = 0;

    uint32_t count(uint32_t length) const {
        return length ? 1 + (length - 1) / pool_.width_ : 0;
    }
    void trim(uint32_t keep) noexcept {
        while (pages_.size() > keep) {
            pool_.release(pages_.back());
            pages_.pop_back();
        }
    }
    void settle(uint32_t accepted) noexcept {
        length_ += accepted;
        pending_ = 0;
        trim(count(length_));
    }

public:
    explicit PageTable(PagePool& pool) : pool_(pool) {}
    PageTable(const PageTable&) = delete;
    PageTable& operator=(const PageTable&) = delete;
    ~PageTable() { trim(0); }
    uint32_t length() const { return length_; }

    PageView committed_view() const {
        if (pending_) throw std::logic_error("unsettled page view");
        return {pages_.data(),static_cast<uint32_t>(pages_.size()),pool_.width(),length_,0};
    }
    bool belongs_to(const PagePool& pool) const { return &pool_ == &pool; }

    // Pages that would return to the pool if this owner released its leases.
    uint32_t reclaimable_pages() const {
        if (pool_.extra_.empty()) return static_cast<uint32_t>(pages_.size());
        return static_cast<uint32_t>(std::count_if(pages_.begin(), pages_.end(),
            [this](uint32_t id) { return pool_.extra_[id - pool_.first_] == 0; }));
    }

    uint32_t additional_pages(uint32_t n) const {
        if (pending_) throw std::logic_error("overlapping page appends");
        if (!n || n > UINT32_MAX - length_) throw std::length_error("invalid append size");
        return count(length_ + n) - static_cast<uint32_t>(pages_.size());
    }

    // Import committed whole pages only. Future appends always start on a
    // fresh page. No refcount is changed until all fallible work has succeeded.
    void share_prefix(const PageTable& source, uint32_t tokens) {
        if (&source.pool_ != &pool_ || pending_ || length_ || source.pending_ ||
            !tokens || tokens > source.length_ || tokens % pool_.width_)
            throw std::logic_error("invalid shared KV prefix");
        const auto size = count(tokens);
        if (pool_.extra_.empty()) pool_.extra_.resize(pool_.capacity_);
        const auto end = source.pages_.begin() + size;
        for (auto it = source.pages_.begin(); it != end; ++it)
            if (pool_.extra_[*it - pool_.first_] == UINT32_MAX)
                throw std::overflow_error("too many page leases");
        pages_.assign(source.pages_.begin(), end);
        for (auto id : pages_) ++pool_.extra_[id - pool_.first_];
        length_ = tokens;
    }

    class Append {
        PageTable* table_;
        friend class PageTable;
        explicit Append(PageTable& table) : table_(&table) {}
    public:
        Append(const Append&) = delete;
        Append& operator=(const Append&) = delete;
        Append(Append&& other) noexcept : table_(other.table_) { other.table_ = nullptr; }
        ~Append() { if (table_) table_->settle(0); }
        PageView view() const {
            if (!table_) throw std::logic_error("append already settled");
            return {table_->pages_.data(), static_cast<uint32_t>(table_->pages_.size()),
                    table_->pool_.width(), table_->length_, table_->pending_};
        }
        void commit(uint32_t accepted) {
            if (!table_ || accepted > table_->pending_)
                throw std::logic_error("invalid page commit");
            table_->settle(accepted);
            table_ = nullptr;
        }
    };

    // The table must outlive its append. A rejected suffix is never visible to
    // the next step, even if it occupied a partially committed physical page.
    Append append(uint32_t n) {
        const auto extra = additional_pages(n);
        const auto need = pages_.size() + extra;
        if (extra > pool_.available())
            throw std::length_error("page pool exhausted");
        // Reserve host metadata before taking any pages. Repeated one-token
        // appends must not copy the entire index on every page boundary.
        if (need > pages_.capacity()) {
            const auto growth = pages_.capacity() + pages_.capacity() / 2;
            const auto available = pages_.size() + pool_.available();
            pages_.reserve(std::max<std::size_t>(need, std::min(growth, available)));
        }
        while (pages_.size() < need) {
            pages_.push_back(pool_.free_.back());
            pool_.free_.pop_back();
        }
        pending_ = n;
        return Append(*this);
    }
};
} // namespace muxrt
