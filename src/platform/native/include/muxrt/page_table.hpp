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
    const uint32_t width_;
public:
    PagePool(uint32_t pages, uint32_t width, uint32_t first = 0) : width_(width) {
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
            pool_.free_.push_back(pages_.back());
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
        if (pending_) throw std::logic_error("overlapping page appends");
        if (!n || n > UINT32_MAX - length_) throw std::length_error("invalid append size");
        const auto need = count(length_ + n);
        if (need - pages_.size() > pool_.available())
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
