// Append one immutable row per committed turn. Page IDs are local to one
// state group. The provider maps page addresses in its own stream order.
#pragma once
#include "execution_memory.hpp"
#include "page_table.hpp"
#include <functional>
#include <optional>

namespace muxrt::execution {
struct RowLayout {
    uint32_t capacity, width;
    using Map = std::function<void(void* directory, uint32_t index, const void* page)>;
    Map map;
    uint32_t count() const {
        if (!capacity || !width || !map) throw std::invalid_argument("invalid tensor pages");
        return 1+(capacity-1)/width;
    }
    uint64_t directory_bytes() const { return uint64_t(count())*sizeof(uint64_t); }
    uint64_t page_bytes(uint64_t row) const {
        if (!row || !width || row > UINT64_MAX/width)
            throw std::length_error("invalid tensor page extent");
        return row*width;
    }
    uint64_t growth(uint64_t pos, uint64_t row) const {
        if (pos>=capacity || !width) throw std::length_error("tensor history is full");
        if (pos%width) return 0;
        auto size=BufferArena::charge(page_bytes(row));
        if (pos) return size;
        auto metadata=BufferArena::charge(directory_bytes());
        if (size>UINT64_MAX-metadata) throw std::length_error("tensor pages overflow");
        return size+metadata;
    }
};

class PagedRow {
    struct Page {
        Buffer buffer;
        unsigned char* base;
        explicit Page(Buffer b):buffer(std::move(b)),base(static_cast<unsigned char*>(buffer.writable())) {}
    };
    struct Store {
        std::shared_ptr<const RowLayout> layout;
        PagePool pool;
        PageTable table;
        Buffer directory;
        std::vector<Page> pages;
        uint64_t row_bytes;

        Store(std::shared_ptr<const RowLayout> l, Buffer b, uint64_t row)
            :layout(std::move(l)),pool(layout->count(),layout->width),table(pool),
             directory(std::move(b)),row_bytes(row) {
            pages.reserve(layout->count());
        }
    };
    std::shared_ptr<Store> store;
    std::optional<PageTable::Append> write;
    uint32_t length;
    bool grew=false;
    unsigned char* destination=nullptr;

    explicit PagedRow(std::shared_ptr<Store> s):store(std::move(s)),length(store->table.length()+1) {}
public:
    PagedRow(const PagedRow&)=delete;
    ~PagedRow() {
        if (write && grew) store->pages.pop_back();
    }

    template<class Allocate>
    static std::shared_ptr<PagedRow> stage(const std::shared_ptr<const RowLayout>& layout,
                                           const PagedRow* prev, const BufferArena& arena,
                                           uint64_t pos, uint64_t bytes, Allocate allocate) {
        layout->growth(pos,bytes);
        if (bool(pos)!=bool(prev)) throw std::invalid_argument("missing or unexpected page history");
        auto s=prev ? prev->store : std::make_shared<Store>(layout,allocate(layout->directory_bytes()),bytes);
        if (s->layout!=layout || s->row_bytes!=bytes || !arena.owns(s->directory) ||
            s->table.length()!=pos || (prev && prev->length!=pos))
            throw std::invalid_argument("incompatible page history");
        auto row=std::shared_ptr<PagedRow>(new PagedRow(s));
        row->write.emplace(s->table.append(1));
        auto view=row->write->view();
        auto id=view.ids[view.count-1];
        // A private pool starts at zero and returns rejected pages in LIFO order.
        if (pos%layout->width==0) {
            if (id!=s->pages.size()) throw std::logic_error("unexpected page index");
            s->pages.emplace_back(allocate(layout->page_bytes(bytes)));
            row->grew=true;
            layout->map(s->directory.writable(),id,s->pages.back().base);
        }
        row->destination=s->pages.at(id).base+(pos%layout->width)*bytes;
        return row;
    }

    void commit() noexcept {
        if (write) {
            write->commit(1);
            write.reset();
        }
    }
    const void* data() const { return destination; }
    void* writable() {
        if (!write) throw std::logic_error("committed tensor row");
        return destination;
    }
    uint64_t bytes() const { return store->row_bytes; }
    const std::string& domain() const { return store->directory.domain(); }
    uint32_t size() const { return length; }
    uint32_t width() const { return store->layout->width; }
    uint32_t count() const { return 1+(length-1)/width(); }
    const void* directory() const { return store->directory.data(); }
    const void* page(uint32_t id) const {
        if (id>=count()) throw std::out_of_range("page beyond committed view");
        return store->pages.at(id).base;
    }
    uint64_t charge_in(const BufferArena& arena) const {
        if (!arena.owns(store->directory)) return 0;
        return BufferArena::charge(store->directory.size())+
               count()*BufferArena::charge(store->layout->page_bytes(store->row_bytes));
    }
};
} // namespace muxrt::execution
