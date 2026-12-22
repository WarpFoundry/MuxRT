// A turn fills an existing tail or writes one contiguous run of new pages in a
// state group. The provider maps page addresses in its own stream order.
#pragma once
#include "execution_memory.hpp"
#include <algorithm>
#include <memory>
#include <functional>
#include <optional>
#include <utility>

namespace muxrt::execution {
struct RowLayout {
    uint32_t capacity, width;
    using Map = std::function<void(void* directory, uint32_t first, const void* base,
                                   uint32_t pages, uint64_t stride)>;
    Map map;
    bool leading_rows=false; // Leading dimension counts rows in the pending block.
    // Opt in only if readers can use contiguous_data() without a directory.
    // Publish the original run and the first extension together on transition.
    using MapSplit = std::function<void(void* directory, const void* prefix, uint32_t first,
                                        const void* base, uint32_t pages, uint64_t stride)>;
    MapSplit map_split = {};
    // Including the first query of the pending block. Zero keeps full history.
    // Readers of bounded histories must respect first_page() in the directory.
    uint32_t window=0;
    // Nonzero only for providers that bound each turn. Logical page IDs
    // remain absolute. Extra pinned views may prevent a wrap.
    uint32_t ring_block=0;
    // Full history only. Readers must accept a direct base instead of a directory.
    bool contiguous=false;
    bool pooled() const { return contiguous || ring_block; }
    uint32_t physical_pages() const {
        if (contiguous && (!map_split || window || ring_block))
            throw std::invalid_argument("incompatible contiguous history");
        auto total=count();
        if (!ring_block) return total;
        if (!window || window>capacity || ring_block>capacity)
            throw std::invalid_argument("invalid bounded page layout");
        // At a page boundary the preceding turn can still pin its whole
        // block and window-1 earlier rows. A contiguous write can leave
        // at most run-1 unused slots when wrapping.
        uint64_t prior=(uint64_t(ring_block)+window-1+width-1)/width;
        uint64_t run=1+(ring_block-1)/width;
        return std::min<uint64_t>(total,prior+run+run-1);
    }
    // A full contiguous reservation has no physical boundary at a logical
    // page edge. Lazy pages and bounded rings still need a single write run.
    bool accepts(uint64_t pos, uint64_t n) const {
        return width && n && pos<capacity && n<=capacity-pos &&
               (contiguous || pos%width==0 || n<=width-pos%width);
    }
    uint64_t rows(uint64_t pos, const std::vector<uint64_t>& shape) const {
        if (leading_rows && shape.empty()) throw std::invalid_argument("missing page row extent");
        auto n=leading_rows ? shape.front() : 1;
        if (!accepts(pos,n))
            throw std::length_error("tensor block exceeds page or capacity");
        return n;
    }
    uint32_t count() const {
        if (!capacity || !width || !map) throw std::invalid_argument("invalid tensor pages");
        return 1+(capacity-1)/width;
    }
    uint64_t directory_bytes() const { return contiguous ? 0 : uint64_t(count())*sizeof(uint64_t); }
    uint64_t page_bytes(uint64_t row) const {
        if (!row || !width || row > UINT64_MAX/width)
            throw std::length_error("invalid tensor page extent");
        return row*width;
    }
    // Direct histories have a single lease. Only the logical views are paged.
    uint64_t direct_bytes(uint64_t row) const {
        physical_pages(); // validate the reader contract and incompatible options
        if (!row || row > UINT64_MAX/capacity)
            throw std::length_error("tensor direct history overflow");
        return row*capacity;
    }
    // Lazy pages and rings need a full directory and full physical pages.
    uint64_t reserve(uint64_t row, uint64_t& workspace) const {
        auto charged=growth(0,row,ring_block ? ring_block : capacity);
        workspace=workspace_sum(workspace,charged);
        // growth checked the larger aligned product and directory sum.
        return contiguous ? row*capacity : physical_pages()*page_bytes(row)+directory_bytes();
    }
    uint64_t growth(uint64_t pos, uint64_t row, uint64_t n) const {
        if (!accepts(pos,n))
            throw std::length_error("noncontiguous page write");
        if (ring_block && n>ring_block) throw std::length_error("page block exceeds ring bound");
        if (contiguous) return pos ? 0 : BufferArena::charge(direct_bytes(row));
        if (pos%width || (ring_block && pos)) return 0;
        auto size=BufferArena::charge(page_bytes(row));
        auto added=pooled() ? physical_pages() : 1+(n-1)/width;
        if (added>UINT64_MAX/size) throw std::length_error("tensor page run overflow");
        size*=added;
        if (pos) return size;
        auto metadata=BufferArena::charge(directory_bytes());
        if (size>UINT64_MAX-metadata) throw std::length_error("tensor pages overflow");
        return size+metadata;
    }
};

class PagedRow {
    struct Page {
        std::optional<Buffer> buffer;
        unsigned char* base;
        uint32_t run_start, pins=0;
        explicit Page(unsigned char* ptr):base(ptr),run_start(0) {}
        Page(const Buffer& run,unsigned char* ptr,uint32_t start):buffer(run),base(ptr),run_start(start) {}
    };
    struct Store {
        std::shared_ptr<const RowLayout> layout;
        // The device directory, checkpoints and pins use absolute page IDs.
        // Only the host descriptor vector slides as old views disappear.
        uint32_t committed=0;
        const PagedRow* pending=nullptr;
        // One idle descriptor, detached from this store. Snapshot bursts
        // cannot increase retained capacity after their handles disappear.
        std::unique_ptr<PagedRow> spare;
        // The first lease holds the directory or the entire direct run.
        Buffer storage;
        std::optional<Buffer> ring;
        unsigned char* origin=nullptr;
        unsigned char* next_run(size_t added,uint64_t stride) const {
            if (pages.empty()) return origin;
            const auto slots=layout->physical_pages();
            const auto first=(at(oldest).base-origin)/stride;
            auto next=(pages.back().base-origin)/stride+1;
            if (next>first && next+added>slots) next=0;
            if (next+added>(next<=first ? first : slots))
                throw std::length_error("tensor page ring pinned by an older view");
            return origin+next*stride;
        }
        std::vector<Page> pages;
        uint64_t row_bytes;
        uint32_t direct_pages=0, oldest=0, base_id=0;
        size_t end_page() const { return base_id+pages.size(); }
        Page& at(uint32_t id) { return pages.at(id-base_id); }
        const Page& at(uint32_t id) const { return pages.at(id-base_id); }

        void retire() noexcept {
            while (oldest<end_page() && !at(oldest).pins) {
                auto& page=at(oldest++);
                page.buffer.reset();
                page.base=nullptr;
            }
            // Move at most one live descriptor per retired descriptor, amortized.
            // Keep the allocation for subsequent turns, even on rollback.
            const auto dead=oldest-base_id;
            if (dead && dead>=pages.size()-dead) {
                pages.erase(pages.begin(),pages.begin()+dead);
                base_id=oldest;
            }
        }

        Store(std::shared_ptr<const RowLayout> l, Buffer b, uint64_t row)
            :layout(std::move(l)),storage(std::move(b)),row_bytes(row) {}
    };
    std::shared_ptr<Store> store;
    uint32_t length, extent;
    size_t checkpoint;
    unsigned char* destination=nullptr;
    uint32_t first=0;
    size_t holders=0;

    PagedRow()=default;
    void attach(const std::shared_ptr<Store>& s,uint32_t count) noexcept {
        store=s;
        length=s->committed+count;
        extent=count;
        checkpoint=s->end_page();
        destination=nullptr;
        first=0;
        holders=1;
        s->pending=this;
    }
    void detach() noexcept {
        // A snapshot keeps its PagedRow alive. Never trim through an older
        // view, even when a newer block has already committed.
        if (destination && store->layout->window) --store->at(first).pins;
        if (store->pending==this) {
            while (store->end_page()>checkpoint) store->pages.pop_back();
            store->pending=nullptr;
        }
        if (store->layout->window) store->retire();
    }

public:
    PagedRow(const PagedRow&)=delete;

    // The worker serializes ownership changes, just as for Buffer. Only
    // the last handle may roll back a pending append or return its slot.
    class Handle {
        friend class PagedRow;
        PagedRow* row=nullptr;
        explicit Handle(PagedRow* r) noexcept :row(r) {}
    public:
        Handle()=default;
        Handle(const Handle& other) noexcept :row(other.row) {
            if (row) ++row->holders;
        }
        Handle(Handle&& other) noexcept :row(std::exchange(other.row,nullptr)) {}
        Handle& operator=(Handle other) noexcept {
            std::swap(row,other.row);
            return *this;
        }
        ~Handle() { reset(); }
        void reset() noexcept {
            auto* old=std::exchange(row,nullptr);
            if (!old || --old->holders) return;
            old->detach();
            // Break the ownership link before returning the descriptor.
            // Dropping the final view also destroys the spare and its store.
            auto owner=std::move(old->store);
            old->destination=nullptr;
            owner->spare.reset(old);
        }
        explicit operator bool() const noexcept { return row!=nullptr; }
        PagedRow* get() const noexcept { return row; }
        PagedRow* operator->() const noexcept { return row; }
        PagedRow& operator*() const noexcept { return *row; }
        bool unique() const noexcept { return row && row->holders==1; }
    };

    template<class Allocate>
    static Handle stage(const std::shared_ptr<const RowLayout>& layout,
                        const PagedRow* prev, const BufferArena& arena,
                        uint64_t pos, uint64_t bytes, uint64_t count, Allocate allocate) {
        auto growth=layout->growth(pos,bytes,count);
        if (bool(pos)!=bool(prev)) throw std::invalid_argument("missing or unexpected page history");
        auto s=prev ? prev->store : std::make_shared<Store>(layout,allocate(layout->contiguous ? growth : layout->directory_bytes()),bytes);
        if (s->layout!=layout || s->row_bytes!=bytes || !arena.owns(s->storage) ||
            s->committed!=pos || (prev && prev->length!=pos))
            throw std::invalid_argument("incompatible page history");
        if (s->pending) throw std::logic_error("overlapping page appends");
        Handle row(s->spare ? s->spare.release() : new PagedRow);
        row->attach(s,count);
        // The first write already reserved all rows. No directory is published.
        if (layout->contiguous) {
            row->destination=static_cast<unsigned char*>(s->storage.writable())+pos*bytes;
            return row;
        }
        // New pages share one lease. The directory still exposes the original
        // page stride, with allocator padding only at the end of the run.
        if (pos%layout->width==0) {
            auto stride=layout->page_bytes(bytes);
            const auto end=row->count();
            auto added=end-row->checkpoint;
            // Grow with the touched prefix instead of the maximum context.
            const size_t needed=s->pages.size()+added;
            if (needed>s->pages.capacity()) {
                auto growth=s->pages.capacity()+s->pages.capacity()/2;
                s->pages.reserve(std::max<size_t>(needed,std::min<size_t>(layout->count(),growth)));
            }
            std::optional<Buffer> run;
            unsigned char* base;
            if (layout->ring_block) {
                if (!s->ring) {
                    s->ring.emplace(allocate(layout->physical_pages()*BufferArena::charge(stride)));
                    s->origin=static_cast<unsigned char*>(s->ring->writable());
                }
                base=s->next_run(added,stride);
            } else {
                run.emplace(allocate(added*BufferArena::charge(stride)));
                base=static_cast<unsigned char*>(run->writable());
            }
            for (size_t index=row->checkpoint;index<end;++index) {
                auto* ptr=base+(index-row->checkpoint)*stride;
                if (run) s->pages.emplace_back(*run,ptr,row->checkpoint);
                else s->pages.emplace_back(ptr);
            }
            // Views of the original run never consult the directory, even
            // if a later turn partly filled it before a rollback.
            if (!layout->window && layout->map_split && !row->checkpoint) {
                s->direct_pages=added;
            } else if (s->direct_pages && row->checkpoint==s->direct_pages) {
                layout->map_split(s->storage.writable(),s->pages.front().base,
                                  s->direct_pages,base,added,stride);
            } else {
                layout->map(s->storage.writable(),row->checkpoint,base,added,stride);
            }
        }
        if (layout->window) {
            if (pos>=layout->window) row->first=(pos+1-layout->window)/layout->width;
            ++s->at(row->first).pins;
        }
        row->destination=s->at(pos/layout->width).base+(pos%layout->width)*bytes;
        return row;
    }

    bool valid_advance(uint64_t advance) const { return store->pending!=this || advance==extent; }
    void commit() noexcept {
        if (store->pending==this) {
            store->committed=length;
            store->pending=nullptr;
        }
    }
    const void* data() const { return destination; }
    void* writable() {
        if (store->pending!=this) throw std::logic_error("committed tensor row");
        return destination;
    }
    uint64_t bytes() const { return store->row_bytes*extent; }
    const std::string& domain() const { return store->storage.domain(); }
    uint32_t size() const { return length; }
    uint32_t width() const { return store->layout->width; }
    uint32_t count() const { return 1+(length-1)/width(); }
    uint32_t first_page() const { return first; }
    size_t host_page_slots() const { return store->pages.capacity(); }
    const void* contiguous_data() const {
        if (store->layout->contiguous) return store->storage.data();
        return count()<=store->direct_pages ? store->pages.front().base : nullptr;
    }
    const void* directory() const { return contiguous_data() ? nullptr : store->storage.data(); }
    const void* page(uint32_t id) const {
        if (id<first || id>=count()) throw std::out_of_range("page beyond committed view");
        if (store->layout->contiguous)
            return static_cast<const unsigned char*>(store->storage.data())+uint64_t(id)*width()*store->row_bytes;
        return store->at(id).base;
    }
    uint64_t charge_in(const BufferArena& arena) const {
        if (!arena.owns(store->storage)) return 0;
        if (store->layout->contiguous) return store->storage.size();
        if (store->ring) return BufferArena::charge(store->storage.size())+store->ring->size();
        // Releasing a partial run does not return its allocation.
        const auto start=store->at(store->oldest).run_start;
        return BufferArena::charge(store->storage.size())+
               (count()-start)*BufferArena::charge(store->layout->page_bytes(store->row_bytes));
    }
};
} // namespace muxrt::execution
