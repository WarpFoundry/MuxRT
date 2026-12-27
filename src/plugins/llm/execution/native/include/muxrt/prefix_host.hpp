// Optional bounded host tier. The execution backend completes every copy
// before returning. Host snapshots never retain device page IDs.
#pragma once
#include <muxrt/page_table.hpp>
#include <list>
#include <memory>
#include <string>

namespace muxrt::llm {
struct PrefixTransfer {
    using Buffer = std::unique_ptr<unsigned char[], void(*)(unsigned char*)>;
    virtual Buffer allocate_prefix(size_t bytes) {
        return Buffer(new unsigned char[bytes], [](unsigned char* p){ delete[] p; });
    }
    virtual void copy_prefix(PageView pages, unsigned char* host, bool restore) = 0;
    virtual ~PrefixTransfer() = default;
};

class PrefixHost {
    struct Snapshot {
        std::string scope;
        uint32_t chunk;
        std::vector<int32_t> ids;
        size_t bytes;
        PrefixTransfer::Buffer data;
        uint64_t prefill_ns;
    };
    std::list<Snapshot> items_;
    PrefixTransfer& transfer_;
    const size_t limit_, page_bytes_;
    size_t used_ = 0;

    auto find(const std::string& scope, uint32_t chunk, const std::vector<int32_t>& ids, uint32_t n) {
        return std::find_if(items_.begin(),items_.end(),[&](const Snapshot& item) {
            return item.chunk==chunk && item.scope==scope && item.ids.size()==n &&
                   std::equal(item.ids.begin(),item.ids.end(),ids.begin());
        });
    }
public:
    PrefixHost(PrefixTransfer& transfer, size_t limit, size_t page_bytes)
        : transfer_(transfer), limit_(limit), page_bytes_(page_bytes) {
        if (!limit || !page_bytes) throw std::invalid_argument("invalid prefix host budget");
    }
    size_t limit() const { return limit_; }
    size_t used() const { return used_; }

    void save(const std::string& scope, uint32_t chunk, const std::vector<int32_t>& ids,
              PageView pages, uint64_t prefill_ns) {
        if (!pages.count || pages.count > limit_/page_bytes_) return;
        auto existing = find(scope,chunk,ids,ids.size());
        if (existing != items_.end()) {
            items_.splice(items_.begin(),items_,existing);
            return;
        }
        const auto bytes = pages.count*page_bytes_;
        PrefixTransfer::Buffer buffer(nullptr,nullptr);
        while (used_ > limit_-bytes || items_.size()>=64) {
            if (items_.back().bytes==bytes && !buffer) buffer=std::move(items_.back().data);
            used_ -= items_.back().bytes;
            items_.pop_back();
        }
        try {
            if (!buffer) buffer=transfer_.allocate_prefix(bytes);
            if (!buffer) return;
            Snapshot item{scope,chunk,ids,bytes,std::move(buffer),prefill_ns};
            transfer_.copy_prefix(pages,item.data.get(),false);
            items_.push_front(std::move(item));
            used_ += bytes;
        } catch (const std::bad_alloc&) {
            // The host tier is optional. Device eviction must still progress.
        }
    }
    bool restore(PageTable& target, const std::string& scope, uint32_t chunk,
                 const std::vector<int32_t>& ids, uint32_t n, bool promote, uint64_t& prefill_ns) {
        auto item = find(scope,chunk,ids,n);
        if (item == items_.end()) return false;
        auto write = target.append(n);
        auto pages = write.view();
        if (pages.committed || pages.count != item->bytes/page_bytes_)
            throw std::logic_error("invalid prefix restore target");
        transfer_.copy_prefix(pages,item->data.get(),true);
        write.commit(n);
        prefill_ns = item->prefill_ns;
        if (promote) items_.splice(items_.begin(),items_,item);
        return true;
    }
};
} // namespace muxrt::llm
