#pragma once
#include "paged_attention.cuh"
#include <cstring>
#include <memory>
#include <stdexcept>

namespace muxrt::cuda {
// One staging buffer per serial execution lane. Upload before graph capture.
// Complete the stream before staging the next turn or destroying the lane.
class PagedTurn {
    unsigned char* device = nullptr;
    unsigned char* host = nullptr;
    std::unique_ptr<unsigned char[]> pageable;
    uint32_t max_tokens = 0, max_pages = 0;
    static_assert(sizeof(size_t) >= 8 && alignof(Position) == alignof(uint32_t));

    static void check(cudaError_t rc) {
        if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
    }
    static size_t bytes(size_t tokens, size_t pages) {
        return tokens * (sizeof(int32_t) + sizeof(Position)) + pages * sizeof(uint32_t);
    }
public:
    PagedTurn() = default;
    PagedTurn(const PagedTurn&) = delete;
    PagedTurn& operator=(const PagedTurn&) = delete;
    ~PagedTurn() { if (host && !pageable) cudaFreeHost(host); }

    template<class Pool>
    void prepare(Pool& pool, uint32_t tokens, uint32_t pages) {
        if (device || !tokens || !pages) throw std::invalid_argument("invalid paged turn capacity");
        const auto capacity = bytes(tokens, pages);
        device = static_cast<unsigned char*>(pool.take(capacity, "paged turn inputs"));
        max_tokens = tokens;
        max_pages = pages;
        check(cudaPeekAtLastError());
        auto rc = cudaMallocHost(&host, capacity);
        if (rc == cudaErrorMemoryAllocation) {
            auto error = cudaGetLastError();
            if (error != cudaErrorMemoryAllocation) check(error);
            pageable.reset(new unsigned char[capacity]);
            host = pageable.get();
        } else check(rc);
    }

    struct View {
        int32_t* tokens;
        Position* positions;
        uint32_t* pages;
        uint32_t count;
    };

    template<class Rows>
    View upload(const Rows& rows, cudaStream_t stream) {
        uint32_t n = 0, pages = 0, width = 0;
        for (const auto& row : rows) {
            const auto& c = row.cache;
            if (!row.tokens || !c.ids || !c.pending || !c.width || (width && width != c.width) ||
                c.pending > max_tokens - n || c.count > max_pages - pages ||
                c.committed > UINT32_MAX - c.pending ||
                uint64_t(c.committed) + c.pending > uint64_t(c.width) * c.count)
                throw std::length_error("invalid paged turn input");
            width = c.width;
            n += c.pending;
            pages += c.count;
        }
        if (!n) throw std::length_error("empty paged turn");
        // These offsets depend only on the captured token count. Page counts,
        // cache lengths and grouping may change between replays of that shape.
        const size_t positions_at = size_t(n) * sizeof(int32_t);
        const size_t pages_at = bytes(n, 0);
        uint32_t token = 0, page = 0;
        for (const auto& row : rows) {
            const auto& c = row.cache;
            std::memcpy(host + token*sizeof(int32_t), row.tokens, c.pending*sizeof(int32_t));
            std::memcpy(host + pages_at + page*sizeof(uint32_t), c.ids, c.count*sizeof(uint32_t));
            for (uint32_t j = 0; j < c.pending; ++j) {
                const Position pos{page, c.committed+j};
                std::memcpy(host + positions_at + token*sizeof(Position), &pos, sizeof(pos));
                ++token;
            }
            page += c.count;
        }
        check(cudaMemcpyAsync(device, host, bytes(n, pages), cudaMemcpyHostToDevice, stream));
        return {reinterpret_cast<int32_t*>(device), reinterpret_cast<Position*>(device + positions_at),
                reinterpret_cast<uint32_t*>(device + pages_at), n};
    }
};
} // namespace muxrt::cuda
