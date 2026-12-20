#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <fstream>
#include <future>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace muxrt::cuda::upload {
inline void checked(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

// The caller allocates disjoint destinations on the owner stream. Each
// callback consumes its staging bytes synchronously before the next read.
template<class Part, class Deliver>
void stage(std::vector<Part>& parts, size_t block, size_t readers, Deliver deliver) {
    if (parts.empty()) return;
    if (!readers || readers > 4 || !block || block > (4u << 20))
        throw std::invalid_argument("invalid weight staging budget");
    for (const auto& part : parts)
        if (!part.bytes || part.bytes > block ||
            part.offset > size_t(std::numeric_limits<std::streamoff>::max()) - part.bytes)
            throw std::invalid_argument("invalid weight chunk");
    std::sort(parts.begin(), parts.end(), [](const Part& a, const Part& b) {
        return std::tie(a.file, a.offset) < std::tie(b.file, b.offset);
    });
    const size_t width = std::min(readers, parts.size());
    checked(cudaStreamSynchronize(nullptr));
    int device = 0;
    checked(cudaGetDevice(&device));
    void* raw = nullptr;
    // Serial conversion reuses a pageable block without page registration.
    auto status = readers == 1 ? cudaSuccess : cudaMallocHost(&raw, width*block);
    if (status == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        raw = nullptr;
    } else checked(status);
    std::unique_ptr<void, decltype(&cudaFreeHost)> pinned(raw, cudaFreeHost);
    std::atomic<size_t> cursor{0};
    auto read = [&](size_t slot) {
        if (slot) checked(cudaSetDevice(device));
        std::vector<char> fallback(pinned ? 0 : block);
        char* buffer = pinned ? static_cast<char*>(pinned.get()) + slot*block : fallback.data();
        std::ifstream input;
        std::filesystem::path current;
        size_t next = 0;
        for (;;) {
            const auto index = cursor.fetch_add(1, std::memory_order_relaxed);
            if (index >= parts.size()) break;
            const auto& part = parts[index];
            if (part.file != current) {
                current = part.file;
                input = std::ifstream(current, std::ios::binary);
                next = 0;
            }
            if (part.offset != next) input.seekg(part.offset);
            if (!input.read(buffer, part.bytes))
                throw std::runtime_error("short tensor read in " + part.file.string());
            next = part.offset + part.bytes;
            deliver(part, buffer);
        }
        checked(cudaStreamSynchronize(nullptr));
    };
    std::vector<std::future<void>> tasks;
    for (size_t i = 1; i < width; ++i)
        tasks.emplace_back(std::async(std::launch::async, read, i));
    read(0);
    for (auto& task : tasks) task.get();
}

// Map file byte ranges into a single allocation. Layout and any conversion
// belong to the caller. The transfer engine never owns the destination.
class Ranges {
    struct Part {
        std::filesystem::path file;
        size_t offset, bytes, destination;
    };
    std::vector<Part> parts;
    size_t block;
public:
    explicit Ranges(size_t chunk) : block(chunk) {
        if (!block || block > (4u << 20)) throw std::invalid_argument("invalid weight chunk size");
    }
    void add(const std::filesystem::path& file, size_t offset, size_t bytes, size_t dest = 0) {
        if (bytes > SIZE_MAX-offset || bytes > SIZE_MAX-dest)
            throw std::invalid_argument("weight range overflow");
        while (bytes) {
            auto size = std::min(block, bytes);
            parts.push_back({file, offset, size, dest});
            bytes -= size;
            offset += size;
            dest += size;
        }
    }
    template<class Deliver>
    void visit(Deliver deliver) {
        // A conversion kernel can reuse one device staging allocation in order.
        stage(parts, block, 1, [&](const Part& part, char* buffer) {
            deliver(part.destination, buffer, part.bytes);
        });
    }
    void copy_to(void* base, size_t capacity, size_t readers = 4) {
        std::sort(parts.begin(), parts.end(), [](const Part& a, const Part& b) {
            return a.destination < b.destination;
        });
        size_t end = 0;
        for (const auto& part : parts) {
            if (!base || part.destination < end || part.destination + part.bytes > capacity)
                throw std::invalid_argument("invalid weight destination");
            end = part.destination + part.bytes;
        }
        stage(parts, block, readers, [base](const Part& part, char* buffer) {
            checked(cudaMemcpy(static_cast<char*>(base) + part.destination, buffer,
                               part.bytes, cudaMemcpyHostToDevice));
        });
    }
};
} // namespace muxrt::cuda::upload
