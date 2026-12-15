#pragma once
#include "checkpoint.hpp"
#include "ops.cuh"
#include <atomic>
#include <cstring>
#include <future>
#include <memory>
#include <tuple>

namespace dense {
// Reserve all device destinations on the owner thread. At load time only,
// distribute disjoint tensor ranges in file order across bounded readers.
class Uploads {
    struct Copy {
        fs::path file;
        size_t offset, bytes;
        char* dst;
        bool reorder, scale, byte_codes;
        size_t row, pitch;
    };
    static constexpr size_t chunk = 4 << 20;
    std::vector<Copy> copies;

    static void transfer(const Copy& part, std::ifstream& input, char* buffer) {
        input.seekg(part.offset);
        if (!input.read(buffer, part.bytes))
            throw std::runtime_error("short tensor read in " + part.file.string());
        if (part.scale) {
            for (size_t i=0; i<part.bytes; i+=sizeof(float)) {
                float v;
                std::memcpy(&v,buffer+i,sizeof(v));
                require(v>0 && std::isfinite(v), "invalid W8 row scale");
            }
        }
        if (part.row == part.pitch) {
            check(cudaMemcpy(part.dst, buffer, part.bytes, cudaMemcpyHostToDevice));
        } else {
            check(cudaMemcpy2D(part.dst, part.pitch, buffer, part.row, part.row,
                               part.bytes / part.row, cudaMemcpyHostToDevice));
        }
    }

public:
    void add(const Tensor& t, void* dst, bool reorder, size_t row=1, size_t pitch=1) {
        require(row && row <= chunk && pitch >= row && t.bytes % row == 0, "invalid upload stride");
        const auto block = chunk / row * row;
        for (size_t i=0; i<t.bytes; i+=block)
            copies.push_back({t.file,t.offset+i,std::min(block,t.bytes-i),
                              reinterpret_cast<char*>(dst)+i/row*pitch,reorder,t.dtype=="F32",t.dtype=="I8",row,pitch});
    }

    void finish() {
        // The pool and any padding writes belong to the constructor's stream.
        check(cudaStreamSynchronize(cudaStreamPerThread));
        std::sort(copies.begin(),copies.end(),[](const Copy& a,const Copy& b) {
            return std::tie(a.file,a.offset)<std::tie(b.file,b.offset);
        });
        const auto width = std::min<size_t>(4,copies.size());
        if (!width) return;
        // Allocate pinned memory once per loading phase. Constrained hosts
        // can still load with pageable staging buffers.
        void* raw=nullptr;
        auto rc=cudaMallocHost(&raw,width*chunk);
        if (rc==cudaErrorMemoryAllocation) cudaGetLastError();
        else check(rc);
        std::unique_ptr<void,decltype(&cudaFreeHost)> pinned(raw,cudaFreeHost);
        std::atomic<size_t> cursor{0};
        auto read = [&](size_t slot) {
            std::vector<char> fallback(pinned ? 0 : chunk);
            char* buffer=pinned ? static_cast<char*>(pinned.get())+slot*chunk : fallback.data();
            std::ifstream input;
            fs::path current;
            for (;;) {
                auto index=cursor.fetch_add(1,std::memory_order_relaxed);
                if (index>=copies.size()) break;
                const auto& part=copies[index];
                if (current!=part.file) {
                    current=part.file;
                    input=std::ifstream(current,std::ios::binary);
                }
                transfer(part,input,buffer);
            }
            check(cudaStreamSynchronize(cudaStreamPerThread));
        };
        std::vector<std::future<void>> readers;
        for (size_t i=1; i<width; ++i)
            readers.emplace_back(std::async(std::launch::async,read,i));
        read(0);
        for (auto& reader:readers) reader.get();
        for (const auto& part:copies) {
            if (!part.reorder) continue;
            auto bytes=part.bytes/part.row*part.pitch;
            require(bytes%(part.byte_codes ? 256 : 512)==0,"incomplete packed tile");
            if (part.byte_codes) pack<<<bytes/256,256>>>(reinterpret_cast<signed char*>(part.dst));
            else pack<<<bytes/512,256>>>(reinterpret_cast<Weight*>(part.dst));
            check(cudaGetLastError());
        }
        check(cudaStreamSynchronize(cudaStreamPerThread));
    }
};
}
