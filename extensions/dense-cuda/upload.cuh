#pragma once
#include "checkpoint.hpp"
#include "ops.cuh"
#include <atomic>
#include <cstring>
#include <future>
#include <memory>
#include <tuple>

namespace dense {
template<class T>
void upload_vocab(const T& tensor,Weight* table,unsigned* descriptors,size_t capacity) {
    const auto total=compact_vocab::visit(tensor,[&](size_t first,size_t count,const uint32_t* index,
                                                  size_t start,size_t bytes,const uint32_t* words) {
        require(start+bytes<=capacity,"vocabulary grew during upload");
        check(cudaMemcpy(table+start/2,words,bytes,cudaMemcpyHostToDevice));
        check(cudaMemcpy(descriptors+first,index,count*sizeof(unsigned),cudaMemcpyHostToDevice));
    });
    require(total==capacity,"vocabulary changed during upload");
}

// Reserve all device destinations on the owner thread. At load time only,
// distribute disjoint tensor ranges in file order across bounded readers.
class Uploads {
    enum class Kind { Weight16, Signed8, Biased8, Scale32, Scale16 };
    struct Copy {
        fs::path file;
        size_t offset, bytes;
        char* dst;
        bool reorder;
        Kind kind;
        size_t row, pitch;
    };
    static constexpr size_t chunk = 4 << 20;
    std::vector<Copy> copies;

    static void transfer(const Copy& part, std::ifstream& input, char* buffer) {
        input.seekg(part.offset);
        if (!input.read(buffer, part.bytes))
            throw std::runtime_error("short tensor read in " + part.file.string());
        size_t bytes = part.bytes;
        if (part.kind == Kind::Biased8) {
            auto* codes = reinterpret_cast<unsigned char*>(buffer);
            for (size_t i=0; i<bytes; ++i) codes[i] ^= 128;
        }
        if (part.kind == Kind::Scale16) {
            // Expand backwards in the same bounded staging buffer.
            for (size_t i=bytes/2; i>0; --i) {
                uint16_t bits;
                std::memcpy(&bits,buffer+(i-1)*2,2);
                uint32_t expanded = uint32_t(bits)<<16;
                std::memcpy(buffer+(i-1)*4,&expanded,4);
            }
            bytes *= 2;
        }
        if (part.kind == Kind::Scale32 || part.kind == Kind::Scale16) {
            for (size_t i=0; i<bytes; i+=sizeof(float)) {
                float v;
                std::memcpy(&v,buffer+i,sizeof(v));
                require(v>0 && std::isfinite(v), "invalid W8 row scale");
            }
        }
        if (part.row == part.pitch) {
            check(cudaMemcpy(part.dst, buffer, bytes, cudaMemcpyHostToDevice));
        } else {
            check(cudaMemcpy2D(part.dst, part.pitch, buffer, part.row, part.row,
                               part.bytes / part.row, cudaMemcpyHostToDevice));
        }
    }

public:
    void add(const Tensor& t, void* dst, bool reorder, size_t row=1, size_t pitch=1) {
        require(row && row <= chunk && pitch >= row && t.bytes % row == 0, "invalid upload stride");
        const Kind kind = t.dtype=="I32" ? Kind::Biased8 : t.dtype=="I8" ? Kind::Signed8 : Kind::Weight16;
        const auto block = chunk / row * row;
        for (size_t i=0; i<t.bytes; i+=block)
            copies.push_back({t.file,t.offset+i,std::min(block,t.bytes-i),
                              reinterpret_cast<char*>(dst)+i/row*pitch,reorder,kind,row,pitch});
    }

#ifdef MUXRT_DENSE_NVFP4
    // Each projection starts on a complete 128-row tile. Concatenating
    // tiles in Q,K,V or gate,up order preserves the device scale layout.
    muxrt::cuda::nvfp4::Weight fp4(const Checkpoint& cp,muxrt::ProgramMemory& pool,
                                  std::initializer_list<std::string> names) {
        size_t bytes=0;
        for (auto& name:names) bytes+=cp.get(name).bytes;
        auto codes=static_cast<unsigned char*>(pool.take(bytes,"NVFP4 codes"));
        auto scales=static_cast<unsigned char*>(pool.take(bytes/8,"NVFP4 scales"));
        auto [x,w]=cp.globals.at(*names.begin());
        muxrt::cuda::nvfp4::Weight result{codes,scales,x,(1.f/x)*(1.f/w)};
        for (auto& name:names) {
            auto& t=cp.get(name);
            add(t,codes,false);
            auto& scale=cp.row_scale(name);
            unsigned groups=scale.shape.at(1);
            std::vector<unsigned char> raw(scale.bytes),tiles(scale.bytes);
            std::ifstream input(scale.file,std::ios::binary);
            input.seekg(scale.offset);
            require(bool(input.read(reinterpret_cast<char*>(raw.data()),scale.bytes)),"short NVFP4 scales");
            for (unsigned i=0;i<scale.bytes;++i) {
                if (raw[i]>=127) throw std::runtime_error("invalid NVFP4 group scale");
                tiles[muxrt::cuda::nvfp4::scale_slot(i/groups,i%groups,groups)]=raw[i];
            }
            check(cudaMemcpy(scales,tiles.data(),scale.bytes,cudaMemcpyHostToDevice));
            codes+=t.bytes;
            scales+=scale.bytes;
        }
        return result;
    }
#endif

    void add_scale(const Tensor& t, float* dst) {
        const bool expand = t.dtype=="BF16";
        require((expand || t.dtype=="F32") && t.bytes%(expand ? 2 : 4)==0 &&
                t.bytes <= chunk/(expand ? 2 : 1), "invalid W8 scale size");
        copies.push_back({t.file,t.offset,t.bytes,reinterpret_cast<char*>(dst),false,
                          expand ? Kind::Scale16 : Kind::Scale32,1,1});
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
            const bool byte_codes = part.kind==Kind::Signed8 || part.kind==Kind::Biased8;
            require(bytes%(byte_codes ? 256 : 512)==0,"incomplete packed tile");
            if (byte_codes) pack<<<bytes/256,256>>>(reinterpret_cast<signed char*>(part.dst));
            else pack<<<bytes/512,256>>>(reinterpret_cast<Weight*>(part.dst));
            check(cudaGetLastError());
        }
        check(cudaStreamSynchronize(cudaStreamPerThread));
    }
};
}
