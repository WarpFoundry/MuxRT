#pragma once
#include "conditioning.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace sd15 {
inline void check(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

// Inspection and loading share the same tensor lookups. The worker owns the
// allocation via its fixed pool. Only a transfer chunk lives in CPU memory.
class Weights {
    Json header;
    fs::path path;
    size_t offset, bytes, packed=0;
    std::map<string,size_t> positions;
    half* base=nullptr;
public:
    explicit Weights(const fs::path& file):path(file) {
        std::ifstream in(file,std::ios::binary);
        uint64_t n=0;
        in.read(reinterpret_cast<char*>(&n),8);
        require(in && n>0 && n<=4194304 && n%8==0,"bad safetensors header");
        offset=8+n;
        auto length=fs::file_size(file);
        require(length>offset && length-offset<=2147483648ULL,"bad safetensors size");
        bytes=length-offset;
        string data(n,0);
        require(bool(in.read(data.data(),n)),"truncated header");
        header=Json::parse(data);
        // Safetensors offsets can be unaligned (e.g. after CLIP position
        // IDs). Repack on upload for the 32-byte WMMA pointer contract.
        for (const auto& item:header.items()) {
            if (item.key()=="__metadata__") continue;
            const auto& r=item.value().at("data_offsets");
            require(r.is_array() && r.size()==2 && r[0].is_number_unsigned() &&
                    r[1].is_number_unsigned(),"bad weight range");
            size_t start=r[0],end=r[1];
            require(start<end && end<=bytes,"invalid parameter bytes");
            positions[item.key()]=packed;
            packed+=(end-start+31)/32*32;
            require(packed<=bytes+4194304,"oversized parameter layout");
        }
    }
    size_t packed_bytes() const {return packed;}
    template<class Allocate> void load(Allocate alloc) {
        base=static_cast<half*>(alloc(packed,"parameters"));
        std::ifstream file(path,std::ios::binary);
        std::vector<char> buf(8<<20);
        for (const auto& [name,dest]:positions) {
            const auto& range=header.at(name).at("data_offsets");
            size_t start=range[0],end=range[1];
            file.seekg(offset+start);
            for (size_t i=0;i<end-start;i+=buf.size()) {
                size_t count=std::min(end-start-i,buf.size());
                require(bool(file.read(buf.data(),count)),"truncated tensor file");
                check(cudaMemcpy(base+(dest+i)/2,buf.data(),count,cudaMemcpyHostToDevice));
            }
        }
    }
    const half* operator()(const string& name,std::initializer_list<int> shape) const {
        const auto& t=header.at(name);
        const auto& range=t.at("data_offsets");
        require(t.at("dtype")=="F16" && t.at("shape")==Json(shape) &&
                range.is_array() && range.size()==2 && range[0].is_number_unsigned() &&
                range[1].is_number_unsigned(),"unexpected layout "+name);
        size_t start=range[0],end=range[1],size=2;
        for (auto d:shape) size*=d;
        require(start%2==0 && start<end && end<=bytes && end-start==size,"bad offsets "+name);
        return base ? base+positions.at(name)/2 : nullptr;
    }
};
}
