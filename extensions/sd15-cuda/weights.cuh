#pragma once
#include <muxrt/weight_upload.cuh>
#include <muxrt/safetensors.hpp>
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
    muxrt::SafeTensorFile checkpoint;
    fs::path path;
    size_t packed=0;
    std::map<string,size_t> positions;
    half* base=nullptr;
public:
    explicit Weights(const fs::path& file):checkpoint(file,4<<20,8),path(file) {
        require(checkpoint.bytes && checkpoint.bytes<=2147483648ULL,"bad safetensors size");
        // Safetensors offsets can be unaligned (e.g. after CLIP position
        // IDs). Repack on upload for the 32-byte WMMA pointer contract.
        for (const auto& [name,tensor]:checkpoint.entries) {
            positions[name]=packed;
            packed+=(tensor.bytes+31)/32*32;
            require(packed<=checkpoint.bytes+4194304,"oversized parameter layout");
        }
    }
    size_t packed_bytes() const {return packed;}
    template<class Allocate> void load(Allocate alloc) {
        base=static_cast<half*>(alloc(packed,"parameters"));
        muxrt::cuda::upload::Ranges ranges(2<<20);
        for (const auto& [name,dest]:positions) {
            const auto& tensor=checkpoint.entries.at(name);
            ranges.add(path,checkpoint.offset+tensor.begin,tensor.bytes,dest);
        }
        ranges.copy_to(base,packed);
    }
    const half* operator()(const string& name,std::initializer_list<int> shape) const {
        checkpoint.expect(name,"F16",Json(shape),2);
        return base ? base+positions.at(name)/2 : nullptr;
    }
};
}
