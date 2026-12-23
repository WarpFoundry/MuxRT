#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <istream>
#include <vector>

// CPU-only inspection of the standalone CUDA row format. The caller
// provides whole groups of rows or a stream positioned at the tensor.
namespace muxrt::cuda::bf16_rows {
inline constexpr unsigned tile_elements=256, payload_words=96;
inline constexpr unsigned fixed_words=payload_words+1, spill_words=32;
inline constexpr unsigned delta_limit=2047;

class RowLayout {
    unsigned columns,lanes;
    template<unsigned Lanes>
    size_t count(const uint16_t* data,size_t elements) const {
        constexpr unsigned span=8*Lanes,rows=32/Lanes;
        size_t spills=0;
        for (size_t i=0;i<elements;i+=size_t(rows)*columns)
            for (unsigned c=0;c<columns;c+=span) {
                uint16_t low=32767,high=0;
                for (unsigned r=0;r<rows;++r) {
                    const auto* src=data+i+size_t(r)*columns+c;
                    for (unsigned j=0;j<span;++j) {
                        const uint16_t bits=src[j]&32767;
                        low=std::min(low,bits);
                        high=std::max(high,bits);
                    }
                }
                spills+=unsigned(high-low)>delta_limit;
            }
        return spills;
    }
public:
    RowLayout(unsigned k,unsigned width):columns(k),lanes(width) {
        if ((lanes!=16 && lanes!=32) || !columns || columns%(lanes*8))
            throw std::invalid_argument("invalid BF16 projection tiles");
    }
    size_t group_bytes() const { return size_t(32/lanes)*columns*sizeof(uint16_t); }
    size_t packed_bytes(const uint16_t* data,size_t bytes) const {
        if (bytes%group_bytes() || (bytes && !data))
            throw std::invalid_argument("incomplete BF16 projection rows");
        const size_t elements=bytes/sizeof(uint16_t);
        const size_t tiles=elements/tile_elements;
        if (tiles>SIZE_MAX/sizeof(uint32_t)/(fixed_words+spill_words))
            throw std::overflow_error("BF16 projection size overflow");
        const size_t spills=lanes==16 ? count<16>(data,elements) : count<32>(data,elements);
        return (tiles*fixed_words+spills*spill_words)*sizeof(uint32_t);
    }
    // Inspect one tensor at the current stream position without mapping the
    // complete checkpoint. Every read ends on a whole group of rows.
    size_t packed_bytes(std::istream& input,size_t bytes) const {
        const size_t group=group_bytes();
        if(bytes%group) throw std::invalid_argument("incomplete BF16 projection rows");
        const size_t chunk=std::max(size_t(1),(4u<<20)/group)*group;
        std::vector<uint16_t> data(std::min(chunk,bytes)/sizeof(uint16_t));
        size_t packed=0;
        while(bytes) {
            const size_t size=std::min(chunk,bytes);
            if(!input.read(reinterpret_cast<char*>(data.data()),size))
                throw std::runtime_error("short projection read");
            const size_t part=packed_bytes(data.data(),size);
            if(part>SIZE_MAX-packed) throw std::overflow_error("BF16 projection size overflow");
            packed+=part;
            bytes-=size;
        }
        return packed;
    }
};
} // namespace muxrt::cuda::bf16_rows
