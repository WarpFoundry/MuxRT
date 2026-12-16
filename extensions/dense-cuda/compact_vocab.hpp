#pragma once
#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <fstream>
#include <stdexcept>
#include <vector>
#include <type_traits>

namespace dense::compact_vocab {
// The top byte gives a base for the signless BF16 patterns, or 255
// for a raw tile. The low 24 bits count 128-byte segments.
inline unsigned base(const uint16_t* x) {
    unsigned lo=32767,hi=0;
    for (unsigned i=0;i<256;++i) {
        const unsigned v=x[i]&32767;
        lo=std::min(lo,v);
        hi=std::max(hi,v);
    }
    return hi-(lo&0x7f00)<2048 ? lo>>8 : 255;
}

inline void pack(const uint16_t* x,unsigned b,uint32_t* dst) {
    for (unsigned lane=0;lane<32;++lane) {
        if (b==255) {
            for (unsigned j=0;j<4;++j)
                dst[lane*4+j]=x[lane+j*64] | (uint32_t(x[lane+j*64+32])<<16);
        } else {
            uint32_t low[2]={},high=0;
            for (unsigned j=0;j<8;++j) {
                const unsigned v=x[lane+j*32];
                low[j/4]|=(v&255)<<(8*(j%4));
                high|=((((v>>8)-b)&7)|((v>>12)&8))<<(4*j);
            }
            dst[lane]=low[0];
            dst[lane+32]=low[1];
            dst[lane+64]=high;
        }
    }
}

// Inspection and upload use the same pass. Bound host staging and never
// allocate the original vocabulary on the GPU alongside its replacement.
template<class Tensor,class Emit=std::nullptr_t>
size_t visit(const Tensor& tensor,Emit emit=nullptr) {
    constexpr bool upload=!std::is_same_v<Emit,std::nullptr_t>;
    if (tensor.bytes%512 || tensor.bytes>(size_t(1)<<31))
        throw std::runtime_error("unsupported compact vocabulary size");
    std::ifstream file(tensor.file,std::ios::binary);
    file.seekg(tensor.offset);
    constexpr size_t chunk=4096;
    std::vector<uint16_t> data(chunk*256);
    std::vector<uint32_t> words(upload ? chunk*128 : 0),index(upload ? chunk : 0);
    size_t segments=0;
    for (size_t first=0;first<tensor.bytes/512;first+=chunk) {
        const auto count=std::min(chunk,tensor.bytes/512-first);
        if (!file.read(reinterpret_cast<char*>(data.data()),count*512))
            throw std::runtime_error("short vocabulary read");
        const auto start=segments;
        for (size_t i=0;i<count;++i) {
            const auto x=data.data()+256*i;
            const unsigned b=base(x);
            if constexpr(upload) {
                index[i]=(b<<24)|unsigned(segments);
                pack(x,b,words.data()+(segments-start)*32);
            }
            segments+=b==255 ? 4 : 3;
        }
        if constexpr(upload)
            emit(first,count,index.data(),start*128,(segments-start)*128,words.data());
    }
    return segments*128;
}
} // namespace dense::compact_vocab
