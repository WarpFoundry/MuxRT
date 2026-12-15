#pragma once
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace muxrt_media {
// Strict standard Base64 for binary attachments on the JSON worker ABI.
inline std::vector<uint8_t> decode(const std::string& text,size_t limit) {
    static const auto table=[] {
        std::array<int,256> map;
        map.fill(-1);
        const char* digits="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for(int i=0;i<64;i++) map[static_cast<unsigned char>(digits[i])]=i;
        return map;
    }();
    if(text.empty() || text.size()%4 || text.size()>4*((limit+2)/3))
        throw std::runtime_error("invalid attachment length");
    std::vector<uint8_t> out;
    out.reserve(text.size()/4*3);
    unsigned bits=0;
    int n=0;
    for(size_t i=0;i<text.size();i++) {
        if(text[i]=='=') {
            if(i+2<text.size() || text.back()!='=' || (i%4)<2 || (bits&((1u<<n)-1)))
                throw std::runtime_error("invalid base64 padding");
            break;
        }
        int val=table[static_cast<unsigned char>(text[i])];
        if(val<0) throw std::runtime_error("invalid base64 character");
        bits=(bits<<6)|unsigned(val);
        n+=6;
        if(n>=8) {
            n-=8;
            out.push_back(uint8_t(bits>>n));
        }
    }
    if(out.size()>limit) throw std::runtime_error("attachment too large");
    return out;
}
}
