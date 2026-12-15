#pragma once
#include "weights.hpp"

namespace omni {
// One 112x112 RGB frame, repeated over the two temporal patch slices.
// Arrange patches in 2x2 merge groups inside the single 8x8 window.
inline std::vector<float> patches(const std::vector<uint8_t>& rgb) {
    require(rgb.size()==112*112*3,"expected 112x112 RGB8");
    constexpr float mean[]={0.48145466f,0.4578275f,0.40821073f};
    constexpr float scale[]={0.26862954f,0.26130258f,0.27577711f};
    std::vector<float> values;
    for (int i=0;i<64;++i) {
        int row=(i/16*2+i%4/2)*14, col=(i/4%4*2+i%2)*14;
        for (int c=0;c<3;++c) for (int t=0;t<2;++t)
            for (int r=0;r<14;++r) for (int j=0;j<14;++j)
                values.push_back((rgb[((row+r)*112+col+j)*3+c]/255.f-mean[c])/scale[c]);
    }
    return values;
}

inline std::vector<float> mel_filters() {
    std::vector<float> bank(201*128);
    double edge[130];
    for (int j=0;j<130;++j) {
        double m=(15+log(8.)*27/log(6.4))*j/129;
        edge[j]=m<=15 ? m*200/3 : 1000*exp((m-15)*log(6.4)/27);
    }
    for(int j=0;j<128;j++) for(int k=0;k<=200;k++) {
        double l=(40*k-edge[j])/(edge[j+1]-edge[j]);
        double r=(edge[j+2]-40*k)/(edge[j+2]-edge[j+1]);
        bank[k*128+j]=std::max(0.,std::min(l,r))*2/(edge[j+2]-edge[j]);
    }
    return bank;
}
} // namespace omni
