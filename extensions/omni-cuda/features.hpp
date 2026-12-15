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

// 16 kHz mono little-endian PCM. Periodic Hann window, reflected boundaries,
// 400-point power spectrum, 128 Slaney-normalized triangular filters.
inline std::vector<float> mel(const std::vector<uint8_t>& pcm) {
    require(pcm.size()>=1280 && pcm.size()<=128000 && pcm.size()%1280==0,
            "expected 40 ms to 4 s PCM16LE, in 40 ms units");
    int samples=pcm.size()/2, frames=samples/160;
    std::vector<float> basis(201*400*2), out;
    for (int k=0;k<=200;++k) for (int j=0;j<400;++j) {
        double angle=6.283185307179586*j/400, window=0.5-0.5*cos(angle);
        basis[(2*k)*400+j]=window*cos(angle*k);
        basis[(2*k+1)*400+j]=window*sin(angle*k);
    }
    double edge[130];
    for (int j=0;j<130;++j) {
        double m=(15+log(8.)*27/log(6.4))*j/129;
        edge[j]=m<=15 ? m*200/3 : 1000*exp((m-15)*log(6.4)/27);
    }
    for (int t=0;t<frames;++t) {
        float wave[400],power[201];
        for (int i=0;i<400;++i) {
            int at=abs(t*160+i-200);
            if (at>=samples) at=2*samples-2-at;
            wave[i]=int16_t(pcm[2*at]+256*pcm[2*at+1])/32768.f;
        }
        for (int k=0;k<=200;++k) {
            float a=0,b=0;
            for (int i=0;i<400;++i) {
                a+=basis[2*k*400+i]*wave[i];
                b+=basis[(2*k+1)*400+i]*wave[i];
            }
            power[k]=a*a+b*b;
        }
        for (int j=0;j<128;++j) {
            double sum=0;
            for (int k=0;k<=200;++k) {
                double l=(40*k-edge[j])/(edge[j+1]-edge[j]);
                double r=(edge[j+2]-40*k)/(edge[j+2]-edge[j+1]);
                sum+=std::max(0.,std::min(l,r))*power[k];
            }
            out.push_back(log10(std::max(1e-10,sum*2/(edge[j+2]-edge[j]))));
        }
    }
    float floor=*std::max_element(out.begin(),out.end())-8;
    for (auto& f:out) f=(std::max(f,floor)+4)/4;
    return out;
}
} // namespace omni
