// Check a cold first row without a model loader. With zero previous state,
// each head is a scalar scaled Q.K times its gain-weighted value vector.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

static float decode(uint16_t bits) {
    uint32_t word=uint32_t(bits)<<16;
    float x;
    std::memcpy(&x,&word,4);
    if(!std::isfinite(x)) throw std::runtime_error("nonfinite input");
    return x;
}
static float bf(float x) {
    uint32_t word;
    std::memcpy(&word,&x,4);
    return decode((word+0x7fff+((word>>16)&1))>>16);
}

int main() try {
    std::vector<uint16_t> trace(53312*128);
    unsigned mismatches[2]={};
    for(int prompt=0;prompt<7;++prompt) {
        if(!std::cin.read(reinterpret_cast<char*>(trace.data()),trace.size()*2))
            throw std::runtime_error("short trace");
        const auto* projection=trace.data()+18432*128;
        const auto* conv=projection+12352*128;
        const auto* output=conv+8192*128;
        for(int h=0;h<32;++h) {
            float q[128],k[128],nq=1.e-6f,nk=1.e-6f;
            for(int j=0;j<128;++j) {
                q[j]=decode(conv[h/2*128+j]);
                k[j]=decode(conv[2048+h/2*128+j]);
                nq+=q[j]*q[j];
                nk+=k[j]*k[j];
            }
            float gain=bf(1.f/(1.f+std::exp(-decode(projection[12288+h]))));
            float dot=0;
            for(int j=0;j<128;++j)
                dot+=bf(q[j]/std::sqrt(nq))*bf(k[j]/std::sqrt(nk));
            dot/=std::sqrt(128.f);
            for(int j=0;j<128;++j) {
                float value=bf(decode(conv[4096+h*128+j])*gain);
                float expected=decode(output[h*128+j]);
                mismatches[0]+=bf(dot*value)!=expected;
                mismatches[1]+=bf(bf(dot)*value)!=expected;
            }
        }
    }
    if(std::cin.peek()!=EOF)throw std::runtime_error("trailing data");
    std::cout<<"words 28672\nfp32_scaled_dot "<<mismatches[0]
             <<"\nbf16_scaled_dot "<<mismatches[1]<<'\n';
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
