// Compare the same normalized rows passed through two reference graphs.
// Records are always written in 128-row chunks irrespective of launch size.
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>
int main(int argc,char**argv) {
    if(argc!=3)return 2;
    std::ifstream a(argv[1],std::ios::binary),b(argv[2],std::ios::binary);
    std::array<size_t,4> values{},affected{};
    std::vector<uint16_t> left(128*2576),right(left.size());
    size_t rows=0;
    while(a.peek()!=EOF){
        if(!a.read((char*)left.data(),left.size()*2)||!b.read((char*)right.data(),right.size()*2))return 3;
        for(unsigned r=0;r<128;++r){
            auto diff=[&](int stage,int base,int count){
                size_t n=0;
                for(int j=base;j<base+count;++j)n+=left[j]!=right[j];
                values[stage]+=n;
                affected[stage]+=n!=0;
            };
            diff(0,272*r,256);
            diff(1,272*r+256,4);
            diff(2,272*128+256*r,256);
            diff(3,528*128+2048*r,2048);
        }
        rows+=128;
    }
    if(!rows || b.peek()!=EOF)return 4;
    for(int i=0;i<4;++i)std::cout<<rows<<" "<<i<<" "<<affected[i]<<" "<<values[i]<<"\n";
}
