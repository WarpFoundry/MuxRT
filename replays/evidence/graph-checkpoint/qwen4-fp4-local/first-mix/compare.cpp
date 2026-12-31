#include <fstream>
#include <iostream>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
int main(int argc,char** argv)try{
    if(argc!=4)return 2;
    std::ifstream a(argv[1],std::ios::binary),b(argv[2],std::ios::binary);
    auto compare=[&](int groups,int width,int prompt=-1){
        std::vector<uint16_t> left(width),right(width);
        int count=0,changed=0,max_gap=0;
        for(int i=0;i<groups;++i){
            if(!a.read((char*)left.data(),2*width)||!b.read((char*)right.data(),2*width))
                throw std::runtime_error("short record");
            changed+=left!=right;
            for(int j=0;j<width;++j){
                if(prompt>=0 && left[j]!=right[j])
                    std::cerr<<prompt<<" "<<i/4<<" "<<i%4<<" "<<j<<" "<<int(right[j])-int(left[j])<<"\n";
                count+=left[j]!=right[j];
                max_gap=std::max(max_gap,std::abs(int(left[j])-int(right[j])));
            }
        }
        std::cout<<' '<<changed<<' '<<count<<' '<<max_gap;
    };
    std::cout<<"gain";
    compare(1,16384);
    std::cout<<'\n';
    for(int i=0;i<std::stoi(argv[3]);++i){
        std::cout<<i;
        compare(128,2048);
        compare(512,2048);
        compare(512,2048,i);
        std::cout<<'\n';
    }
    return a.peek()!=EOF||b.peek()!=EOF;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
