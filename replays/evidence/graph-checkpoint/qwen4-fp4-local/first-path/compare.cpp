#include <algorithm>
#include <nlohmann/json.hpp>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>
using Json=nlohmann::json;

float decode(uint16_t bits) {
    uint32_t word=uint32_t(bits)<<16;
    float x;
    std::memcpy(&x,&word,4);
    if(!std::isfinite(x))throw std::runtime_error("nonfinite BF16");
    return x;
}

struct Comparison {
    unsigned rows=0,changed_rows=0;
    size_t words=0,changed=0;
    double error=0,energy=0;
    void add(const uint16_t* a,const uint16_t* b,unsigned width) {
        ++rows;
        auto prior=changed;
        for(unsigned i=0;i<width;++i) {
            double x=decode(a[i]),y=decode(b[i]);
            ++words;
            changed+=a[i]!=b[i];
            energy+=x*x;
            error+=(x-y)*(x-y);
        }
        changed_rows+=prior!=changed;
    }
    Json report() const {
        if(!energy)throw std::runtime_error("empty reference");
        return {{"rows",rows},{"changed_rows",changed_rows},{"words",words},{"changed",changed},
                {"relative_l2",std::sqrt(error/energy)},{"rmse",std::sqrt(error/words)}};
    }
};

int main(int argc,char**argv) try {
    if(argc!=3)return 2;
    std::ifstream ref(argv[1],std::ios::binary),native(argv[2],std::ios::binary);
    const unsigned widths[]={8192,8192,2048,12352,8192,4096,2048,8192};
    const char* names[]={"embedding","normalized","mixed","qkvzba","convolved","recurrent","projected","residual"};
    Comparison all[8],last[8],matched_state,qkv,z,beta,alpha,matched_prefix,matched_conv;
    Json prefixes=Json::array();
    bool qkv_equal[128]={};
    int end=128;
    for(int prompt=0;prompt<7;++prompt)for(int i=0;i<8;++i){
        auto width=widths[i];
        if(i==0)end=128;
        std::vector<uint16_t> a(width),b(width);
        for(int row=0;row<128;++row){
            if(!ref.read(reinterpret_cast<char*>(a.data()),width*2) ||
               !native.read(reinterpret_cast<char*>(b.data()),width*2))
                throw std::runtime_error("short capture");
            all[i].add(a.data(),b.data(),width);
            if((i==3 || i==4) && a!=b)end=std::min(end,row);
            if(i==4 && std::all_of(qkv_equal+std::max(0,row-3),qkv_equal+row+1,[](bool v){return v;}))
                matched_conv.add(a.data(),b.data(),width);
            if(i==5 && row<end)matched_state.add(a.data(),b.data(),width);
            if(i==6 && row<end)matched_prefix.add(a.data(),b.data(),width);
            if(i==5 && row==0)prefixes.push_back(end);
            if(row==127)last[i].add(a.data(),b.data(),width);
            if(i==3){
                qkv_equal[row]=std::equal(a.begin(),a.begin()+8192,b.begin());
                qkv.add(a.data(),b.data(),8192);
                z.add(a.data()+8192,b.data()+8192,4096);
                beta.add(a.data()+12288,b.data()+12288,32);
                alpha.add(a.data()+12320,b.data()+12320,32);
            }
        }
    }
    if(ref.peek()!=EOF || native.peek()!=EOF)throw std::runtime_error("trailing data");
    Json report;
    report["equal_prefix_rows"]=prefixes;
    report["recurrent_on_equal_prefix"]=matched_state.report();
    report["projected_on_equal_prefix"]=matched_prefix.report();
    report["convolved_on_equal_windows"]=matched_conv.report();
    for(int i=0;i<8;++i)report["stages"].push_back({{"name",names[i]},{"all",all[i].report()},{"last",last[i].report()}});
    report["input_projection"]={{"qkv",qkv.report()},{"z",z.report()},{"b",beta.report()},{"a",alpha.report()}};
    std::cout<<report.dump(2)<<'\n';
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
