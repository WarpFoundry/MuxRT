#include <muxrt/safetensors.hpp>
#include <chrono>
#include <iostream>
int main(int argc,char** argv) {
    if(argc<2) return 1;
    using Clock=std::chrono::steady_clock;
    for(int i=1;i<argc;++i) {
        auto start=Clock::now();
        muxrt::SafeTensorFile f(argv[i],100u<<20);
        double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        std::cerr<<i<<" "<<f.entries.size()<<" "<<f.offset<<" "<<f.bytes<<" "<<ms<<'\n';
        std::cout<<f.offset<<' '<<f.bytes<<'\n';
        for(auto& [name,t]:f.entries)
            std::cout<<muxrt::SafeTensorFile::Json::array({name,t.dtype,t.shape,t.begin,t.bytes}).dump()<<'\n';
    }
}
