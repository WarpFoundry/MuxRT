// Audit byte coverage in prepared weight initializers. Matching a region
// establishes content, not which graph operand reads the region.
#include "layout.hpp"
#include <cstring>
#include <iostream>
#include <regex>
#include <unordered_map>

namespace {
using namespace mixed_moe;
using Buffer=std::vector<uint8_t>;
void check(bool value,const std::string& message) {
    if (!value) throw std::runtime_error(message);
}
uint64_t first(const uint8_t* data) {
    uint64_t word;
    std::memcpy(&word,data,sizeof(word));
    return word;
}
bool equal(const Tensor& t,const uint8_t* target,bool swizzle) {
    Buffer buf(std::min<size_t>(t.bytes,1<<20));
    if (swizzle) {
        auto cols=t.shape.at(1);
        check(cols%4==0 && t.shape[0]%128==0,"scale geometry");
        buf.resize(cols*128);
        for (size_t offset=0;offset<t.bytes;offset+=buf.size()) {
            t.read(buf.data(),offset,buf.size());
            for (size_t row=0;row<128;row++) for (size_t j=0;j<cols;j++) {
                size_t index=offset+(j/4)*512+(row%32)*16+(row/32)*4+j%4;
                if (target[index]!=buf[row*cols+j]) return false;
            }
        }
        return true;
    }
    for (size_t offset=0;offset<t.bytes;offset+=buf.size()) {
        size_t n=std::min(buf.size(),t.bytes-offset);
        t.read(buf.data(),offset,n);
        if (std::memcmp(buf.data(),target+offset,n)) return false;
    }
    return true;
}
struct Candidate {
    std::string name;
    bool swizzle;
};
}

int main(int argc,char** argv) try {
    const bool local=argc==6 && std::string(argv[5])=="--gb206-native";
    if (argc!=5 && !local) throw std::invalid_argument("expected CHECKPOINT LAYOUT CORE INSPECTION [--gb206-native]");
    Layout source(argv[1],argv[2]);
    const auto plan=Json::parse(std::ifstream(argv[2]));
    const auto report=Json::parse(std::ifstream(argv[4]));
    check(report.at("core").at("signatures_verified")==true,"verify deployment first");
    std::unordered_multimap<uint64_t,Candidate> index;
    Json results=Json::object();
    for (const auto& [name,spec]:plan.at("tensors").items()) {
        if (spec.at("access")!="resident") continue;
        const auto& t=source.tensor(name);
        results[name]=Json::array();
        if (t.bytes<8) continue;
        uint8_t key[8];
        t.read(key,0,8);
        index.emplace(first(key),Candidate{name,false});
        if (t.dtype=="U8" && t.shape.size()==2 && t.shape[0]%128==0 && t.shape[1]%4==0) {
            t.read(key+4,t.shape[1]*32,4);
            index.emplace(first(key),Candidate{name,true});
        }
    }
    std::map<std::string,std::vector<Json>> by_file;
    for (const auto& init:report.at("ranks").at(0).at("memory_map").at("initializers")) {
        auto path=init.at("file").get<std::string>();
        if (path.rfind("weights/",0)!=0) continue;
        check((local ? std::regex_match(path,std::regex("weights/(layer-0[0-3][0-9]|misc)\\.safetensors")) :
               std::regex_match(path,std::regex("weights/(shared|tp1/rank-0)/group-[0-9]{3}\\.safetensors"))) &&
              init.at("tensor")=="flare.payload","unexpected payload");
        by_file[path].push_back(init);
    }
    for (auto& [path,regions]:by_file) {
        auto file=fs::path(argv[3])/path;
        muxrt::SafeTensorFile header(file,4096);
        auto& payload=header.entries.at("flare.payload");
        std::ifstream stream(file,std::ios::binary);
        Buffer data;
        for (const auto& region:regions) {
            auto base=region.at("source_offset").get<size_t>();
            auto size=region.at("nbytes").get<size_t>();
            check(size<=1u<<30 && base<=payload.bytes && size<=payload.bytes-base,"range");
            data.resize(size);
            stream.seekg(header.offset+payload.begin+base);
            check(bool(stream.read(reinterpret_cast<char*>(data.data()),size)),"payload read");
            for (size_t pos=0;pos+8<=size;pos+=256) {
                auto [it,end]=index.equal_range(first(data.data()+pos));
                for (;it!=end;++it) {
                    auto& [name,swizzle]=it->second;
                    auto& matches=results.at(name);
                    const auto& t=source.tensor(name);
                    if (t.bytes>size-pos || matches.size()>=2 || !equal(t,data.data()+pos,swizzle)) continue;
                    matches.push_back({{"allocation",region.at("allocation")},
                        {"offset",region.at("destination_offset").get<uint64_t>()+pos},
                        {"encoding",swizzle?"scale_128x4":"raw"}});
                }
            }
        }
    }
    size_t matched=0,bytes=0,unique=0;
    for (const auto& [name,regions]:results.items()) if (!regions.empty()) {
        ++matched;
        bytes+=source.tensor(name).bytes;
        if (regions.size()==1) ++unique;
    }
    std::cout<<Json{{"summary",{{"checked",results.size()},{"matched",matched},{"bytes",bytes},
                     {"single_match",unique}}},{"matches",results}}.dump()<<'\n';
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
