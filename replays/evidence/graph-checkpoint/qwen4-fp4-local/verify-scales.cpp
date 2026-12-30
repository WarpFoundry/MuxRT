// GB202 stores compressed block scales. GB206 carries them with the routed
// matrices checked in verify-routed.cpp. Both have separate FP32 vectors.
#include "layout.hpp"
#include <iostream>
#include <cstring>
#include <cmath>
#include <regex>

namespace {
using namespace mixed_moe;
using Bytes=std::vector<uint8_t>;
void require(bool ok,const std::string& what) {
    if (!ok) throw std::runtime_error("scale mismatch: "+what);
}
template<class T> T get(const Bytes& data,size_t offset) {
    T v;
    if (offset>data.size() || data.size()-offset<sizeof(v)) throw std::runtime_error("short plane");
    std::memcpy(&v,data.data()+offset,sizeof(v));
    return v;
}
// In this deployment each layer retains four 256-element FP32 vectors.
// Reproduce the reciprocal in FP32, and undo the exact power-of-two
// adjustment paired with the packed E4M3 scale representation.
void verify_vectors(const Layout& layout,const fs::path& core,const std::vector<Json>& regions,bool local) {
    require(regions.size()==160,"vector count");
    size_t mismatches=0,unit=0;
    auto scalar=[](const Tensor& tensor) {
        float value;
        require(tensor.dtype=="F32" && tensor.bytes==4,"scalar type");
        tensor.read(&value,0,sizeof(value));
        require(value>0 && std::isfinite(value),"scalar range");
        return value;
    };
    for (unsigned layer=0;layer<40;++layer) {
        float vectors[4][256];
        for (unsigned n=0;n<4;++n) {
            const auto& init=regions[layer*4+n];
            auto path=init.at("file").get<std::string>();
            require(local ? path=="weights/layer-"+std::to_string(1000+layer).substr(1)+".safetensors" :
                    std::regex_match(path,std::regex("weights/shared/group-[0-9]{3}\\.safetensors")),"vector file");
            muxrt::SafeTensorFile header(core/path,4096);
            const auto& payload=header.entries.at("flare.payload");
            auto offset=init.at("source_offset").get<size_t>();
            require(offset<=payload.bytes && 1024<=payload.bytes-offset,"vector range");
            std::ifstream stream(core/path,std::ios::binary);
            stream.seekg(header.offset+payload.begin+offset);
            require(bool(stream.read(reinterpret_cast<char*>(vectors[n]),1024)),"vector");
        }
        for (unsigned expert=0;expert<256;++expert) {
            auto key="model.language_model.layers."+std::to_string(layer)+".mlp.experts."+std::to_string(expert)+".";
            for (auto proj:{"gate","up","down"}) {
                auto name=key+proj+"_proj.weight";
                const auto& m=layout.matrix(name);
                auto i=proj[0]=='d'?2:0;
                require(m.input && m.global,name);
                require(std::ldexp(vectors[i+1][expert],-119)==scalar(*m.global),name+" global");
                mismatches+=vectors[i][expert]!=1.0f/scalar(*m.input);
                unit+=vectors[i][expert]==1.0f;
            }
        }
    }
    if (mismatches) {
        std::cerr<<"30720 global weight scales matched, "<<mismatches
                 <<" input reciprocal mismatches, "<<unit<<" unit inputs\n";
        throw std::runtime_error("input scale coverage incomplete");
    }
}
size_t plane(const Layout& layout,unsigned layer,bool down,const Bytes& data,size_t offset) {
    const size_t rows=down?2048:1024, cols=down?32:128;
    const size_t count=rows*cols*256, groups=count/16384;
    const auto start=get<uint32_t>(data,offset);
    const auto bases=offset+1024, codes=bases+rows*256;
    const auto ranges=codes+count/2, runs=ranges+4*groups, positions=runs+66*groups;
    const auto values=offset+start;
    require(values>=positions && (values-positions)%2==0,"exception span");
    const auto total=(values-positions)/2, end=values+total;
    require(end<=data.size(),"exception values");
    Bytes decoded(count),raw(65536);
    for (size_t i=0;i<count;++i) {
        auto row=i%128+(i/(128*cols))*128;
        auto code=(data[codes+i/2]>>(4*(i%2)))&15;
        decoded[i]=data[bases+row]+code;
    }
    size_t cursor=0;
    for (size_t group=0;group<groups;++group) {
        auto first=get<uint32_t>(data,ranges+group*4);
        require(first==cursor,"group");
        for (size_t atom=0;atom<32;++atom) {
            auto pos=runs+66*group+2*atom;
            require(first+get<uint16_t>(data,pos)==cursor,"interval");
            size_t limit=first+get<uint16_t>(data,pos+2);
            require(cursor<=limit && limit<=total,"range");
            for (;cursor<limit;++cursor) {
                auto j=get<uint16_t>(data,positions+2*cursor);
                require(j<512,"exception location");
                decoded[group*16384+atom*512+j]=data[values+cursor];
            }
        }
    }
    require(cursor==total,"exception count");
    for (unsigned e=0;e<256;++e) {
        auto key="model.language_model.layers."+std::to_string(layer)+".mlp.experts."+std::to_string(e)+".";
        for (unsigned half=0;half<(down?1u:2u);++half) {
            auto name=key+(down?"down":half?"up":"gate")+"_proj.weight";
            auto& source=*layout.matrix(name).blocks;
            require(source.bytes==raw.size() && source.dtype=="F8_E4M3",name);
            source.read(raw.data(),0,raw.size());
            for (size_t i=0;i<raw.size();++i) {
                auto r=i/cols+half*512;
                auto lane=(r%8)*8+((r/8)%2)*2+((r/16)%2)+((r/32)%2)*4+((r/64)%2)*64;
                auto index=e*rows*cols+(r/128*cols+i%cols)*128+lane;
                if (decoded[index]!=raw[i]+120) {
                    std::cerr<<name<<" "<<i<<" expected "<<int(raw[i])+120<<" got "<<int(decoded[index])<<'\n';
                    throw std::runtime_error("scale byte");
                }
            }
        }
    }
    return (end+15)/16*16;
}
}

// Main follows the pinned deployment allocation order.
int main(int argc,char** argv) try {
    const bool local=argc==5 && std::string(argv[4])=="--gb206-native";
    if (argc!=4 && !local) throw std::invalid_argument("expected CHECKPOINT CORE REPORT [--gb206-native]");
    const Layout source(argv[1]);
    const auto report=Json::parse(std::ifstream(argv[3]));
    require(report.at("core").at("signatures_verified")==true,"unsigned report");
    std::map<size_t,Json> regions;
    for (auto& init:report.at("ranks").at(0).at("memory_map").at("initializers")) {
        size_t n=init.at("nbytes");
        if (local) {
            if (n!=1024 || init.at("allocation")!="device-39" || init.at("file")=="weights/misc.safetensors") continue;
        } else if ((n!=1024 && (n<8900000 || n>27000000)) || init.at("allocation")!="device-120") continue;
        require(regions.emplace(init.at("destination_offset").get<size_t>(),init).second,"duplicate destination");
    }
    unsigned planes=0;
    std::vector<Json> vectors;
    for (auto& [dest,init]:regions) {
        if (init.at("nbytes")==1024) { vectors.push_back(init);continue; }
        auto path=init.at("file").get<std::string>();
        if (!std::regex_match(path,std::regex("weights/tp1/rank-0/group-[0-9]{3}\\.safetensors"))) continue;
        auto file=fs::path(argv[2])/path;
        muxrt::SafeTensorFile header(file,4096);
        auto& payload=header.entries.at("flare.payload");
        size_t base=init.at("source_offset"),size=init.at("nbytes");
        require(base<=payload.bytes && size<=payload.bytes-base,"region bounds");
        std::ifstream stream(file,std::ios::binary);
        stream.seekg(header.offset+payload.begin+base);
        uint32_t start;
        require(bool(stream.read(reinterpret_cast<char*>(&start),4)),"header");
        if (!(start>size*0.65 && start<size)) continue;
        Bytes data(size);
        stream.seekg(header.offset+payload.begin+base);
        require(bool(stream.read(reinterpret_cast<char*>(data.data()),size)),"payload");
        for (size_t offset=0;offset<size;) {
            std::cerr<<"plane "<<planes<<" at "<<dest+offset<<'\n';
            offset=plane(source,planes/2,planes%2,data,offset);
            ++planes;
        }
    }
    if (local) {
        verify_vectors(source,argv[2],vectors,true);
        std::cout<<"Verified 61440 FP32 scalar bindings\n";
        return 0;
    }
    require(planes==80,"plane count");
    verify_vectors(source,argv[2],vectors,false);
    std::cout<<"Verified all 30720 expert scale matrices and 61440 FP32 scalar bindings\n";
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
