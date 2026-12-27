// Offline comparison only. Read original 4-bit codes in the deployment's
// MMA tile order and compare every byte. Never convert a value to float.
#include "layout.hpp"
#include <array>
#include <iostream>

namespace {
using namespace mixed_moe;
constexpr size_t matrix_bytes=512*1024, expert_bytes=3*matrix_bytes;
void require(bool ok, const std::string& name) {
    if (!ok) throw std::runtime_error("routed weight mismatch: "+name);
}

// One packed 16-input by 64-output tile. Rows 0..7 select a 64-byte
// stripe. The low and high nibbles carry input indices k and k+8.
size_t lane(unsigned row,unsigned k) {
    return (row%8)*64+(row/16)*4+(row/8)%2+(k%2)*2+(k/2)*16;
}

void compare(const Layout& source,const std::string& name,const uint8_t* packed,
             unsigned rows,unsigned cols,unsigned pitch) {
    const auto& tensor=*source.matrix(name).weight;
    require(tensor.dtype=="U8" && tensor.shape==std::vector<size_t>{rows,cols/2}
            && tensor.bytes==matrix_bytes,name);
    std::vector<uint8_t> raw(matrix_bytes);
    tensor.read(raw.data(),0,raw.size());
    for (unsigned n=0;n<rows;n+=64) {
        for (unsigned k=0;k<cols;k+=16) {
            auto tile=packed+((k/16)*pitch+n/64)*512;
            for (unsigned r=0;r<64;++r) {
                auto row=raw.data()+(n+r)*(cols/2)+k/2;
                for (unsigned j=0;j<4;++j) {
                    auto lo=row[j],hi=row[j+4];
                    if (tile[lane(r,j*2)]!=((lo&15)|(hi<<4 & 240)) ||
                        tile[lane(r,j*2+1)]!=((lo>>4)|(hi&240)))
                        throw std::runtime_error(name+" at tile "+std::to_string(n)+","+std::to_string(k));
                }
            }
        }
    }
}

std::ifstream payload(const fs::path& file,size_t bytes) {
    muxrt::SafeTensorFile shard(file,4096);
    const auto& entry=shard.expect("flare.payload","U8",Json::array({bytes}),1);
    std::ifstream stream(file,std::ios::binary);
    stream.seekg(shard.offset+entry.begin);
    require(stream.good(),file.filename());
    return stream;
}
}

int main(int argc,char** argv) try {
    if (argc!=3) throw std::invalid_argument("expected CHECKPOINT CORE");
    std::array<bool,512> seen{};
    for (unsigned r=0;r<64;++r) for (unsigned k=0;k<8;++k) {
        auto i=lane(r,k);
        require(!seen.at(i),"tile bijection");
        seen.at(i)=true;
    }
    const Layout source(argv[1]);
    fs::path core=argv[2];
    auto directory=payload(core/"deployments/gb202-tp1-pool/rank-0/extents-tiered_moe-dir.safetensors",
                           10240*24);
    std::vector<uint8_t> packed(expert_bytes);
    for (unsigned segment=0;segment<4;++segment) {
        auto input=payload(core/"weights"/("extents-tiered_moe-seg-"+std::to_string(segment)+".safetensors"),
                           expert_bytes*2560);
        for (unsigned i=0;i<2560;++i) {
            std::array<uint64_t,3> entry{};
            require(bool(directory.read(reinterpret_cast<char*>(entry.data()),24)) &&
                    entry==std::array<uint64_t,3>{segment,i*expert_bytes,expert_bytes},"directory");
            require(bool(input.read(reinterpret_cast<char*>(packed.data()),expert_bytes)),"payload");
            auto layer=segment*10+i/256;
            auto key="model.language_model.layers."+std::to_string(layer)+".mlp.experts."
                    +std::to_string(i%256)+".";
            compare(source,key+"gate_proj.weight",packed.data(),512,2048,16);
            compare(source,key+"up_proj.weight",packed.data()+8*512,512,2048,16);
            compare(source,key+"down_proj.weight",packed.data()+2*matrix_bytes,2048,512,32);
            if (i%256==255) std::cerr<<"Verified layer "<<layer<<'\n';
        }
    }
    std::cout<<"Matched 30720 routed matrices, "<<10240*expert_bytes<<" bytes\n";
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
