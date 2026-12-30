// Read the pinned inline DeploymentBody from Flare's verified v2 container.
// Field numbers follow helios/proto/core.proto at 22853e7. No code is loaded.
#include <muxrt/safetensors.hpp>
#include <cstring>
#include <iostream>
#include <string_view>

namespace {
using Bytes=std::string_view;
using Json=nlohmann::json;
namespace fs=std::filesystem;
void require(bool ok,const std::string& key) {
    if (!ok) throw std::runtime_error("lookup mismatch: "+key);
}
uint64_t varint(Bytes& s) {
    uint64_t value=0;
    for (unsigned shift=0;shift<64 && !s.empty();shift+=7) {
        const auto b=static_cast<unsigned char>(s.front());
        s.remove_prefix(1);
        if (shift==63) require(b<=1,"varint overflow");
        value|=uint64_t(b&127)<<shift;
        if (!(b&128)) return value;
    }
    throw std::runtime_error("invalid varint");
}
struct Message {
    std::map<unsigned,std::vector<Bytes>> fields;
    explicit Message(Bytes s) {
        while (!s.empty()) {
            auto tag=varint(s);
            require(tag>=8 && tag<=UINT32_MAX,"tag");
            auto& values=fields[tag];
            if ((tag&7)==0) {
                auto before=s;
                varint(s);
                values.push_back(before.substr(0,before.size()-s.size()));
                continue;
            }
            auto len=(tag&7)==2 ? varint(s) : (tag&7)==5 ? 4 : (tag&7)==1 ? 8 : 0;
            require(((tag&7)==1 || (tag&7)==2 || (tag&7)==5) && len<=s.size(),"length");
            values.push_back(s.substr(0,len));
            s.remove_prefix(len);
        }
    }
    Bytes one(unsigned tag) const {
        const auto& v=fields.at(tag);
        require(v.size()==1,"singular field");
        return v.front();
    }
    Bytes bytes(unsigned id) const { return one(8*id+2); }
    uint64_t number(unsigned id) const { auto v=one(8*id);return varint(v); }
    std::vector<uint64_t> vector(unsigned id) const {
        auto v=bytes(id);
        std::vector<uint64_t> out;
        while (!v.empty()) out.push_back(varint(v));
        return out;
    }
};
}

int main(int argc,char** argv) try {
    const bool local=argc==4 && std::string(argv[3])=="--gb206-native";
    if (argc!=3 && !local) throw std::invalid_argument("expected CHECKPOINT CORE [--gb206-native]");
    fs::path root(argv[1]), file=fs::path(argv[2])/"model.safetensors";
    muxrt::SafeTensorFile core(file,1<<20);
    const auto& entry=core.entries.at("flare.manifest");
    require(entry.bytes<=16u<<20,"manifest size");
    std::string data(entry.bytes,'\0');
    require(bool(std::ifstream(file,std::ios::binary).seekg(core.offset+entry.begin)
        .read(data.data(),entry.bytes)),"manifest");
    const Message envelope(data);
    Bytes deployment;
    for (Bytes signed_body:envelope.fields.at(6*8+2)) {
        auto body=Message(signed_body).bytes(2);
        if (Message(body).bytes(1)==(local ? "gb206-tp1-pool" : "gb202-tp1-pool")) {
            require(deployment.empty(),"ambiguous deployment");
            deployment=body;
        }
    }
    const Message engram(Message(deployment).bytes(7)),table(engram.bytes(4)),hash(table.bytes(7));
    require(!engram.fields.count(10) && engram.number(3)==248320,"vocabulary");
    require(table.number(1)==1 && table.number(2)==160003584 && table.number(3)==128 &&
            table.number(4)==16 && table.number(12)==2,"table geometry");
    const auto config=Json::parse(std::ifstream(root/"config.json")).at("text_config");
    require(engram.number(2)==config.at("eos_token_id") && hash.number(1)==2,"EOS policy");
    const auto index=Json::parse(std::ifstream(root/"model.safetensors.index.json")).at("weight_map");
    const std::string base="model.language_model.layers.1.ple.ple_embedding.";
    auto read=[&](std::string name,const char* type,size_t count) {
        name=base+name;
        fs::path shard=index.at(name).get<std::string>();
        require(shard==shard.filename() && shard.extension()==".safetensors","path");
        muxrt::SafeTensorFile source(root/shard,100u<<20);
        auto& spec=source.expect(name,type,Json::array({count}),1);
        std::string raw(spec.bytes,'\0');
        require(bool(std::ifstream(root/shard,std::ios::binary).seekg(source.offset+spec.begin)
            .read(raw.data(),spec.bytes)),name);
        return raw;
    };
    require(read("ngram_embedding.weight_scale_2","F32",1)==table.one(14*8+5),"global scale");
    auto orders=hash.vector(2);
    require(orders.size()==16,"orders");
    for (size_t i=0;i<16;++i) require(orders[i]==2+i/8,"head order");
    for (auto [id,name]:std::map<unsigned,std::string>{{3,"layer_multipliers"},
            {4,"ngram_heads_vocab_sizes"},{5,"ngram_heads_offsets"}}) {
        auto values=hash.vector(id);
        const auto raw=read(name,"I64",values.size());
        require(raw.size()==values.size()*8 && std::memcmp(raw.data(),values.data(),raw.size())==0,name);
    }
    std::cout<<"Matched global scale, EOS policy, head order, multipliers, moduli and offsets\n";
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
