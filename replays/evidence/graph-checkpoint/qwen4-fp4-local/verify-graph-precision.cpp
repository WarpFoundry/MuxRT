// Read the pinned v2 inline RankBody after verifying signatures and stored data.
// The field numbers below are from helios/proto/core.proto. This metadata
// probe does not load a module, execute a graph or verify signatures.
#include <set>
#include <map>
#include <iterator>
#include <fstream>
#include <muxrt/safetensors.hpp>
#include <iostream>
#include <string_view>

using View=std::string_view;
using Json=nlohmann::json;
static void require(bool ok,const char* what) {
    if (!ok) throw std::runtime_error(what);
}
static uint64_t varint(View& data) {
    uint64_t value=0;
    for (unsigned shift=0;shift<64;shift+=7) {
        require(!data.empty(),"truncated varint");
        unsigned char byte=data.front();
        data.remove_prefix(1);
        require(shift!=63 || byte<2,"invalid varint");
        value|=uint64_t(byte&127)<<shift;
        if (!(byte&128)) return value;
    }
    throw std::runtime_error("oversized varint");
}
static std::vector<View> fields(View data,unsigned id) {
    std::vector<View> result;
    while (!data.empty()) {
        auto key=varint(data);
        require(key>=8,"bad field tag");
        const auto wire=key&7;
        if (!wire) { varint(data); continue; }
        require(wire==1 || wire==2 || wire==5,"unknown wire type");
        auto size=wire==2 ? varint(data) : wire==1 ? 8u : 4u;
        require(size<=data.size(),"truncated field");
        if ((key>>3)==id) {
            require(wire==2 && result.size()<65536,"bad repeated field");
            result.push_back(data.substr(0,size));
        }
        data.remove_prefix(size);
    }
    return result;
}
static View one(View data,unsigned id) {
    auto list=fields(data,id);
    require(list.size()==1,"missing or duplicate field");
    return list[0];
}
extern "C" size_t ZSTD_decompress(void*,size_t,const void*,size_t);
static uint64_t number(View data,unsigned id) {
    while (!data.empty()) {
        auto tag=varint(data);
        unsigned wire=tag&7;
        if (!wire) {
            auto value=varint(data);
            if ((tag>>3)==id) return value;
            continue;
        }
        require(wire==1 || wire==2 || wire==5,"bad numeric wire");
        auto size=wire==2 ? varint(data) : wire==1 ? 8u : 4u;
        require(size<=data.size(),"bad numeric field size");
        data.remove_prefix(size);
    }
    return 0;
}
static std::string load(const char* path,const char* key,size_t expected,size_t alternate=0) {
    muxrt::SafeTensorFile file(path,1<<20);
    const auto& entry=file.entries.at(key);
    require(entry.dtype=="U8" && (entry.bytes==expected || (alternate && entry.bytes==alternate)),"unexpected payload size");
    std::ifstream input(path,std::ios::binary);
    std::string data(entry.bytes,0);
    input.seekg(file.offset+entry.begin);
    require(bool(input.read(data.data(),data.size())),"incomplete payload");
    return data;
}
static View record(View& bytes) {
    require(bytes.size()>=4,"truncated record");
    uint32_t size=0;
    for (unsigned i=0;i<4;++i) size|=uint32_t(static_cast<uint8_t>(bytes[i]))<<(i*8);
    bytes.remove_prefix(4);
    require(size<=bytes.size(),"truncated body");
    View part=bytes.substr(0,size);
    bytes.remove_prefix(size);
    return part;
}
#include "graph-operands.hpp"
int main(int argc,char** argv) try {
    const bool audit=argc==4 && View(argv[3])=="--gb206-operands";
    const bool local=audit || (argc==4 && View(argv[3])=="--gb206-native");
    require(argc==3 || local,"expected model.safetensors graphs.safetensors [--gb206-native|--gb206-operands]");
    auto data=load(argv[1],"flare.manifest",local ? 542610 : 9492145,local ? 544672 : 0);
    // Keep the manifest, graph payload and symbol counts paired for each audited build.
    const bool rebuilt=local && data.size()==544672;
    auto payload=load(argv[2],"flare.payload",rebuilt ? 255775 : local ? 248302 : 761740);
    View body;
    for (auto rank:fields(data,7)) {
        auto candidate=one(rank,3);
        if (one(candidate,2)==(local ? "gb206-tp1-pool" : "gb202-tp1-pool")) {
            require(body.empty(),"multiple ranks");
            body=candidate;
        }
    }
    std::vector<View> symbols;
    for (auto function:fields(body,10)) symbols.push_back(one(function,2));
    auto graphs=fields(body,11);
    auto resources=fields(body,8);
    require(local ? (symbols.size()==(rebuilt ? 667u : 657u) && graphs.size()==19) : (symbols.size()==1846 && graphs.size()==43),"unexpected function or graph count");
    OperandAudit operands;
    if (audit) operands.configure(body);
    Json result=Json::object();
    for (auto graph:graphs) {
        std::string name(one(graph,1));
        require(!result.contains(name),"duplicate graph");
        unsigned quant=0,gemm=0,fused=0,count=0;
        // Segment serialized node records, not execution timestamps.
        // Parallel branches can contribute multiple calls per route.
        unsigned routes=0,sums=0,ple=0,combine=0,swiglu=0;
        std::string segment;
        Json segments=Json::array();
        auto finish=[&] {
            if (segment.empty()) return;
            if (!segments.empty() && segments.back()["nodes"]==segment)
                segments.back()["repeat"]=segments.back()["repeat"].get<unsigned>()+1;
            else segments.push_back({{"nodes",segment},{"repeat",1}});
            segment.clear();
        };
        std::set<uint64_t> ids;
        for (auto list:fields(graph,6)) while (!list.empty()) ids.insert(varint(list));
        auto resource=resources.at(number(graph,3));
        require(number(resource,2)==2,"not a graph");
        auto slice=one(resource,3);
        auto offset=number(slice,2),bytes=number(slice,3),size=number(resource,4);
        require(offset<=payload.size() && bytes<=payload.size()-offset && size && size<=(128u<<20),"bad graph slice");
        std::string decoded(size,0);
        require(ZSTD_decompress(decoded.data(),size,payload.data()+offset,bytes)==size,"graph decompression failed");
        View records=decoded;
        for (size_t i=0;i<number(graph,4);++i) {
            auto calls=fields(record(records),1);
            if (calls.empty()) continue;
            require(calls.size()==1,"duplicate kernel");
            auto id=number(calls.front(),1);
            require(ids.count(id),"undeclared graph function");
            auto symbol=symbols.at(id);
            if (audit) operands.inspect(calls.front(),symbol,i);
            ++count;
            quant+=symbol.find("A4PackedQuantize")!=View::npos;
            gemm+=symbol.find("A4PackedPrefillGemm")!=View::npos;
            fused+=symbol.find("W4A16FusedMoeKernel")!=View::npos;
            if (symbol=="_route_topk_triton_kernel") {
                finish();
                ++routes;
                segment+='R';
            }
            if (symbol.find("A4PackedQuantize")!=View::npos) segment+='Q';
            if (symbol.find("A4PackedPrefillGemm")!=View::npos) segment+='G';
            if (symbol.find("W4A16FusedMoeKernel")!=View::npos) segment+='F';
            if (symbol.find("W4A16TopKSumKernel")!=View::npos) {
                require(symbol.find("tensorptrbf16gmemalign16o1_tensorptrbf16gmemalign4o1_tensorptrf32gmemo1_tensorptri32gmemo1")
                        !=View::npos,"unexpected top-k sum pointer types");
                ++sums;
                segment+='S';
            }
            ple+=symbol=="_ple_gate_norm_512";
            combine+=symbol=="_combine_norm_512";
            swiglu+=symbol.find("SwiGLUMXFP8RowsQuantLaunch")!=View::npos;
        }
        for (size_t i=0;i<number(graph,5);++i) {
            auto edge=record(records);
            if (audit) operands.edge(edge);
        }
        require(records.empty(),"trailing graph data");
        result[name]={{"kernel_nodes",count},{"a4_quantize",quant},{"a4_gemm",gemm},{"a16_fused",fused}};
        if (audit) operands.finish(result[name],fused);
        finish();
        if (!segments.empty() || ple || combine || swiglu)
            result[name]["routing"]={{"topk",routes},{"sum_bf16_bf16_f32_i32",sums},
                {"ple_gate_norm_512",ple},{"combine_norm_512",combine},{"swiglu_mxfp8_rows",swiglu},
                {"record_order",segments}};
    }
    if (audit) require(operands.total==715,"unexpected GB206 fused call count");
    std::cout<<result.dump(2)<<'\n';
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
