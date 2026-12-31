#include <iostream>
#include "sequence.cuh"
#include <fstream>
using namespace mixed_moe;
int main(int argc,char**argv) try {
    if(argc!=5) return 2;
    Layout layout(argv[1],argv[2]);
    auto& table=layout.tensor("model.language_model.embed_tokens.weight");
    auto& gain=layout.tensor("model.language_model.layers.0.attn_hyper_connection.hc_norm.weight");
    if(gain.dtype!="F32" || gain.bytes!=8192*4 || table.dtype!="BF16") return 3;
    std::vector<float> raw(8192);
    gain.read(raw.data(),0,gain.bytes);
    std::ofstream out(argv[4],std::ios::binary);
    for(auto x:raw) {float g=1.f+x;out.write((char*)&g,4);}
    Buffer<B> state(128*8192),norm(128*8192);
    Buffer<float> weight(8192);
    checked(cudaMemcpy(weight.data(),raw.data(),gain.bytes,cudaMemcpyHostToDevice));
    auto prompts=Json::parse(std::ifstream(argv[3]));
    std::vector<B> data(128*8192);
    for(auto& ids:prompts){
        if(ids.size()!=128) return 4;
        for(unsigned i=0;i<128;++i){
            auto x=data.data()+i*8192;
            table.row(ids[i].get<unsigned>(),x,4096);
            out.write((char*)x,4096);
            for(int j=1;j<4;++j) std::copy_n(x,2048,x+j*2048);
        }
        out.write((char*)data.data(),data.size()*2);
        checked(cudaMemcpy(state.data(),data.data(),data.size()*2,cudaMemcpyHostToDevice));
        group_norm<<<dim3(4,128),256>>>(state.data(),weight.data(),norm.data(),2048);
        checked(cudaGetLastError());
        checked(cudaMemcpy(data.data(),norm.data(),data.size()*2,cudaMemcpyDeviceToHost));
        out.write((char*)data.data(),data.size()*2);
    }
    return !out.flush();
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
