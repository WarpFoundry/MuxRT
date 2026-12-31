#include <iostream>
#include <fstream>
#include "sequence.cuh"
using namespace mixed_moe;
#ifdef TRIAL
#include "partition.cuh"
#endif
struct Differences {
    size_t compared=0,changed=0;
    float peak=0;
    double diff=0,total=0;
    void add(B a,B b){
        auto x=float(a), y=float(b);
        if(!std::isfinite(x)||!std::isfinite(y)) throw std::runtime_error("invalid output");
        ++compared;
        changed+=std::memcmp(&a,&b,sizeof(B))!=0;
        peak=std::max(peak,std::abs(x-y));
        diff+=double(x-y)*(x-y);total+=double(y)*y;
    }
    void print(const char* name){
        if(!compared || !total)throw std::runtime_error("empty output");
        std::cout<<name<<" "<<compared<<" "<<changed<<" "<<peak<<" "<<sqrt(diff/total)<<"\n";
    }
};
int main(int argc,char**argv) try {
    if(argc!=6)return 2;
    Layout layout(argv[1],argv[2]);
    std::vector<uint8_t> buf;
    Upload store((256+256+4)*8192*2,buf);
    const std::string prefix="model.language_model.layers.0.attn_hyper_connection.";
    auto dense=[&](std::string name,unsigned n,unsigned k){
        return store.dense(layout.tensor(prefix+name+".weight"),n,k);
    };
    auto down=dense("input_mix_weight_down",256,8192),up=dense("input_mix_weight_up",8192,256),
        gate=dense("block_inject_weight",4,8192);
    store.finish_slot();
    constexpr int rows=128;
    Buffer<B> norm(rows*8192),act(rows*256),result(rows*2048);
    Buffer<float> proj(rows*256),gains(rows*4),logits(rows*8192);
    std::vector<B> data(rows*8192),expected(rows*272),hidden(rows*256),mixed(rows*2048);
    std::vector<float> tmp(rows*256),gain(rows*4);
    std::ifstream input(argv[3],std::ios::binary),ref(argv[4],std::ios::binary);
    auto read=[](std::ifstream& in,std::vector<B>& v){
        if(!in.read((char*)v.data(),v.size()*2))throw std::runtime_error("short record");
    };
    Differences low,inject,silu,joined,siluOnly,gateOnly;
    input.seekg(8192*4);
    while(input.peek()!=EOF){
        input.seekg(rows*(2048+8192)*2,std::ios::cur);
        read(input,data);read(ref,expected);read(ref,hidden);read(ref,mixed);
        checked(cudaMemcpy(norm.data(),data.data(),data.size()*2,cudaMemcpyHostToDevice));
#ifdef TRIAL
        if(std::stoi(argv[5])>128){
            matrix<8192,3>(down,norm.data(),proj.data(),rows);
            matrix<8192,3>(gate,norm.data(),gains.data(),rows);
        }else{
            matrix<8192,4>(down,norm.data(),proj.data(),rows);
            matrix<8192,4>(gate,norm.data(),gains.data(),rows);
        }
#else
        fanout<Encoding::BF16>(norm.data(),nullptr,rows,{{gate,gains.data()},{down,proj.data()}});
#endif
        checked(cudaMemcpy(tmp.data(),proj.data(),tmp.size()*4,cudaMemcpyDeviceToHost));
        checked(cudaMemcpy(gain.data(),gains.data(),gain.size()*4,cudaMemcpyDeviceToHost));
        for(int i=0;i<rows;++i){
            for(int j=0;j<256;++j) low.add(B(tmp[i*256+j]),expected[i*272+j]);
            for(int j=0;j<4;++j) inject.add(B(gain[i*4+j]),expected[i*272+256+j]);
        }
        for(int isolated=0;isolated<2;++isolated){
            if(isolated){
                for(int i=0;i<rows;++i) for(int j=0;j<256;++j) tmp[i*256+j]=float(expected[i*272+j]);
                checked(cudaMemcpy(proj.data(),tmp.data(),tmp.size()*4,cudaMemcpyHostToDevice));
            }
            shrink_gate<<<rows,256>>>(proj.data(),act.data(),4);
            checked(cudaMemcpy(data.data(),act.data(),hidden.size()*2,cudaMemcpyDeviceToHost));
            for(size_t i=0;i<hidden.size();++i)(isolated?siluOnly:silu).add(data[i],hidden[i]);
            if(isolated)checked(cudaMemcpy(act.data(),hidden.data(),hidden.size()*2,cudaMemcpyHostToDevice));
#ifdef TRIAL
            matrix<256,1>(up,act.data(),logits.data(),rows);
#else
            tile_project<Encoding::BF16>(up,act.data(),logits.data(),nullptr,rows);
#endif
            merge_groups<<<dim3(8,rows),256>>>(norm.data(),logits.data(),result.data(),2048,4);
            checked(cudaMemcpy(data.data(),result.data(),mixed.size()*2,cudaMemcpyDeviceToHost));
            for(size_t i=0;i<mixed.size();++i)(isolated?gateOnly:joined).add(data[i],mixed[i]);
        }
    }
    if(ref.peek()!=EOF) return 3;
    low.print("down");inject.print("injection");silu.print("silu");joined.print("merged");
    siluOnly.print("silu_same_input");gateOnly.print("merged_same_input");
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
