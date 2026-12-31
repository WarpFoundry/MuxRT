// Read-only offline audit for the verified GB206 deployment.
// Write only the selected modules to the caller's temporary directory.
#include "../graph-summary.hpp"
extern "C" size_t ZSTD_decompress(void*,size_t,const void*,size_t);

int main(int argc,char** argv) try {
    require(argc==4,"expected manifest, graphs and kernel payloads");
    auto data=load(argv[1],"flare.manifest",544672);
    auto payload=load(argv[3],"flare.payload",2723248);
    View body;
    for (auto r:fields(data,7))
        if (one(one(r,3),2)=="gb206-tp1-pool") body=one(r,3);
    std::map<unsigned,unsigned> calls;
    auto summary=graph_summary(argv[1],argv[2],true,true,
        [&](const std::string&,unsigned,View symbol,View call){
            if (symbol.find("W4A16FusedMoeKernel")==View::npos) return;
            auto args=fields(call,5);
            require(args.size()==30 && one(args[15],1).size()==8,"unexpected ABI");
            for (auto i:{10,11}) {
                auto v=one(args[i],1);
                require(v.size()==16 && static_cast<unsigned char>(v[8])==128 &&
                        !v[9] && !v[10] && !v[11],"unexpected scale extent");
            }
            unsigned id=number(call,1);
            if (++calls[id]>1) return;
            auto function=fields(body,10).at(id);
            bool found=false;
            for (auto mod:fields(body,9)) if (one(mod,1)==one(function,1)) {
                require(!found && fields(mod,3).empty(),"unexpected module");
                found=true;
                auto res=fields(body,8).at(number(mod,2)),sl=one(res,3);
                auto off=number(sl,2),n=number(sl,3),size=number(res,4);
                require(number(res,2)==1 && off<=payload.size() &&
                        n<=payload.size()-off && size<=262144,"invalid module range");
                std::string code(size,0);
                require(ZSTD_decompress(code.data(),size,payload.data()+off,n)==size,"bad module");
                std::ofstream out(std::to_string(id)+".cubin",std::ios::binary);
                require(bool(out.write(code.data(),size)),"write failed");
            }
            require(found,"missing module");
        });
    require(calls.size()==4,"unexpected fused kernel set");
    for (auto [id,count]:calls) std::cout<<id<<' '<<count<<'\n';
    std::ofstream("operands.json")<<summary.dump(2)<<'\n';
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
