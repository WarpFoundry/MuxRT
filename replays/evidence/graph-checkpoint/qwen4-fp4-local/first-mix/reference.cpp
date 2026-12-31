#include "launch.hpp"
int main(int argc,char**argv) try {
    if(argc!=4)return 2;
    Path core=argv[1],rank=core/"deployments/gb206-tp1-pool/rank-0";
    auto mf=core/"model.safetensors";
    auto data=load(mf.c_str(),"flare.manifest",544672);
    auto payload=load((rank/"kernels.safetensors").c_str(),"flare.payload",2723248);
    View body;
    for(auto rankBody:fields(data,7))if(one(one(rankBody,3),2)=="gb206-tp1-pool")body=one(rankBody,3);
    // Establish the two source offsets by following kernel parameters
    // back to a slice in the pinned rank. No live graph addresses are used.
    auto source=[&](View call,unsigned index,size_t bytes){
        auto arg=one(fields(call,5).at(index),1);
        uint64_t address=0,base=0;
        require(arg.size()==8,"pointer size");
        std::memcpy(&address,arg.data(),8);
        for(auto a:fields(body,5)) if(one(a,1)=="device-39") base=number(a,4);
        require(base && address>=base,"unbound address");
        for(auto init:fields(body,6)) if(one(init,1)=="device-39"){
            auto slice=one(one(init,3),1);
            auto start=number(init,2),size=number(slice,3);
            if(start>address-base)continue;
            auto delta=address-base-start;
            if(delta<=size && bytes<=size-delta) return number(slice,2)+delta;
        }
        throw std::runtime_error("initializer missing");
    };
    check(cuInit(0));
    CUcontext ctx;
    check(cuDevicePrimaryCtxRetain(&ctx,0));
    check(cuCtxSetCurrent(ctx));
    Kernel stages[3];
    uint64_t tableOffset=0,gainOffset=0;
    graph_summary(mf.c_str(),(rank/"graphs.safetensors").c_str(),true,true,
        [&](const std::string& name,unsigned i,View symbol,View call){
            if(name!="prefill128-no-mtp" || i<33 || i>35)return;
            const char* required[]={"_Embedding_","triton_poi_fused_copy_slice","_GroupedRmsNorm_"};
            require(symbol.find(required[i-33])!=View::npos,"unexpected stage");
            if(i==33)tableOffset=source(call,0,248320ull*4096);
            if(i==35)gainOffset=source(call,1,32768);
            stages[i-33].init(body,payload,symbol,call);
        });
    require(tableOffset==57147392 && gainOffset==272343628,"unexpected source layout");
    for(auto& stage:stages)require(stage.fn,"incomplete prefix");
    constexpr size_t input=128*2048*2,width=4*input;
    Memory table(248320ull*4096),ids(1024),emb(input),count(512),state(width),copy(width),norm(width),gain(32768);
    table.read(core/"weights/misc.safetensors",tableOffset,248320ull*4096);
    gain.read(rank/"initial-state.safetensors",gainOffset,32768);
    std::ofstream out(argv[3],std::ios::binary);
    gain.save(out,32768);
    auto prompts=Json::parse(std::ifstream(argv[2]));
    int length=128;
    check(cuMemcpyHtoD(count.p,&length,4));
    for(auto& seq:prompts){
        auto tokens=seq.get<std::vector<int64_t>>();
        require(tokens.size()==128,"length");
        for(auto id:tokens)require(id>=0 && id<248320,"token");
        check(cuMemcpyHtoD(ids.p,tokens.data(),1024));
        stages[0].run(table.p,ids.p,emb.p,count.p,128,248320ull,2048ull,1);
        emb.save(out,input);
        stages[1].run(emb.p,state.p,copy.p,1048576,0ull,0ull);
        state.save(out,width);
        stages[2].run(state.p,gain.p,norm.p,1e-6f,8192ull);
        norm.save(out,width);
    }
    return !out.flush();
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
