// Offline reference only. Use the pinned, verified GB206 deployment.
#include "graph-summary.hpp"
#include <cuda.h>
#include <filesystem>
using Path=std::filesystem::path;
void check(CUresult r){
    if(r==CUDA_SUCCESS) return;
    const char* message=nullptr;
    cuGetErrorString(r,&message);
    throw std::runtime_error(message?message:"CUDA failure");
}
struct Memory {
    CUdeviceptr p{};
    explicit Memory(size_t n){check(cuMemAlloc(&p,n));check(cuMemsetD8(p,0,n));}
    ~Memory(){cuMemFree(p);}
    void read(const Path& path,size_t offset,size_t size) {
        muxrt::SafeTensorFile file(path,4096);
        auto t=file.entries.at("flare.payload");
        require(offset<=t.bytes && size<=t.bytes-offset,"payload range");
        std::ifstream in(path,std::ios::binary);
        in.seekg(file.offset+t.begin+offset);
        std::vector<char> block(1<<20);
        for(size_t i=0;i<size;i+=block.size()){
            auto n=std::min(block.size(),size-i);
            require(bool(in.read(block.data(),n)),"short payload");
            check(cuMemcpyHtoD(p+i,block.data(),n));
        }
    }
    void save(std::ofstream& out,size_t n){
        std::vector<char> bytes(n);
        check(cuMemcpyDtoH(bytes.data(),p,n));
        out.write(bytes.data(),n);
    }
};
struct Kernel {
    CUmodule module{};
    CUfunction fn{};
    unsigned grid=0,block=0,shared=0;
    ~Kernel(){if(module)cuModuleUnload(module);}
    void init(View body,View payload,View symbol,View call) {
        auto function=fields(body,10).at(number(call,1));
        for(auto mod:fields(body,9)) if(one(mod,1)==one(function,1)){
            require(!module && fields(mod,3).empty(),"unexpected globals");
            auto res=fields(body,8).at(number(mod,2)),sl=one(res,3);
            auto off=number(sl,2),n=number(sl,3),size=number(res,4);
            require(number(res,2)==1 && off<=payload.size() && n<=payload.size()-off && size<=65536,"cubin range");
            std::string code(size,0);
            require(ZSTD_decompress(code.data(),size,payload.data()+off,n)==size,"bad cubin");
            check(cuModuleLoadData(&module,code.data()));
            check(cuModuleGetFunction(&fn,module,std::string(symbol).c_str()));
        }
        auto dim=[](View v){
            unsigned x=varint(v);
            require(varint(v)==1 && varint(v)==1 && v.empty(),"unexpected dimension");
            return x;
        };
        grid=dim(one(call,2));block=dim(one(call,3));shared=number(call,4);
        require(fn && block<=256 && grid<=1024,"invalid launch");
    }
    template<class... T>void run(T... params){
        void* args[]={&params...};
        check(cuLaunchKernel(fn,grid,1,1,block,1,1,shared,nullptr,args,nullptr));
        check(cuCtxSynchronize());
    }
};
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
