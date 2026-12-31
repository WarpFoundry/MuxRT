// Standalone prefix continuation for the verified GB206 rank only.
// Use local buffers for all operands, tensor maps and scalar storage.
#include "../first-mix/launch.hpp"
struct Gemm { unsigned char bytes[640]{}; };
struct Reduce { unsigned char bytes[60]{}; };
void bind(Gemm& g,int offset,CUdeviceptr p) {
    std::memcpy(g.bytes+offset,&p,sizeof p);
}
void map_operand(Gemm& g,int offset,CUdeviceptr p) {
    alignas(128) CUtensorMap map;
    static_assert(sizeof(map)==128);
    std::memcpy(&map,g.bytes+offset,sizeof map);
    check(cuTensorMapReplaceAddress(&map,reinterpret_cast<void*>(p)));
    std::memcpy(g.bytes+offset,&map,sizeof map);
}
int main(int argc,char**argv) try {
    if(argc!=5)return 2;
    int n=std::stoi(argv[4]);
    require(n==128 || n==256 || n==512,"unsupported rows");
    const unsigned start=n==512 ? 34 : 36;
    Path core=argv[1],rank=core/"deployments/gb206-tp1-pool/rank-0";
    auto mf=core/"model.safetensors";
    auto data=load(mf.c_str(),"flare.manifest",544672);
    auto payload=load((rank/"kernels.safetensors").c_str(),"flare.payload",2723248);
    View body;
    for(auto r:fields(data,7))if(one(one(r,3),2)=="gb206-tp1-pool")body=one(r,3);
    check(cuInit(0));
    CUcontext ctx;
    check(cuDevicePrimaryCtxRetain(&ctx,0));
    check(cuCtxSetCurrent(ctx));
    Kernel stages[4];
    Gemm gemm;
    Reduce reduce;
    graph_summary(mf.c_str(),(rank/"graphs.safetensors").c_str(),true,true,
        [&](const std::string& name,unsigned i,View symbol,View call){
            if(name!="prefill"+std::to_string(n)+"-no-mtp" || i<start || i>=start+4)return;
            const char* expected[]={"_splitK_TNNN","splitKreduce","_ScaledSilu_","_hc_gate_bptr_4acc"};
            require(symbol.find(expected[i-start])!=View::npos,"stage");
            auto args=fields(call,5);
            const unsigned counts[]={1,22,4,7};
            require(args.size()==counts[i-start],"argument count");
            auto first=one(args.front(),1);
            if(i==start){
                require(first.size()==640,"GEMM layout");
                std::memcpy(gemm.bytes,first.data(),640);
            }
            if(i==start+1){
                require(first.size()==60,"reduction layout");
                std::memcpy(reduce.bytes,first.data(),60);
            }
            stages[i-start].init(body,payload,symbol,call);
        });
    for(auto& k:stages)require(k.fn,"missing stage");
    const size_t width=n*8192*2,rows=n*272*2;
    Memory norm(width),down(272*8192*2),up(8192*256*2),scratch(4<<20),out(rows),
           act(n*256*2),mixed(n*2048*2),scalar(8);
    auto layer=core/"weights/layer-000.safetensors";
    down.read(layer,40353792,256*8192*2);
    Memory gain(4*8192*2);
    gain.read(layer,40255488,4*8192*2);
    check(cuMemcpyDtoD(down.p+256*8192*2,gain.p,4*8192*2));
    up.read(layer,44548096,8192*256*2);
    float ab[2]={1,0};
    check(cuMemcpyHtoD(scalar.p,ab,8));
    bind(gemm,64,down.p);bind(gemm,72,norm.p);
    bind(gemm,80,out.p);bind(gemm,88,out.p);bind(gemm,392,scratch.p);
    map_operand(gemm,128,down.p);map_operand(gemm,192,norm.p);
    std::ifstream in(argv[2],std::ios::binary);
    std::ofstream output(argv[3],std::ios::binary);
    in.seekg(8192*4);
    std::vector<char> buf(width);
    while(in.peek()!=EOF){
        for(int r=0;r<n;r+=128){
            in.seekg(128*2048*2+128*8192*2,std::ios::cur);
            require(bool(in.read(buf.data()+r*8192*2,128*8192*2)),"short norm");
        }
        check(cuMemcpyHtoD(norm.p,buf.data(),width));
        stages[0].run(gemm);
        stages[1].run(reduce,scratch.p,out.p,scratch.p,out.p,scalar.p,scalar.p+4,
            0ull,0ull,0ull,0ull,0ull,0ull,0ull,0ull,0ull,0ull,0ull,0ull,0ull,0ull,0ull);
        stages[2].run(out.p,act.p,n*256,272ull);
        stages[3].run(act.p,up.p,norm.p,mixed.p,n,0ull,0ull);
        for(int r=0;r<n;r+=128){
            auto save=[&](CUdeviceptr p,unsigned cols){
                check(cuMemcpyDtoH(buf.data(),p+2*r*cols,128*2*cols));
                output.write(buf.data(),128*2*cols);
            };
            save(out.p,272);save(act.p,256);save(mixed.p,2048);
        }
    }
    return !output.flush();
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
