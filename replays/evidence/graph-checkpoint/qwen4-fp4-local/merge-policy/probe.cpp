#include "first-mix/launch.hpp"
#include <cmath>
#include <random>

// Standalone synthetic BF16 inputs, unrelated to evaluation labels.
static uint16_t bits(float x) {
    uint32_t u;
    std::memcpy(&u,&x,4);
    return (u+32767+((u>>16)&1))>>16;
}
static float value(uint16_t b) {
    uint32_t u=uint32_t(b)<<16;
    float f;
    std::memcpy(&f,&u,4);
    return f;
}
static float bf(float x) { return value(bits(x)); }
static float sigmoid(float x) { return 1.f/(1.f+std::exp(-x)); }

int main(int argc,char** argv) try {
    if(argc!=3)return 2;
    std::ofstream output(argv[2],std::ios::binary);
    output.exceptions(std::ios::failbit|std::ios::badbit);
    Path core=argv[1],rank=core/"deployments/gb206-tp1-pool/rank-0";
    auto mf=core/"model.safetensors";
    auto data=load(mf.c_str(),"flare.manifest",544672);
    auto payload=load((rank/"kernels.safetensors").c_str(),"flare.payload",2723248);
    auto globals=load((rank/"initial-state-globals.safetensors").c_str(),"flare.payload",488484);
    View body;
    for(auto r:fields(data,7))if(one(one(r,3),2)=="gb206-tp1-pool")body=one(r,3);
    check(cuInit(0));
    CUcontext ctx;
    check(cuDevicePrimaryCtxRetain(&ctx,0));
    check(cuCtxSetCurrent(ctx));
    for(unsigned n:{128u,256u,512u}) {
        Kernel kernel;
        unsigned calls=0;
        graph_summary(mf.c_str(),(rank/"graphs.safetensors").c_str(),true,true,
            [&](const std::string& name,unsigned,View symbol,View call){
                if(name!="prefill"+std::to_string(n)+"-no-mtp" || symbol!="_combine_norm_512")return;
                auto args=fields(call,5);
                require(args.size()==12 && number(call,1)==85,"unexpected kernel");
                for(unsigned i=0;i<12;i++){
                    auto raw=one(args[i],1);
                    require(raw.size()==((i==8 || i==9)?4:8),"argument width");
                    if(i==8 || i==9) {
                        unsigned stride;
                        std::memcpy(&stride,raw.data(),4);
                        require(stride==272,"projection stride");
                    }
                }
                if(!calls++)kernel.init(body,payload,symbol,call,globals);
            });
        require(calls==38 && kernel.grid[0]==4*n,"graph coverage");
        std::mt19937 random(1234);
        auto fill=[&](Memory& dst,size_t size){
            std::vector<uint16_t> data(size);
            for(auto& b:data)b=bits((int(random()%65536)-32768)/8192.f);
            check(cuMemcpyHtoD(dst.p,data.data(),size*2));
            return data;
        };
        Memory state(n*16384),block(n*4096),shared(n*4096),gate(n*544),inject(n*544),
               gain(8192*4),combined(n*16384),norm(n*16384);
        auto x=fill(state,n*8192),r=fill(block,n*2048),s=fill(shared,n*2048),
             g=fill(gate,n*272),w=fill(inject,n*272);
        kernel.run(state.p,block.p,shared.p,gate.p,inject.p,gain.p,combined.p,norm.p,272,272,0ull,0ull);
        std::vector<uint16_t> actual(x.size());
        check(cuMemcpyDtoH(actual.data(),combined.p,x.size()*2));
        for(auto p:{&x,&r,&s,&g,&w,&actual})
            output.write(reinterpret_cast<const char*>(p->data()),p->size()*2);
        size_t errors[4]={};
        for(unsigned row=0;row<n;++row)for(unsigned group=0;group<4;++group){
            float a=sigmoid(value(g[row*272]));
            float b=2*sigmoid(value(w[row*272+group])/4);
            for(unsigned j=0;j<2048;++j) {
                size_t i=row*2048+j,k=(row*4+group)*2048+j;
                float old=bf(std::fma(a,value(s[i]),value(r[i])));
                float next=bf(value(r[i])+bf(bf(a)*value(s[i])));
                for(int mode=0;mode<4;++mode){
                    float update=(mode&1)?next:old;
                    float y=(mode&2)?std::fma(b,update,value(x[k])):value(x[k])+bf(bf(b)*update);
                    errors[mode]+=bits(y)!=actual[k];
                }
            }
        }
        std::cout<<n<<" "<<calls<<" "<<x.size();
        for(auto count:errors)std::cout<<" "<<count;
        std::cout<<std::endl;
    }
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
