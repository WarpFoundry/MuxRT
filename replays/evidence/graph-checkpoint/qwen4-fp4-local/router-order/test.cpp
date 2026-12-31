#include "first-mix/launch.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>
using Word=uint16_t;
using Words=std::vector<Word>;
struct Gemm { unsigned char bytes[640]{}; };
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
template<class T>std::vector<T> read(std::ifstream& f,size_t size) {
    std::vector<T> v(size);
    require(bool(f.read(reinterpret_cast<char*>(v.data()),size*sizeof(T))),"short capture");
    return v;
}
Word round_bf(float x){
    uint32_t raw;
    std::memcpy(&raw,&x,4);
    return (raw+32767+((raw>>16)&1))>>16;
}
float value(Word x){
    uint32_t raw=uint32_t(x)<<16;
    float f;
    std::memcpy(&f,&raw,4);
    return f;
}
int main(int argc,char** argv) try {
    if(argc!=4)return 2;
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
    std::ifstream input(argv[2],std::ios::binary),coeff(argv[3],std::ios::binary);
    auto weights=read<Word>(input,257*2048);
    Memory w(272*4096),x(256*4096),out(256*272*4),ids(256*8*8),prob(256*8*8),scratch(256*272*4),valid(4096);
    w.read(core/"weights/layer-000.safetensors",35799040,272*4096);
    Words packed(272*2048);
    check(cuMemcpyDtoH(packed.data(),w.p,packed.size()*2));
    require(std::equal(weights.begin(),weights.end(),packed.begin()),"router weights");
    Kernel project[2],route[2];
    Gemm op[2];
    graph_summary(mf.c_str(),(rank/"graphs.safetensors").c_str(),true,true,
        [&](const std::string& name,unsigned i,View symbol,View call){
            if((name!="prefill128-no-mtp" && name!="prefill256-no-mtp") || (i!=60&&i!=61))return;
            unsigned j=name=="prefill256-no-mtp";
            auto args=fields(call,5);
            if(i==60){
                auto a=one(args.at(0),1);
                require(args.size()==1 && a.size()==640 && symbol.find("_bz_TNNN")!=View::npos,"router layout");
                auto& gemm=op[j];
                std::memcpy(gemm.bytes,a.data(),640);
                bind(gemm,64,w.p);bind(gemm,72,x.p);bind(gemm,80,out.p);bind(gemm,88,out.p);
                map_operand(gemm,128,w.p);map_operand(gemm,192,x.p);
                project[j].init(body,payload,symbol,call);
            }else{
                require(args.size()==19 && symbol=="_route_topk_triton_kernel","top k");
                route[j].init(body,payload,symbol,call);
            }
        });
    for(unsigned j:{0,1})require(project[j].fn && route[j].fn,"missing kernel");
    for(unsigned sample=0;sample<16;sample++){
        unsigned n=read<unsigned>(input,1)[0];
        require(n>=128 && n<=512,"rows");
        auto tokens=read<Word>(input,n*2048);
        auto scores=read<float>(input,n*257);
        auto keys=read<unsigned>(coeff,n*9);
        auto weights8=read<float>(coeff,n*8);
        unsigned j=n>=256,rows=j?256:128;
        check(cuMemcpyHtoD(x.p,tokens.data(),rows*4096));
        check(cuMemcpyHtoD(valid.p,&rows,4));
        project[j].run(op[j]);
        Words actual(rows*272),native(rows*272);
        check(cuMemcpyDtoH(actual.data(),out.p,actual.size()*2));
        for(unsigned r=0;r<rows;r++)for(unsigned c=0;c<257;c++)
            native[r*272+c]=round_bf(scores[c<256?r*256+c:n*256+r]);
        std::vector<unsigned> baseline;
        for(unsigned mode:{0,1}){
            auto& y=mode?actual:native;
            check(cuMemcpyHtoD(out.p,y.data(),y.size()*2));
            route[j].run(out.p,scratch.p,ids.p,prob.p,0ull,0ull,0ull,272ull,8ull,8ull,8ull,
                         0ull,0ull,0ull,1.f,256ull,valid.p,0ull,0ull);
            std::vector<unsigned> labels(rows*8);
            std::vector<float> probs(rows*8);
            check(cuMemcpyDtoH(labels.data(),ids.p,rows*32));
            check(cuMemcpyDtoH(probs.data(),prob.p,rows*32));
            if(!mode)baseline=labels;
            unsigned shifted=0,cut=0;
            unsigned diff=0,ranked=0,missing=0,down=0,up=0,raw=0,bf=0,gate=0;
            std::set<unsigned> native_set,flare_set;
            for(unsigned r=0;r<rows;++r){
                std::vector<unsigned> order(256);
                std::iota(order.begin(),order.end(),0);
                auto score=[&](unsigned id){return value(y[272*r+id]);};
                for(unsigned c=0;c<256;c++){
                    require(std::isfinite(score(c)),"nonfinite");
                    diff+=y[272*r+c]!=native[272*r+c];
                }
                gate+=y[272*r+256]!=native[272*r+256];
                auto selected=[&](unsigned k){return 65535-(keys[9*r+k]&65535);};
                for(bool high:{false,true}){
                    std::partial_sort(order.begin(),order.begin()+9,order.end(),[&](unsigned a,unsigned b){
                        return score(a)==score(b)?(high?a>b:a<b):score(a)>score(b);
                    });
                    for(unsigned k=0;k<8;++k){
                        unsigned index=8*r+k,id=labels[index];
                        require(id<256 && std::isfinite(probs[index]) && probs[index]>0,"top k");
                        require(score(id)==score(order[k]),"rank value");
                        if(!mode&&!high)require(selected(k)==order[k],"native tie");
                        if(high && !k)cut+=score(order[7])==score(order[8]);
                        (high?down:up)+=id!=order[k];
                    }
                }
                float total=0,terms[8];
                for(unsigned k=0;k<8;++k){
                    unsigned u=8*r+k;
                    terms[k]=std::exp(score(labels[u])-score(labels[8*r]));
                    total+=terms[k];
                    native_set.insert(selected(k));flare_set.insert(labels[u]);
                    ranked+=selected(k)!=labels[u];
                    shifted+=labels[u]!=baseline[u];
                    bool found=false;
                    for(unsigned t=0;t<8;t++)found|=selected(t)==labels[u];
                    missing+=!found;
                    bf+=value(round_bf(probs[u]))!=weights8[u];
                    raw+=probs[u]!=weights8[u];
                }
                for(unsigned k=0;k<8;k++)require(std::abs(probs[8*r+k]-terms[k]/total)<1e-5f,"softmax");
            }
            std::cout<<sample<<" "<<mode<<" "<<rows<<" "<<native_set.size()<<" "<<flare_set.size()
                     <<" "<<diff<<" "<<gate<<" "<<ranked<<" "<<missing<<" "<<up<<" "<<down<<" "<<bf<<" "<<raw<<" "<<shifted<<" "<<cut<<"\n";
        }
    }
    require(input.peek()==EOF && coeff.peek()==EOF,"extra records");
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
