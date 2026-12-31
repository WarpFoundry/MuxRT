// Offline only. Rebind all arguments to private allocations for the pinned GB206 core.
#include "first-mix/launch.hpp"
#include <algorithm>
#include <cmath>
using Words=std::vector<uint16_t>;
struct Tensor { CUdeviceptr p; uint64_t size; };
static_assert(sizeof(Tensor)==16);
struct Weights {
    Memory up{128<<20},down{64<<20},us{16<<20},ds{8<<20},ug{512},dg{512};
    void read(Path core,int part) {
        auto layer=core/"weights/layer-000.safetensors";
        ug.read(layer,35796992+part*512,512);
        dg.read(layer,35798016+part*512,512);
        muxrt::SafeTensorFile file(core/"weights/extents-tiered_moe-seg-0.safetensors",4096);
        auto t=file.entries.at("flare.payload");
        constexpr unsigned stride=1769472;
        require(t.bytes==uint64_t(stride)*256*9,"segment");
        std::ifstream f(core/"weights/extents-tiered_moe-seg-0.safetensors",std::ios::binary);
        f.seekg(file.offset+t.begin+part*128*stride);
        std::vector<char> bytes(stride);
        for(int i=0;i<128;i++){
            require(bool(f.read(bytes.data(),stride)),"expert");
            size_t offset=0;
            auto copy=[&](Memory& dest,unsigned len){
                check(cuMemcpyHtoD(dest.p+i*len,bytes.data()+offset,len));
                offset+=len;
            };
            copy(up,1<<20);copy(down,1<<19);copy(us,1<<17);copy(ds,1<<16);
            require(offset==stride,"extent");
        }
    }
};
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
    int sm=0;
    check(cuDeviceGetAttribute(&sm,CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,0));
    std::ifstream input(argv[2],std::ios::binary),routes(argv[3],std::ios::binary);
    Weights w;
    for(unsigned n:{128u,256u}) {
        Kernel prefix,scatter,fused,sum;
        unsigned idx=n==128?67:68;
        graph_summary(mf.c_str(),(rank/"graphs.safetensors").c_str(),true,true,
            [&](const std::string& name,unsigned i,View symbol,View call){
                if(name!="prefill"+std::to_string(n)+"-no-mtp" || i<66 || i>idx+1)return;
                auto expected=i==idx?"W4A16FusedMoeKernel":i==idx+1?"W4A16TopKSumKernel":
                    i==67?"_pack_topk_routes_sort_kernel":n==128?
                    "_pack_topk_routes_sorted_kernel":"_pack_topk_routes_small_prefix_kernel";
                require(symbol.find(expected)!=View::npos,"kernel identity");
                (i==idx?fused:i==idx+1?sum:i==66?prefix:scatter).init(body,payload,symbol,call);
            });
        require(prefix.fn && (n==128||scatter.fn) && fused.fn && sum.fn,"missing kernel");
        int resident=0;
        check(cuOccupancyMaxActiveBlocksPerMultiprocessor(&resident,fused.fn,fused.block[0],fused.shared));
        require(fused.grid[0]<=resident*sm && fused.grid[1]==1 && fused.grid[2]==1,"grid barrier capacity");
        unsigned count=n*8,cap=n==128?2944:6016,blocks=n==128?184:188;
        Memory ids(count*4),pack(1<<17),x(n*4096),coeff(count*4),fc(count*4096),act(count*1024),
               tmp1(32<<20),tmp2(32<<20),locks(4<<20),aux(16<<20),out(n*8192);
        auto p=pack.p,experts=p+cap*4,total=experts+blocks*4,offsets=total+16,extra=offsets+528;
        Words tokens(n*2048);
        std::vector<float> weights(count);
        std::vector<unsigned char> original(count);
        routes.seekg(n==128?0:39*128*8);
        require(bool(routes.read(reinterpret_cast<char*>(original.data()),count)),"routes");
        require(bool(input.read(reinterpret_cast<char*>(tokens.data()),n*4096)),"activations");
        require(bool(input.read(reinterpret_cast<char*>(weights.data()),count*4)),"coefficients");
        check(cuMemcpyHtoD(x.p,tokens.data(),n*4096));
        for(int part:{0,1}){
            w.read(core,part);
            auto active=weights;
            std::vector<int> mapped(count);
            for(unsigned i=0;i<count;i++){
                mapped[i]=original[i]/128==part?original[i]%128:-1;
                if(mapped[i]<0)active[i]=0;
            }
            check(cuMemcpyHtoD(ids.p,mapped.data(),count*4));
            check(cuMemcpyHtoD(coeff.p,active.data(),count*4));
            Tensor a{x.p,n*2048},u{w.up.p,1<<25},v{w.down.p,1<<24},
                su{w.us.p,1<<22},sv{w.ds.p,1<<21},gu{w.ug.p,128},gv{w.dg.p,128},
                c{coeff.p,count},rot{aux.p,n*12288},side{aux.p,1<<18},map{p,1},lut{w.us.p,4096};
            auto run=[&]{
                check(cuMemsetD8(fc.p,0,count*4096));
                check(cuMemsetD8(act.p,0,count*1024));
                check(cuMemsetD8(tmp1.p,0,32<<20));
                check(cuMemsetD8(tmp2.p,0,32<<20));
                check(cuMemsetD8(locks.p,0,4<<20));
                check(cuMemsetD8(out.p,0,n*8192));
                fused.run(a,a,a,u,v,fc.p,act.p,fc.p,su,sv,gu,gv,p,experts,total,w.ug.p,0,c,
                          tmp1.p,tmp2.p,locks.p,rot,side,side,map,lut,lut,128,0,n);
                sum.run(Tensor{fc.p,count*2048},Tensor{out.p,n*2048},Tensor{fc.p,count},
                        Tensor{ids.p,count},Tensor{fc.p,1},Tensor{fc.p,1<<18},128,0,n);
            };
            Words reference,reference_sum;
            std::vector<int> reference_pack;
            for(int mode:{0,1}){
                uint64_t moved=0,changed=0,changed_sum=0,moved_changed=0,same_changed=0;
                unsigned different=0;
                for(int rep=0;rep<16;++rep){
                    if(mode || rep==0){
                        check(cuMemsetD8(p,0,1<<17));
                        if(n==128)prefix.run(ids.p,ids.p,p,experts,total,offsets,extra,count,cap,blocks,0ull,0ull);
                        else {
                            prefix.run(ids.p,ids.p,p,experts,total,offsets,extra,count,count,cap,blocks,0ull,0ull);
                            scatter.run(ids.p,ids.p,p,offsets,count,0ull,0ull);
                        }
                    }
                    unsigned used;
                    check(cuMemcpyDtoH(&used,total,4));
                    unsigned tile=cap/blocks;
                    require(used<=cap && used%tile==0,"padding");
                    std::vector<int> slots(used),owners(used/tile),positions(count,-1);
                    check(cuMemcpyDtoH(slots.data(),p,used*4));
                    check(cuMemcpyDtoH(owners.data(),experts,owners.size()*4));
                    for(unsigned j=0;j<used;j++){
                        unsigned id=slots[j];
                        if(id==count)continue;
                        require(id<count && mapped[id]>=0 && owners[j/tile]==mapped[id] && positions[id]==-1,"pack");
                        positions[id]=j;
                    }
                    for(unsigned j=0;j<count;j++)
                        require((mapped[j]>=0)==(positions[j]>=0),"missing route");
                    run();
                    Words values(n*2048),jobs(count*2048);
                    check(cuMemcpyDtoH(values.data(),out.p,n*4096));
                    check(cuMemcpyDtoH(jobs.data(),fc.p,count*4096));
                    if(!mode && !rep){
                        reference_pack=positions;
                        reference=jobs;
                        reference_sum=values;
                        double peak=0;unsigned errors=0;
                        for(unsigned j=0;j<values.size();j++){
                            float sum=0;
                            for(unsigned k=0;k<8;k++){
                                unsigned r=(j/2048)*8+k;
                                if(mapped[r]<0)continue;
                                uint32_t raw=uint32_t(jobs[r*2048+j%2048])<<16;
                                float term;std::memcpy(&term,&raw,4);
                                require(std::isfinite(term),"nonfinite route");
                                sum+=term;
                            }
                            peak=std::max(peak,double(std::abs(sum)));
                            uint32_t raw;std::memcpy(&raw,&sum,4);
                            unsigned expected=(raw+32767+((raw>>16)&1))>>16;
                            if(expected!=values[j] && (expected&32767 || values[j]&32767))++errors;
                        }
                        std::cerr<<n<<" "<<part<<" sum-errors "<<errors<<" peak "<<peak<<"\n";
                        require(peak>0 && !errors,"sum oracle");
                        continue;
                    }
                    different+=positions!=reference_pack;
                    for(unsigned i=0;i<count;i++) if(mapped[i]>=0){
                        bool shift=positions[i]!=reference_pack[i];
                        moved+=shift;
                        unsigned diff=0;
                        for(unsigned k=0;k<2048;k++) diff+=jobs[i*2048+k]!=reference[i*2048+k];
                        changed+=diff;
                        if(shift)moved_changed+=diff;else same_changed+=diff;
                    }
                    for(unsigned i=0;i<values.size();i++) changed_sum+=values[i]!=reference_sum[i];
                }
                std::cout<<n<<" "<<part<<" "<<mode<<" "<<different<<" "<<moved<<" "<<changed<<" "
                         <<changed_sum<<" "<<moved_changed<<" "<<same_changed<<"\n";
            }
        }
    }
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
