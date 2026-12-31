// Offline only. Rebind all arguments to private allocations for the pinned GB206 core.
#include "first-mix/launch.hpp"
#include "guard.hpp"
#include <algorithm>
#include <cmath>
using Words=std::vector<uint16_t>;
struct Tensor { CUdeviceptr p; uint64_t size; };
static_assert(sizeof(Tensor)==16);
struct Weights {
    Memory up{128<<20},down{64<<20},us{16<<20},ds{8<<20},ug{512},dg{512};
    void read(Path core,int part,unsigned l) {
        auto layer=core/("weights/layer-00"+std::to_string(l)+".safetensors");
        const unsigned base=l%4==3 ? 30361600 : 35796992;
        ug.read(layer,base+part*512,512);
        dg.read(layer,base+1024+part*512,512);
        muxrt::SafeTensorFile file(core/"weights/extents-tiered_moe-seg-0.safetensors",4096);
        auto t=file.entries.at("flare.payload");
        constexpr unsigned stride=1769472;
        require(t.bytes==uint64_t(stride)*256*9,"segment");
        std::ifstream f(core/"weights/extents-tiered_moe-seg-0.safetensors",std::ios::binary);
        f.seekg(file.offset+t.begin+(2*l+part)*128*stride);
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
    const bool guards=argc==5 && std::string(argv[4])=="--guard-scales";
    if(argc!=4 && !guards)return 2;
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
    for(unsigned l=0;l<9;l++) for(unsigned n:{128u,256u,512u,1u}) {
        if(!guards && (n==512 || n==1))continue;
        Kernel prefix,scatter,fused,sum;
        unsigned arms=0,function=0;
        unsigned idx=n==1?48:n==512?69:n==128?67:68;
        graph_summary(mf.c_str(),(rank/"graphs.safetensors").c_str(),true,true,
            [&](const std::string& name,unsigned i,View symbol,View call){
                if(name!=(n==1?"decode1":"prefill"+std::to_string(n)+"-no-mtp"))return;
                if((n==1 || n==512) && (i<idx || i>idx+1))return;
                if(symbol.find("demand_and_remap_kernel")!=View::npos && arms<18) {
                    auto args=fields(call,5);
                    require(symbol.find("demand_and_remap_kernel")!=View::npos && args.size()==55,"remap ABI");
                    auto scalar=[&](int k){
                        auto data=one(args[k],1);
                        require(data.size()==4,"scalar ABI");
                        int value;std::memcpy(&value,data.data(),4);return value;
                    };
                    require(scalar(40)==int(arms/2) && scalar(41)==256 && scalar(42)==int(n) && scalar(43)==8 && scalar(44)==128 &&
                            scalar(45)==(arms%2?128:0) && scalar(46)==(arms%2?256:128) && scalar(54)==0,"remap policy");
                    ++arms;
                }
                if((n!=1 && i<66) || i>idx+1)return;
                if(i==idx)function=number(call,1);
                auto expected=i==idx?"W4A16FusedMoeKernel":i==idx+1?"W4A16TopKSumKernel":
                    i==67?"_pack_topk_routes_sort_kernel":n==128?
                    "_pack_topk_routes_sorted_kernel":"_pack_topk_routes_small_prefix_kernel";
                require(symbol.find(expected)!=View::npos,"kernel identity");
                (i==idx?fused:i==idx+1?sum:i==66?prefix:scatter).init(body,payload,symbol,call);
            });
        require(((n==1 || n==512) || (arms==18 && prefix.fn && (n==128||scatter.fn))) && fused.fn && sum.fn,"missing kernel");
        int resident=0;
        check(cuOccupancyMaxActiveBlocksPerMultiprocessor(&resident,fused.fn,fused.block[0],fused.shared));
        require(resident>0 && sm>0 && fused.grid[0]<=unsigned(resident*sm) && fused.grid[1]==1 && fused.grid[2]==1,"grid barrier capacity");
        unsigned count=n*8,cap=n==512?10112:n==128?2944:6016,blocks=n==512?211:n==128?184:188;
        Memory ids(count*4),pack(1<<17),x(n*4096),coeff(count*4),fc(count*4096),act(count*1024),
               tmp1(32<<20),tmp2(32<<20),locks(4<<20),aux(16<<20),out(n*8192);
        auto p=pack.p,experts=p+cap*4,total=experts+blocks*4,offsets=total+16,extra=offsets+528;
        Words tokens(n*2048);
        std::vector<float> weights(count);
        std::vector<unsigned char> original(count);
        // Exercise the remaining fused modules on the same frozen rows.
        // A 512-row batch repeats the 256 rows. Decode uses one row.
        unsigned span=n==1?128:std::min(n,256u);
        auto start=(span==128 ? 0 : 39*128)+l*span;
        routes.seekg(start*8);
        input.seekg(start*(4096+8*4));
        unsigned take=std::min(n,span);
        require(bool(routes.read(reinterpret_cast<char*>(original.data()),take*8)),"routes");
        require(bool(input.read(reinterpret_cast<char*>(tokens.data()),take*4096)),"activations");
        input.seekg(start*(4096+8*4)+span*4096);
        require(bool(input.read(reinterpret_cast<char*>(weights.data()),take*8*4)),"coefficients");
        if(n==512) {
            auto repeat=[](auto& v){std::copy_n(v.begin(),v.size()/2,v.begin()+v.size()/2);};
            repeat(original);repeat(tokens);repeat(weights);
        }
        check(cuMemcpyHtoD(x.p,tokens.data(),n*4096));
        for(int part:{0,1}){
            w.read(core,part,l);
            auto active=weights;
            std::vector<int> mapped(count);
            for(unsigned i=0;i<count;i++){
                mapped[i]=original[i]/128==part?original[i]%128:-1;
                if(mapped[i]<0)active[i]=0;
            }
            // Map active experts to a dense prefix in ascending ID order.
            int slots[128]={};
            for (int id:mapped) if (id>=0) slots[id]=1;
            unsigned next=0;
            for (unsigned src=0;src<128;src++) if (slots[src]) {
                auto move=[&](Memory& buf,size_t bytes) {
                    if (src!=next)
                        check(cuMemcpyDtoD(buf.p+next*bytes,buf.p+src*bytes,bytes));
                };
                move(w.up,1<<20); move(w.down,1<<19);
                move(w.us,1<<17); move(w.ds,1<<16);
                move(w.ug,4); move(w.dg,4);
                slots[src]=next++;
            }
            require(next>0 && next<=128,"active slots");
            for (int& id:mapped) id=id<0 ? 0 : slots[id];
            check(cuMemcpyHtoD(ids.p,mapped.data(),count*4));
            check(cuMemcpyHtoD(coeff.p,active.data(),count*4));
            Tensor a{x.p,n*2048},u{w.up.p,1<<25},v{w.down.p,1<<24},
                su{w.us.p,1<<22},sv{w.ds.p,1<<21},gu{w.ug.p,128},gv{w.dg.p,128},
                c{coeff.p,count},rot{aux.p,n*12288},side{aux.p,1<<18},map{p,1},lut{w.us.p,4096};
            auto evaluate=[&](){
                check(cuMemsetD8(fc.p,0,count*4096));
                check(cuMemsetD8(act.p,0,count*1024));
                check(cuMemsetD8(tmp1.p,0,32<<20));
                check(cuMemsetD8(tmp2.p,0,32<<20));
                check(cuMemsetD8(locks.p,0,4<<20));
                check(cuMemsetD8(out.p,0,n*8192));
                fused.run(a,a,a,u,v,fc.p,act.p,fc.p,su,sv,gu,gv,p,experts,total,gu.p,0,c,
                          tmp1.p,tmp2.p,locks.p,rot,side,side,map,lut,lut,128,0,n);
                sum.run(Tensor{fc.p,count*2048},Tensor{out.p,n*2048},Tensor{fc.p,count},
                        Tensor{ids.p,count},Tensor{fc.p,1},Tensor{fc.p,1<<18},128,0,n);
                Words jobs(count*2048),values(n*2048);
                check(cuMemcpyDtoH(values.data(),out.p,n*4096));
                check(cuMemcpyDtoH(jobs.data(),fc.p,count*4096));
                for(unsigned i=0;i<count;i++) {
                    if(active[i]!=0)continue;
                    for(unsigned j=0;j<2048;j++) require(!(jobs[i*2048+j]&32767),"nonzero masked job");
                }
                return std::make_pair(std::move(jobs),std::move(values));
            };
            const unsigned tile=cap/blocks;
            std::vector<int> layout,owner;
            auto repack=[&](){
                check(cuMemsetD8(p,0,1<<17));
                if(n==128)prefix.run(ids.p,ids.p,p,experts,total,offsets,extra,count,cap,blocks,0ull,0ull);
                else {
                    prefix.run(ids.p,ids.p,p,experts,total,offsets,extra,count,count,cap,blocks,0ull,0ull);
                    scatter.run(ids.p,ids.p,p,offsets,count,0ull,0ull);
                }
                unsigned used;
                check(cuMemcpyDtoH(&used,total,4));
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
                if(!owner.empty()) require(owner==owners,"owner change");
                owner=owners;
                return std::make_pair(slots,positions);
            };
            if(n==1) {
                check(cuMemcpyDtoD(p,ids.p,count*4));
            } else if(n==512) {
                constexpr unsigned width=48;
                std::vector<unsigned> jobs,owners;
                for(unsigned slot=0;slot<next;slot++){
                    for(unsigned i=0;i<count;i++)if(unsigned(mapped[i])==slot)jobs.push_back(i);
                    while(jobs.size()%width)jobs.push_back(count);
                    owners.resize(jobs.size()/width,slot);
                }
                unsigned used=jobs.size();
                require(used<=cap && owners.size()<=blocks,"512 packing");
                check(cuMemcpyHtoD(p,jobs.data(),used*4));
                check(cuMemcpyHtoD(experts,owners.data(),owners.size()*4));
                check(cuMemcpyHtoD(total,&used,4));
            }
            auto initial=(n==1 || n==512)?std::pair<std::vector<int>,std::vector<int>>{}:repack();
            auto ref=evaluate();
            if(guards) {
                GuardedScale up,down;
                // Reconstruct the four adjacent staging vectors, including
                // the unit inputs from the deployment (not the checkpoint).
                Memory stage(2048);
                auto layer=core/("weights/layer-00"+std::to_string(l)+".safetensors");
                unsigned offset=(l%4==3?30361600:35796992)+part*512;
                for(unsigned i:{0u,1u}) {
                    Memory input_gain(512);
                    input_gain.read(layer,offset-2048+i*1024,512);
                    float gains[128];
                    check(cuMemcpyDtoH(gains,input_gain.p,512));
                    for(float gain:gains) require(gain==1.f,"deployment input scale");
                    check(cuMemcpyDtoD(stage.p+i*1024,input_gain.p,512));
                    check(cuMemcpyDtoD(stage.p+i*1024+512,i?w.dg.p:w.ug.p,512));
                }
                gu.p=stage.p+512;
                gv.p=stage.p+1536;
                require(ref==evaluate(),"adjacent staging changed output");
                for(unsigned j=0;j<count;++j)if(active[j]!=0) {
                    auto start=ref.first.begin()+j*2048;
                    require(std::any_of(start,start+2048,[](auto x){return x&32767;}),"empty active job");
                }
                for(unsigned j=0;j<ref.second.size();++j) {
                    float sum=0;
                    for(unsigned k=0;k<8;++k) {
                        uint32_t raw=uint32_t(ref.first[(j/2048*8+k)*2048+j%2048])<<16;
                        float term;
                        std::memcpy(&term,&raw,4);
                        require(std::isfinite(term),"nonfinite job");
                        sum+=term;
                    }
                    uint32_t raw;
                    std::memcpy(&raw,&sum,4);
                    unsigned expected=(raw+32767+((raw>>16)&1))>>16;
                    require(expected==ref.second[j] || !((expected|ref.second[j])&32767),"sum mismatch");
                }
                require(std::any_of(ref.second.begin(),ref.second.end(),
                    [](auto x){return x&32767;}),"empty reference sum");
                for(bool end:{false,true}) {
                    gu.p=up.place(w.ug.p,end);
                    gv.p=down.place(w.dg.p,end);
                    require(ref==evaluate(),"guarded projection changed");
                }
                std::cout<<l<<" "<<n<<" "<<part<<" "<<function<<" "<<next<<" "
                         <<ref.first.size()<<" "<<ref.second.size()<<std::endl;
                continue;
            }
            auto delta=[&](const auto& base,const auto& actual,const auto& moved){
                unsigned jobs=0,sums=0;
                for(unsigned j=0;j<base.first.size();j++) if(base.first[j]!=actual.first[j]){
                    require(moved(j/2048),"unmoved job changed");
                    jobs++;
                }
                for(unsigned j=0;j<base.second.size();j++) {
                    auto a=base.second[j],b=actual.second[j];
                    sums+=a!=b && ((a|b)&32767);
                }
                return std::make_pair(jobs,sums);
            };
            auto launch=[&](const std::vector<int>& order){
                check(cuMemcpyHtoD(p,order.data(),order.size()*4));
                return evaluate();
            };
            auto sorted=[&](std::vector<int> order){
                for(size_t b=0,end;b<owner.size();b=end){
                    end=b+1;
                    while(end<owner.size() && owner[end]==owner[b])++end;
                    std::sort(order.begin()+b*tile,order.begin()+end*tile);
                }
                return order;
            };
            for(int rep=0;rep<16;rep++) require(ref==evaluate(),"fixed output drift");
            auto canonical=sorted(initial.first);
            auto stable=launch(canonical);
            unsigned orders=0,cross=0,changed=0,changed_sum=0,swaps=0,swap_sum=0;
            unsigned job_changes=0,word_changes=0;
            for(int rep=0;rep<16;rep++){
                auto packed=repack();
                orders+=packed.first!=initial.first;
                auto shifted=[&](unsigned j){return initial.second[j]/tile!=packed.second[j]/tile;};
                for(unsigned j=0;j<count;j++) cross+=shifted(j);
                auto actual=evaluate();
                auto d=delta(ref,actual,shifted);
                changed+=d.first!=0;
                changed_sum+=d.second!=0;
                job_changes+=d.first;
                word_changes+=d.second;
                auto ordered=sorted(packed.first);
                require(ordered==canonical && launch(ordered)==stable,"sorted output drift");
                if(!d.first)continue;
                // Move the first changed job to its observed alternate position.
                // Everything else stays in the initial order except its partner.
                auto first=std::mismatch(ref.first.begin(),ref.first.end(),actual.first.begin());
                unsigned job=(first.first-ref.first.begin())/2048;
                unsigned a=initial.second[job],b=packed.second[job],other=initial.first[b];
                require(other<count && mapped[job]==mapped[other] && a/tile!=b/tile,"bad swap");
                layout=initial.first;
                std::swap(layout[a],layout[b]);
                auto alt=launch(layout);
                require(alt==launch(layout),"swap drift");
                auto diff=delta(ref,alt,[&](unsigned j){return j==job || j==other;});
                require(diff.first && std::equal(alt.first.begin()+2048*job,alt.first.begin()+2048*(job+1),
                        actual.first.begin()+2048*job),"job not reproduced");
                ++swaps;
                swap_sum+=diff.second!=0;
                std::swap(layout[a],layout[b]);
                require(ref==launch(layout),"restore drift");
                // Same expert, same job, different position in its original tile.
                unsigned neighbor=a^1u;
                if(unsigned(layout[neighbor])==count) {
                    require(a%tile!=0,"singleton control");
                    neighbor=a-1;
                }
                require(a/tile==neighbor/tile && unsigned(layout[neighbor])<count,"bad control");
                std::swap(layout[a],layout[neighbor]);
                require(ref==launch(layout),"within tile change");
            }
            std::cout<<l<<" "<<n<<" "<<part<<" "<<orders<<" "<<cross<<" "
                     <<changed<<" "<<changed_sum<<" "<<job_changes<<" "<<word_changes<<" "
                     <<swaps<<" "<<swap_sum<<std::endl;
        }
    }
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
