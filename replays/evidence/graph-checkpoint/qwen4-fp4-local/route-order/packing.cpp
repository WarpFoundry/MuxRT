#include "first-mix/launch.hpp"
#include <algorithm>
int main(int argc,char** argv) try {
    if(argc!=4) return 2;
    std::ofstream order(argv[3],std::ios::binary);
    Path core=argv[1],rank=core/"deployments/gb206-tp1-pool/rank-0";
    auto mf=core/"model.safetensors";
    auto data=load(mf.c_str(),"flare.manifest",544672);
    auto payload=load((rank/"kernels.safetensors").c_str(),"flare.payload",2723248);
    View body;
    for(auto r:fields(data,7)) if(one(one(r,3),2)=="gb206-tp1-pool") body=one(r,3);
    check(cuInit(0));
    CUcontext ctx;
    check(cuDevicePrimaryCtxRetain(&ctx,0));
    check(cuCtxSetCurrent(ctx));
    std::ifstream input(argv[2],std::ios::binary);
    require(bool(input),"route input");
    for(int n:{128,256}) {
        Kernel prefix,scatter;
        graph_summary(mf.c_str(),(rank/"graphs.safetensors").c_str(),true,true,
            [&](const std::string& name,unsigned i,View symbol,View call){
                if(name!="prefill"+std::to_string(n)+"-no-mtp" || i<66 || i>(n==128?66:67))return;
                auto expected=i==67?"_pack_topk_routes_sort_kernel":n==128?
                    "_pack_topk_routes_sorted_kernel":"_pack_topk_routes_small_prefix_kernel";
                require(symbol==expected,"kernel identity");
                (i==66?prefix:scatter).init(body,payload,symbol,call);
            });
        require(prefix.fn && (n==128 || scatter.fn),"missing kernel");
        Memory ids(1<<16),work(1<<17);
        int count=8*n,cap=n==128?2944:6016,blocks=n==128?184:188;
        auto p=work.p,experts=p+cap*4,total=experts+blocks*4,offsets=total+16,extra=offsets+528;
        int tile=cap/blocks;
        std::vector<int> routes(count),out(32768);
        std::vector<unsigned char> original(count);
        for(int layer=0;layer<39;layer++){
            require(bool(input.read(reinterpret_cast<char*>(original.data()),count)),"route length");
            for(int row=0;row<n;row++){
                auto a=original.begin()+8*row;
                require(std::set<int>(a,a+8).size()==8,"duplicate selected expert");
            }
            // Partition by ID to test both half-width packs. This assignment is
            // independent of the reference service's residency and demand order.
            for(int part:{0,1}){
                int active=0;
                for(int i=0;i<count;++i){
                    routes[i]=original[i]/128==part?original[i]%128:-1;
                    active+=routes[i]>=0;
                }
                check(cuMemcpyHtoD(ids.p,routes.data(),4*count));
                std::vector<int> base,base_blocks;
                std::set<std::vector<int>> permutations;
                int moved=0,crossed=0;
                for(int r=0;r<16;r++){
                    check(cuMemsetD8(p,0,1<<17));
                    if(n==128) prefix.run(ids.p,ids.p,p,experts,total,offsets,extra,count,cap,blocks,0ull,0ull);
                    else {
                        prefix.run(ids.p,ids.p,p,experts,total,offsets,extra,count,count,cap,blocks,0ull,0ull);
                        scatter.run(ids.p,ids.p,p,offsets,count,0ull,0ull);
                    }
                    check(cuMemcpyDtoH(out.data(),p,1<<17));
                    int used=out[cap+blocks];
                    require(used>=active && used<=cap && used%tile==0,"padded length");
                    std::vector<int> pos(count,-1),owners(out.begin()+cap,out.begin()+cap+used/tile);
                    if(!r) base_blocks=owners;
                    require(owners==base_blocks,"changed block owners");
                    for(int j=0;j<used;j++){
                        int i=out[j];
                        if(i==count)continue;
                        require(i>=0 && i<count && routes[i]>=0 && routes[i]==owners[j/tile],"wrong expert");
                        require(pos[i]==-1,"duplicate job");
                        pos[i]=j;
                    }
                    if(!r)base=pos;
                    for(int i=0;i<count;i++){
                        require((pos[i]>=0)==(routes[i]>=0),"missing job");
                        moved+=pos[i]!=base[i];
                        crossed+=pos[i]/tile!=base[i]/tile;
                    }
                    order.write(reinterpret_cast<char*>(pos.data()),count*sizeof(int));
                    permutations.insert(pos);
                }
                std::cout<<n<<" "<<layer<<" "<<part<<" "<<active<<" "<<permutations.size()
                         <<" "<<moved<<" "<<crossed<<"\n";
            }
        }
    }
    require(input.peek()==EOF,"trailing routes");
    require(bool(order.flush()),"failed writing permutation data");
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
