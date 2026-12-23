// Run with a checkpoint directory and plugin descriptor, without importing weights.
#include "projection_views.cuh"
#include <cstring>

namespace {
using namespace hybrid;
void check(cudaError_t rc) {
    if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
template<class T> struct Buffer {
    T* data;
    explicit Buffer(size_t n) { check(cudaMallocManaged(&data,n*sizeof(T))); }
    Buffer(const Buffer&)=delete;
    ~Buffer() { cudaFree(data); }
};

void product(int n,int k) {
    unsigned tiles=n*k/codec::tile_elements;
    Buffer<B> x(k),w(n*k),expected(n),actual(n);
    Buffer<unsigned> codes(tiles*codec::fixed_words);
    for(int j=0;j<k;++j) x.data[j]=B(float((j*19)%67-32)/16);
    for(int i=0;i<n*k;++i) {
        // Alternate encodable and escaped tiles. Include signs and zeros
        // in the final two stripes which read from the original on escape.
        int offset=i%256;
        float weight=float(i%17+1)/128;
        if(i/256%2 && offset==199) weight=0;
        w.data[i]=B(i%3 ? weight : -weight);
    }
    codec::encode<32,true><<<tiles/4,128>>>(w.data,codes.data,tiles,k);
    stream_row<<<n/4,dim3(32,4)>>>(x.data,w.data,expected.data,k);
    cached_row<<<n/4,dim3(32,4)>>>(codes.data,w.data,x.data,actual.data,k);
    check(cudaDeviceSynchronize());
    for(unsigned i=0;i<tiles;++i)
        require((codes.data[tiles*codec::payload_words+i]==~0u)==bool(i%2),"unexpected escape");
    require(!std::memcmp(expected.data,actual.data,n*sizeof(B)),"projection output drift");
    // Standalone encoding in multiple uploads must preserve all BF16
    // bit patterns. Never let escaped rows spill past the exact allocation.
    const unsigned capacity=tiles/2;
    const unsigned words=tiles*codec::fixed_words+capacity*codec::spill_words;
    Buffer<unsigned> table(words+1),used(1);
    Buffer<B> gathered(n*k);
    Buffer<int> ids(n);
    table.data[words]=0x12345678;
    *used.data=0;
    for(unsigned first=0;first<tiles;first+=4)
        encode_chunk<<<1,128>>>(w.data+first*256,table.data,tiles,first,used.data,capacity);
    check(cudaDeviceSynchronize());
    require(*used.data==tiles/2,"incorrect escape count");
    TokenWindow tokens{};
    for(int i=0;i<n;++i) ids.data[i]=tokens.ids[i]=n-1-i;
    auto verify=[&](auto input) {
        gather_tied<<<n,256>>>(input,TiedRows{table.data,tiles},gathered.data,k);
        check(cudaDeviceSynchronize());
        for(int i=0;i<n;++i)
            require(!std::memcmp(gathered.data+i*k,w.data+(n-1-i)*k,k*sizeof(B)),"lookup drift");
        check(cudaMemset(gathered.data,0,n*k*sizeof(B)));
    };
    verify(tokens);
    verify(ids.data);
    cached_row<true><<<n/4,dim3(32,4)>>>(table.data,nullptr,x.data,actual.data,k);
    check(cudaDeviceSynchronize());
    require(!std::memcmp(expected.data,actual.data,n*sizeof(B)),"standalone projection drift");
    for(unsigned i=0;i<tiles;++i) w.data[i*256+199]=B(0.f);
    *used.data=0;
    encode_chunk<<<tiles/4,128>>>(w.data,table.data,tiles,0,used.data,capacity);
    check(cudaDeviceSynchronize());
    require(*used.data==tiles && *used.data>capacity && table.data[words]==0x12345678,
            "standalone overflow was not bounded");
}
}

int main(int argc,char** argv) try {
    for(int k:{256,768,1024,2048,2560,3584,6144,9216}) product(132,k);
    std::cout<<"8 mixed escape shapes matched the uncached projection\n";
    if(argc==1) return 0;
    require(argc==3,"expected CHECKPOINT PLUGIN");
    Checkpoint cp(argv[1],read(argv[2]));
    ProjectionViews plan(cp);
    require(!plan.tiers.empty() && plan.selected(Json::object())==0,"missing base layout");
    bool rejected=false;
    try { plan.selected({{"muxrt_resident_layout","bogus"}}); }
    catch(const std::runtime_error&) { rejected=true; }
    require(rejected,"accepted unknown layout");
    size_t count=0,bytes=cp.bytes,last=0;
    for(auto& tier:plan.tiers) {
        require(tier.count>count && tier.extra>last,"non-increasing layout costs");
        require(plan.selected({{"muxrt_resident_layout",tier.id}})==tier.count,"layout mismatch");
        while(count<tier.count) bytes+=plan.views.at(count++).bytes()+256;
        require(tier.extra==CudaFixedPool::resident_mib(bytes)-CudaFixedPool::resident_mib(cp.bytes),
                "unbudgeted allocation");
        last=tier.extra;
    }
    // Credit only whole MiB. The portable base still pays for raw storage.
    // Every published ID must remain usable by an older selector.
    constexpr size_t mib=1u<<20;
    for(size_t saved:{size_t(0),mib-1,cp.embedding.bytes-TiedRows::sm120_bytes(cp),cp.embedding.bytes}) {
        Json target=Json::object();
        plan.advertise(target,saved);
        const auto& offers=target.at("worker_options").at("muxrt_resident_layouts");
        size_t active=0,cost=0,total=cp.bytes-saved;
        for(const auto& item:offers) {
            auto next=plan.selected({{"muxrt_resident_layout",item.at("id")}});
            auto charge=item.at("extra_mib").get<uint64_t>();
            require(next>active && charge>cost,"unordered adjusted view offers");
            while(active<next) total+=plan.views.at(active++).bytes()+256;
            require(CudaFixedPool::resident_mib(total)<=CudaFixedPool::resident_mib(cp.bytes)+charge,
                    "adjusted tier exceeds budget");
            require(item.at("requires")==Json::array({"sm_120"}),"missing compression capability");
            cost=charge;
        }
        require(active==count,"largest view missing");
        if(saved<mib) require(cost==last && offers.size()==plan.tiers.size(),"fractional credit");
    }
    std::cout<<plan.tiers.size()<<" tiers, "<<count<<" views, "<<last<<" MiB extra\n";
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
