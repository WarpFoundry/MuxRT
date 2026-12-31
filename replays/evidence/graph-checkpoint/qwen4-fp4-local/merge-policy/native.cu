// Native kernels only. The fixture already contains the BF16 route sum.
// One identity coefficient carries it into the shared-branch merge.
#include "decoder.cuh"
#include <iostream>

int main(int argc,char** argv) try {
    if(argc!=2)return 2;
    using namespace mixed_moe;
    std::ifstream input(argv[1],std::ios::binary);
    for(unsigned n:{128u,256u,512u}){
        auto read=[&](size_t count){
            std::vector<B> v(count);
            if(!input.read(reinterpret_cast<char*>(v.data()),count*2))
                throw std::runtime_error("short fixture");
            return v;
        };
        auto x=read(n*8192),r=read(n*2048),s=read(n*2048),g=read(n*272),
             w=read(n*272),expected=read(n*8192);
        std::vector<float> routed(r.begin(),r.end()),shared(s.begin(),s.end()),
                           weights(n*2,1.f),logits(n*4);
        for(unsigned i=0;i<n;++i){
            weights[n+i]=1.f/(1.f+std::exp(-float(g[i*272])));
            for(unsigned j=0;j<4;++j)logits[4*i+j]=float(w[i*272+j]);
        }
        Buffer<B> state(x.size());
        Buffer<float> block(routed.size()),out(shared.size()),coeff(weights.size()),gain(logits.size());
        auto upload=[](auto& dst,const auto& src){
            checked(cudaMemcpy(dst.data(),src.data(),src.size()*sizeof(src[0]),cudaMemcpyHostToDevice));
        };
        upload(state,x);upload(block,routed);upload(out,shared);upload(coeff,weights);upload(gain,logits);
        reduce_routes<false><<<dim3(16,n),128>>>(block.data(),coeff.data(),out.data(),2048,1);
        checked(cudaGetLastError());
        inject<<<dim3(32,n),256>>>(state.data(),out.data(),gain.data(),2048,4);
        checked(cudaGetLastError());
        checked(cudaMemcpy(x.data(),state.data(),x.size()*2,cudaMemcpyDeviceToHost));
        size_t errors=0;
        for(size_t i=0;i<x.size();++i)errors+=std::memcmp(&x[i],&expected[i],2)!=0;
        std::cout<<n<<" "<<x.size()<<" "<<errors<<std::endl;
    }
    if(input.peek()!=EOF)throw std::runtime_error("trailing data");
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
