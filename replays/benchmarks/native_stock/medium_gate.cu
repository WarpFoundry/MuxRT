#include <muxrt/bf16_gemm.cuh>
#include <muxrt/bf16_pair.cuh>
#include <fstream>
#include <iostream>
#include <vector>
#include <random>
#include <algorithm>
using B=__nv_bfloat16;
using G=muxrt::cuda::Bf16Gemm;
namespace cache=muxrt::cuda::bf16_pair;
constexpr int k=2560,m=19456;
void check(cudaError_t e){ if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
template<class T> T* allocate(size_t n){
    T* p;check(cudaMalloc(&p,n*sizeof(T)));return p;
}
int main(){
    auto w=allocate<B>(m*k),x=allocate<B>(32*k),out=allocate<B>(32*m);
    auto packed=allocate<unsigned>(cache::bytes(m,k)/4);
    std::vector<B> host(m*k/2),a(32*k);
    std::vector<unsigned short> ref(m*32),test(m*32);
    G standard,full;
    standard.prepare(allocate<char>(G::workspace_bytes));
    full.prepare(allocate<char>(G::workspace_bytes),true);
    std::mt19937 rng(104);
    std::normal_distribution<float> normal;
    for(int layer=0;layer<36;++layer){
        for(int half=0;half<2;++half){
            std::string path;
            size_t offset;
            if(!std::getline(std::cin >> std::ws,path) || !(std::cin >> offset)) return 1;
            std::ifstream file(path,std::ios::binary);
            if(!file.seekg(offset).read((char*)host.data(),m*k)) return 1;
            check(cudaMemcpy(w+half*m*k/2,host.data(),m*k,cudaMemcpyHostToDevice));
        }
        for(auto& v:a) v=B(normal(rng));
        check(cudaMemcpy(x,a.data(),32*k*2,cudaMemcpyHostToDevice));
        cache::encode<<<m*k/1024,128>>>(w,packed,m*k/256,k);
        for(int n=17;n<=32;++n){
            auto span=n<=24 ? cache::span_product<k,m,3> : cache::span_product<k,m,4>;
            span<<<m/64,128>>>(packed,w,x,out,n);
            check(cudaMemcpy(test.data(),out,m*n*2,cudaMemcpyDeviceToHost));
            for(int arm=0;arm<2;++arm){
                (arm?full:standard).product(w,x,out,m,k,n);
                check(cudaMemcpy(ref.data(),out,m*n*2,cudaMemcpyDeviceToHost));
                int diff=0;
                for(int i=0;i<m*n;++i) diff+=ref[i]!=test[i];
                std::cout<<layer<<" "<<n<<" "<<arm<<" "<<diff<<"\n";
            }
        }
    }
}
