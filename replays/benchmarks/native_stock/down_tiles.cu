// Compile only against the --tile-rows private header. Compare packed
// slices against isolated full tiles from the same aliased gate/up input.
#include <muxrt/nvfp4.cuh>
#include <cstdio>
#include <random>
#include <vector>

using namespace muxrt::cuda::nvfp4;
using B=__nv_bfloat16;

void checked(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T> T* buffer(size_t elements) {
    T* ptr;
    checked(cudaMalloc(&ptr,sizeof(T)*elements));
    return ptr;
}

int main() {
    constexpr unsigned k=9728,n=2560,rows=2048,tile=128;
    std::mt19937 rng(921);
    auto packed=[&](size_t count,bool scales=false) {
        std::vector<unsigned char> host(count);
        for (auto& value:host) value=scales ? 25+rng()%48 : rng();
        auto ptr=buffer<unsigned char>(count);
        checked(cudaMemcpy(ptr,host.data(),count,cudaMemcpyHostToDevice));
        return ptr;
    };
    Weight w{packed(n*k/2),packed(n*k/16,true),64.f,0.001f};
    std::vector<B> input(rows*2*k);
    for(auto& x:input) x=B((int(rng()%4096)-2048)/1024.f);
    auto original=buffer<B>(input.size()), work=buffer<B>(input.size());
    checked(cudaMemcpy(original,input.data(),input.size()*sizeof(B),cudaMemcpyHostToDevice));
    auto scratch=buffer<unsigned char>(rows*k);
    auto out=buffer<B>(rows*n);
    Gemm g;
    g.prepare(buffer<unsigned char>(g.workspace_bytes));
    for (unsigned i=0;i<rows;i+=tile) {
        // Compute independently with the full tile stride and no input alias.
        auto scales=scratch+tile*k/2;
        pack<true,8><<<tile*(k/512),64>>>(original+i*2*k,scratch,scales,tile,k/16,w.global);
        g.multiply(w,out+i*n,n,k,tile,scratch,scales,true);
    }
    std::vector<unsigned short> ref(rows*n),result(rows*n);
    checked(cudaMemcpy(ref.data(),out,ref.size()*2,cudaMemcpyDeviceToHost));
    unsigned long long total=0, differences=0;
    for(unsigned m=3;m<=rows;++m) {
        // Cover every tail size and every starting tile, including 1-2 row tails.
        if(m>256 && m%tile>2 && m%tile!=127 && m!=751 && m!=796 && m!=960) continue;
        checked(cudaMemcpyAsync(work,original,m*2*k*sizeof(B),cudaMemcpyDeviceToDevice));
        g.product<true>(w,work,work,n,k,m,scratch);
        checked(cudaMemcpy(result.data(),work,m*n*2,cudaMemcpyDeviceToHost));
        unsigned errors=0;
        for(unsigned i=0;i<m*n;++i) errors+=result[i]!=ref[i];
        total+=m*n;
        differences+=errors;
        if(errors) std::printf("rows %u mismatches %u\n",m,errors);
    }
    std::printf("elements %llu differences %llu\n",total,differences);
    return differences!=0;
}
