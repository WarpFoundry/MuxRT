#include "hybrid.cuh"
#include <cstring>
#include <iostream>
using namespace mixed_moe;
template<class T> void fill(Buffer<T>& b,int n,unsigned seed) {
    std::vector<T> x(n);
    for(auto& v:x){
        seed=1664525u*seed+1013904223u;
        v=T(float(int(seed>>16)-32768)/32768);
    }
    checked(cudaMemcpy(b.data(),x.data(),n*sizeof(T),cudaMemcpyHostToDevice));
}
template<class T> std::vector<T> read(const Buffer<T>& b,int n) {
    std::vector<T> x(n);
    checked(cudaMemcpy(x.data(),b.data(),n*sizeof(T),cudaMemcpyDeviceToHost));
    return x;
}
int main() try {
    constexpr unsigned n=65,words=4096*n,count=32*128*128;
    RecurrentState state;
    Buffer<B> qkv(n*8192),params(64),out(words);
    Buffer<float> rates(n*32),gains(n*32);
    fill(qkv,n*8192,91);fill(params,64,75);
    fill(rates,n*32,32);fill(gains,n*32,79);
    auto run=[&](unsigned pos,unsigned rows){
        causal_delta<<<32,128>>>(state.matrix.data(),state.carry.data(),qkv.data()+pos*8192,
            rates.data()+pos*32,gains.data()+pos*32,params.data(),params.data()+32,
            out.data()+pos*4096,pos,rows);
        checked(cudaGetLastError());
    };
    state.reset();
    run(0,n);
    auto expected=read(out,words);
    auto matrix=read(state.matrix,count);
    for(auto x:expected) if(!std::isfinite(float(x)))return 2;
    for(auto x:matrix) if(!std::isfinite(x))return 2;
    for(unsigned split=0;split<n;++split){
        state.reset();
        checked(cudaMemsetAsync(out.data(),255,words*sizeof(B)));
        checked(cudaMemsetAsync(state.carry.data(),255,32*sizeof(DeltaPrefix)));
        if(!split)for(unsigned i=0;i<n;++i)run(i,1);
        else {run(0,split);run(split,n-split);}
        if(std::memcmp(expected.data(),read(out,words).data(),words*sizeof(B))||
           std::memcmp(matrix.data(),read(state.matrix,count).data(),count*sizeof(float))){
            std::cerr<<"mismatch at split "<<split<<"\n";return 1;
        }
    }
    std::cout<<"schedules "<<n<<"\noutput_words "<<words<<"\nstate_words "<<count
             <<"\nadditional_bytes_per_session "<<30*32*sizeof(DeltaPrefix)<<"\n";
} catch(const std::exception& ex){std::cerr<<ex.what()<<"\n";return 1;}
