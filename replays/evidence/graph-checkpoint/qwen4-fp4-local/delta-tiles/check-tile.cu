#include "sequence.cuh"
#include "delta_tile.cuh"
#include <iostream>
#include <cstring>
using namespace mixed_moe;
template<class T> static void upload(Buffer<T>& d,const std::vector<T>& data) {
    checked(cudaMemcpy(d.data(),data.data(),data.size()*sizeof(T),cudaMemcpyHostToDevice));
}
template<class T> static std::vector<T> readback(const Buffer<T>& d,size_t n) {
    std::vector<T> out(n);
    checked(cudaMemcpy(out.data(),d.data(),n*sizeof(T),cudaMemcpyDeviceToHost));
    return out;
}

template<class T> double relative(const std::vector<T>& a,const std::vector<T>& b) {
    double err=0,total=0;
    for (size_t i=0;i<a.size();++i) {
        double x=float(a[i]),y=float(b[i]);
        err+=(x-y)*(x-y);total+=y*y;
    }
    if (!std::isfinite(err) || total<=0) throw std::runtime_error("invalid comparison");
    return std::sqrt(err/total);
}
int main() {
    constexpr unsigned matrix=32*128*128;
    Buffer<float> initial(matrix),state(matrix),a(4096),b(4096),z(4096*128);
    Buffer<B> qkv(8192*128),params(192),out(4096*129);
    Buffer<DeltaTile> work(32*8);
    unsigned seed=17;
    auto fill=[&](auto& d,size_t n) {
        using T=std::remove_pointer_t<decltype(d.data())>;
        std::vector<T> v(n);
        for(auto& x:v) {
            seed=1664525u*seed+1013904223u;
            x=T(float(seed>>8)/8388608.f-1.f);
        }
        upload(d,v);
    };
    fill(initial,matrix);fill(a,4096);fill(b,4096);fill(z,4096*128);
    fill(qkv,8192*128);fill(params,192);
    auto p=params.data();
    auto reset=[&] {
        checked(cudaMemcpy(state.data(),initial.data(),4*matrix,cudaMemcpyDeviceToDevice));
        checked(cudaMemset(out.data(),0xff,4096*129*2));
    };
    auto run=[&](unsigned start,unsigned n) {
        auto x=qkv.data()+start*8192;
        auto y=out.data()+start*4096;
        prepare_delta<<<dim3(32,(n+15)/16),256>>>(work.data(),x,a.data()+32*start,b.data()+32*start,p,p+32,n);
        advance_delta<<<dim3(32,8),32>>>(work.data(),state.data(),x,y,n);
        finish_delta<<<32*n,128>>>(y,p+64,z.data()+start*4096);
        checked(cudaGetLastError());
    };
    reset();run(0,128);
    auto full=readback(out,4096*128);
    for (unsigned n:{1,2,7,8,15,16,17,23,31,32,33,63,64,65,127,128}) {
        reset();run(0,n);
        auto ref=readback(state,matrix);
        auto values=readback(out,4096*(n+1));
        if (std::memcmp(values.data(),full.data(),n*8192)) throw std::runtime_error("causal prefix changed");
        for(size_t j=n*4096;j<values.size();++j)
            if(!std::isnan(float(values[j]))) throw std::runtime_error("overrun");
        values.resize(n*4096);
        reset();
        for(unsigned j=0;j<n;j+=16) run(j,std::min(16u,n-j));
        if (std::memcmp(values.data(),readback(out,n*4096).data(),n*8192) ||
            std::memcmp(ref.data(),readback(state,matrix).data(),matrix*4))
            throw std::runtime_error("tile split mismatch");
        reset();
        delta_span<<<32,128>>>(state.data(),qkv.data(),a.data(),b.data(),p,p+32,p+64,z.data(),out.data(),n);
        std::cout<<n<<" "<<relative(values,readback(out,n*4096))<<" "<<relative(ref,readback(state,matrix))<<std::endl;
    }
}
