#include "projection.cuh"
#include <cstdio>
#include <vector>
using namespace mixed_moe;
using B=__nv_bfloat16;
int main() {
    constexpr unsigned max_rows=128;
    for (unsigned k:{160,512,2048,4096}) for (unsigned m:{32,48,160}) {
        std::vector<uint8_t> w(m*k),s(m*k/32);
        std::vector<B> x(max_rows*k);
        for (unsigned i=0;i<w.size();++i) w[i]=uint8_t((i*41+i/13)%127 | ((i/7%2)<<7));
        for (unsigned i=0;i<s.size();++i) s[i]=112+(i*11+i/7)%19;
        for (unsigned i=0;i<x.size();++i) x[i]=ldexpf(float(int((i*17+i/19)%47)-23),int((i/32)%13)-7);
        if (k==160) {
            for (unsigned i=0;i<w.size();++i) w[i]=__nv_fp8_e4m3(float(int((i*3+i/33)%11)-5)).__x;
            for (unsigned i=0;i<s.size();++i) s[i]=125+(i*13+i/7)%5;
            for (unsigned i=0;i<x.size();++i) x[i]=ldexpf(float(int(i*17%13)-6),int((i/32)%4)-1);
        }
        Buffer<uint8_t> a(w.size()),b(s.size());
        Buffer<B> c(x.size());
        Buffer<float> scratch(x.size()),y(m*max_rows);
        checked(cudaMemcpy(a.data(),w.data(),w.size(),cudaMemcpyHostToDevice));
        checked(cudaMemcpy(b.data(),s.data(),s.size(),cudaMemcpyHostToDevice));
        checked(cudaMemcpy(c.data(),x.data(),2*x.size(),cudaMemcpyHostToDevice));
        Projection p{a.data(),b.data(),m,k,Encoding::MXFP8,.5f};
        std::vector<float> gold(m*max_rows),got(gold.size());
        for (unsigned i=0;i<max_rows;++i)
            tile_project<Encoding::MXFP8>(p,c.data()+i*k,y.data()+i*m,scratch.data(),1);
        checked(cudaMemcpy(gold.data(),y.data(),gold.size()*4,cudaMemcpyDeviceToHost));
        for (auto v:gold) if (!std::isfinite(v)) return 2;
        // Dyadic products with a short exact sum check lane mapping and scales.
        if (k==160) for (unsigned i=0;i<gold.size();++i) {
            float expected=0;
            for (unsigned j=0;j<k;++j) {
                unsigned offset=(i%m)*k+j;
                __nv_fp8_e4m3 v; v.__x=w[offset];
                expected+=ldexpf(float(v),int(s[offset/32])-127)*float(x[(i/m)*k+j]);
            }
            if (expected*.5f!=gold[i]) return 5;
        }
        for (unsigned n=1;n<=max_rows;++n) if (valid_span(n)) {
            checked(cudaMemset(y.data(),255,got.size()*4));
            tile_project<Encoding::MXFP8>(p,c.data(),y.data(),scratch.data(),n);
            checked(cudaMemcpy(got.data(),y.data(),got.size()*4,cudaMemcpyDeviceToHost));
            if (memcmp(got.data(),gold.data(),n*m*4)) return 3;
            for (unsigned i=n*m;i<got.size();++i) if (!std::isnan(got[i])) return 4;
        }
        printf("%u %u OK\n",k,m);
    }
}
