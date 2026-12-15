// Compare every cached tile with the original MMA operand order.
#include <muxrt/bf16_pair.cuh>
#include <muxrt/bf16_vector.cuh>
#include <cstdio>
#include <cstring>
#include <stdexcept>

using namespace muxrt::cuda::bf16_detail;
namespace cache=muxrt::cuda::bf16_pair;
constexpr unsigned rows=128,k=2560,tiles=rows*k/256;

void check(cudaError_t status) {
    if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T> T* managed(size_t count) {
    T* p;
    check(cudaMallocManaged(&p,count*sizeof(T)));
    return p;
}

__global__ void direct(const B* w,const B* x,B* y) {
    unsigned c=threadIdx.x%4,g=threadIdx.x/4,row=blockIdx.x*16+g;
    auto p=reinterpret_cast<const unsigned*>(w+row*k)+c;
    auto q=reinterpret_cast<const unsigned*>(x+(g%2)*k)+c;
    F sum={};
    for(unsigned i=0;i<k/2;i+=8) {
        A a={{p[i],p[i+4*k],p[i+4],p[i+4*k+4]}};
        R b={{q[i],q[i+4]}};
        dot(sum,a,b);
    }
    if(!c) {
        y[row]=B(sum.x[0]); y[rows+row]=B(sum.x[1]);
        y[row+8]=B(sum.x[2]); y[rows+row+8]=B(sum.x[3]);
    }
}

int main() {
    auto w=managed<B>(rows*k),x=managed<B>(32*k);
    auto actual=managed<B>(rows*32+1),expected=managed<B>(rows*32+1);
    auto packed=managed<unsigned>(cache::bytes(rows,k)/sizeof(unsigned)+1);
    for(unsigned i=0;i<32*k;++i) x[i]=B((int((i*73)%127)-63)/23.f);
    auto single=[&] {
        cache::vector_product<k,rows><<<rows/64,128>>>(packed,w,x,actual);
        muxrt::cuda::bf16_vector_product<k><<<rows/2,32>>>(w,x,expected);
        check(cudaDeviceSynchronize());
        if(memcmp(actual,expected,rows*sizeof(B)))
            throw std::runtime_error("cached single-row reduction changed");
    };
    for(unsigned mode=0;mode<3;++mode) {
        for(unsigned i=0;i<rows*k;++i) {
            unsigned code=i*1117%4096;
            unsigned short bits=0x3600+(code&2047)+((code&2048)<<4);
            unsigned tile=(i/k/16)*(k/16)+(i%k)/16;
            if(mode && (mode==2 || tile%3==0) && i%16==15 && i/k%16==15)
                bits=tile%2 ? 0x35ff : 0xbe00;
            memcpy(w+i,&bits,2);
        }
        packed[tiles*97]=0xfeedface;
        cache::encode<<<tiles/4,128>>>(w,packed,tiles,k);
        cache::product<k,rows><<<rows/64,128>>>(packed,w,x,actual);
        direct<<<rows/16,32>>>(w,x,expected);
        check(cudaDeviceSynchronize());
        for(unsigned i=0;i<tiles;++i)
            if(packed[tiles*96+i]!=(mode==2 || (mode==1 && i%3==0)))
                throw std::runtime_error("unexpected BF16 tile flag");
        if(packed[tiles*97]!=0xfeedface || memcmp(actual,expected,2*rows*sizeof(B)))
            throw std::runtime_error("invalid BF16 paired projection");
        single();
        // Independent two-column products give the reference for each
        // pair. For odd lengths the last column must leave padding intact.
        for(unsigned i=0;i<32;i+=2)
            direct<<<rows/16,32>>>(w,x+i*k,expected+i*rows);
        check(cudaDeviceSynchronize());
        for(unsigned n=2;n<=32;++n) {
            auto span=n<=8 ? cache::span_product<k,rows,1>
                    : n<=16 ? cache::span_product<k,rows,2>
                    : n<=24 ? cache::span_product<k,rows,3>
                            : cache::span_product<k,rows,4>;
            memset(actual,0xff,(rows*32+1)*sizeof(B));
            span<<<rows/64,128>>>(packed,w,x,actual,n);
            check(cudaDeviceSynchronize());
            if(memcmp(actual,expected,n*rows*sizeof(B)))
                throw std::runtime_error("cached span projection changed");
            for(unsigned i=n*rows;i<=32*rows;++i)
                if(__bfloat16_as_ushort(actual[i])!=0xffff)
                    throw std::runtime_error("cached span overwrote padding");
        }
    }
    // A different intra-lane FMA order or an early adjacent-column sum
    // changes these cancellations. Include both halves of the MMA tile.
    check(cudaMemset(w,0,rows*k*sizeof(B)));
    check(cudaDeviceSynchronize());
    for(unsigned i=0;i<k;++i) x[i]=B(1.f);
    for(unsigned r=0;r<rows;++r) {
        auto p=w+r*k;
        p[0]=B(0x1p32f);
        p[r%2 ? 16 : 8]=B(-0x1p32f);
        p[r%2 ? 8 : 1]=B(1.f);
    }
    cache::encode<<<tiles/4,128>>>(w,packed,tiles,k);
    single();
    check(cudaFree(packed)); check(cudaFree(w)); check(cudaFree(x));
    check(cudaFree(actual)); check(cudaFree(expected));
    puts("Cached BF16 vector, paired and short span projections matched for packed, mixed and raw tiles");
}
