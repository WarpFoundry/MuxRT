// Compare tiled GEMV against the original accumulation order, including
// unaligned widths, partial blocks, embedding lookup and residuals.
#include <stdexcept>
#include <algorithm>
#include "../ops.cuh"
#include <muxrt/bf16_vector.cuh>
#include <muxrt/bf16_dual.cuh>
#include <muxrt/bf16_rows.cuh>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace dense;

template<typename T>
T* managed(size_t n) {
    T* ptr;
    check(cudaMallocManaged(&ptr, n*sizeof(T)));
    return ptr;
}

template<unsigned K,class T>
void vector_case() {
    constexpr unsigned rows=64;
    auto w=managed<B>(rows*K);
    auto x=managed<T>(K);
    auto y=managed<B>(rows);
    for(unsigned i=0;i<K;++i) x[i]=float(std::cos(i*0.13));
    for(unsigned i=0;i<K*rows;++i) w[i]=float(std::sin(i*0.03));
    // Cancellation reveals changes in lane assignment and reduction order.
    x[0]=x[16]=x[32]=x[8]=1.f;
    std::fill(w,w+2*K,B(0.f));
    w[0]=w[K]=0x1p32f;
    w[16]=w[K+32]=-0x1p32f;
    w[8]=w[K+16]=1.f;
    muxrt::cuda::bf16_vector_product<K><<<rows/2,32>>>(w,x,y);
    check(cudaDeviceSynchronize());
    for(unsigned r=0;r<rows;++r) {
        float lane[16]={};
        for(unsigned i=0;i<K;++i)
            lane[i%16]=std::fma(float(w[r*K+i]),float(B(x[i])),lane[i%16]);
        for(unsigned step=8;step;step/=2)
            for(unsigned i=0;i<step;++i) lane[i]+=lane[i+step];
        if(float(y[r])!=float(B(lane[0])))
            throw std::runtime_error("BF16 vector reduction changed");
    }
    check(cudaFree(w)); check(cudaFree(x)); check(cudaFree(y));
}

// Include cancellation, cached tiles and the raw-word fallback. Emulate
// each lane and shuffle on CPU so this test does not depend on cuBLAS.
enum class Encoding { none, fixed, adaptive };

template<unsigned K,unsigned Lanes,unsigned Inputs,Encoding RowEncoding=Encoding::none>
void dual_case() {
    constexpr unsigned rows=64;
    auto w=managed<B>(rows*K),x=managed<B>(Inputs*K),y=managed<B>(Inputs*rows);
    std::vector<B> expected(Inputs*rows);
    unsigned seed=42;
    auto sample=[&]() {
        seed=seed*1664525u+1013904223u;
        return float(seed>>8)*0x1p-23f-1.f;
    };
    for(unsigned i=0;i<Inputs*K;++i) x[i]=B(sample());
    for(unsigned i=0;i<K*rows;++i) w[i]=B(sample()*0.1f);
    std::fill(w,w+K,B(0.f));
    x[0]=x[Lanes]=x[Lanes/2]=B(1.f);
    w[0]=B(0x1p32f);
    w[Lanes]=B(-0x1p32f);
    w[Lanes/2]=B(1.f);
    for(unsigned r=0;r<Inputs;++r) for(unsigned i=0;i<rows;++i) {
        float lane[Lanes]={};
        for(unsigned j=0;j<K;++j)
            lane[j%Lanes]=std::fma(float(w[i*K+j]),float(x[r*K+j]),lane[j%Lanes]);
        for(unsigned step=Lanes/2;step;step/=2)
            for(unsigned j=0;j<step;++j) lane[j]+=lane[j+step];
        expected[r*rows+i]=B(lane[0]);
    }
    namespace dual=muxrt::cuda::bf16_dual;
    constexpr unsigned threads=128;
    dual::product<K,Lanes,Inputs><<<rows*Lanes/threads,threads>>>(w,x,y,rows);
    check(cudaDeviceSynchronize());
    if(std::memcmp(y,expected.data(),Inputs*rows*sizeof(B)))
        throw std::runtime_error("dual projection changed reduction order");
    // Test both fixed and adaptive row encodings against the raw
    // kernel's reduction tree, independent of the worker dispatch.
    if constexpr(RowEncoding!=Encoding::none) {
        namespace tiles=muxrt::cuda::bf16_rows;
        constexpr bool adaptive=RowEncoding==Encoding::adaptive;
        constexpr unsigned count=rows*K/256;
        auto cache=managed<unsigned>(count*129);
        tiles::encode<Lanes,adaptive><<<count/4,128>>>(w,cache,count,K);
        check(cudaMemset(y,0xff,Inputs*rows*sizeof(B)));
        tiles::product<K,rows,Lanes,Inputs,adaptive><<<rows*Lanes/128,128>>>(cache,w,x,y);
        check(cudaDeviceSynchronize());
        if(std::memcmp(y,expected.data(),Inputs*rows*sizeof(B)))
            throw std::runtime_error("row cache changed reduction order");

        auto used=managed<unsigned>(1);
        auto restored=managed<B>(rows*K);
        *used=0;
        tiles::encode_standalone<Lanes><<<count/4,128>>>(w,cache,count,K,used,count);
        check(cudaDeviceSynchronize());
        if(!*used || *used>=count) throw std::runtime_error("expected mixed standalone tiles");
        tiles::materialize<Lanes><<<count/4,128>>>(cache,restored,count,K);
        check(cudaMemset(y,0xff,Inputs*rows*sizeof(B)));
        tiles::product<K,rows,Lanes,Inputs,true,true><<<rows*Lanes/128,128>>>(cache,nullptr,x,y);
        check(cudaDeviceSynchronize());
        if(std::memcmp(restored,w,rows*K*sizeof(B)) || std::memcmp(y,expected.data(),Inputs*rows*sizeof(B)))
            throw std::runtime_error("standalone weights or decode mismatch");
        const unsigned required=*used;
        *used=0;
        cache[count*97]=0x12345678;
        tiles::encode_standalone<Lanes><<<count/4,128>>>(w,cache,count,K,used,0);
        check(cudaDeviceSynchronize());
        if(*used!=required || cache[count*97]!=0x12345678)
            throw std::runtime_error("standalone spill capacity");
        check(cudaFree(restored));
        check(cudaFree(used));
        check(cudaFree(cache));
    }
    if constexpr(K==2560) {
        namespace pair=muxrt::cuda::bf16_pair;
        auto cache=managed<unsigned>(pair::bytes(rows,K)/sizeof(unsigned));
        pair::encode<<<rows*K/1024,128>>>(w,cache,rows*K/256,K);
        check(cudaMemset(y,0xff,Inputs*rows*sizeof(B)));
        dual::cached_product<K,rows,Inputs><<<rows/64,128>>>(cache,w,x,y);
        check(cudaDeviceSynchronize());
        if(std::memcmp(y,expected.data(),Inputs*rows*sizeof(B)))
            throw std::runtime_error("cached dual projection changed reduction order");
        check(cudaFree(cache));
    }
    check(cudaFree(w)); check(cudaFree(x)); check(cudaFree(y));
}

template<unsigned Inputs>
void decode_cases() {
    dual_case<1024,16,Inputs,Encoding::fixed>();
    dual_case<2048,16,Inputs,Encoding::fixed>();
    dual_case<3072,32,Inputs,Encoding::fixed>();
    dual_case<1024,16,Inputs,Encoding::adaptive>();
    dual_case<3072,32,Inputs,Encoding::adaptive>();
    dual_case<2048,16,Inputs,Encoding::adaptive>();
    dual_case<8192,32,Inputs,Encoding::adaptive>();
    if constexpr(Inputs>1) {
        dual_case<2560,16,Inputs>();
        dual_case<4096,16,Inputs>();
        dual_case<9728,32,Inputs>();
    }
}

int main() {
    decode_cases<1>();
    decode_cases<2>();
    decode_cases<3>();
    decode_cases<4>();
    vector_case<2560,B>();
    vector_case<4096,float>();
    constexpr unsigned out = 19, count = 16;
    for (unsigned in : {576u, 1024u, 2560u}) {
        auto w = managed<Weight>(in*out);
        auto x = managed<float>(in*count);
        auto y = managed<float>(out*count);
        auto tokens = managed<int>(count);
        std::vector<float> reference(in*out);
        for (unsigned i=0; i<in*out; ++i) {
            w[i] = __float2bfloat16(float(sin(1.7*i)));
            reference[i] = __bfloat162float(w[i]);
        }
        for (unsigned i=0; i<count; ++i) tokens[i] = (i*7)%out;
        if (packed(in)) pack<<<in*out/256,256>>>(w);
        embed<<<count,256>>>(w,tokens,x,in);
        check(cudaDeviceSynchronize());
        for (unsigned i=0; i<in*count; ++i) {
            if (x[i] != reference[tokens[i/in]*in+i%in])
                throw std::runtime_error("incorrect embedding");
            x[i] = float(cos(0.23*i));
        }
        std::vector<float> expected(out*count);
        for (unsigned t=0; t<count; ++t) {
            for (unsigned r=0; r<out; ++r) {
                float lane[32] = {};
                for (unsigned i=0; i<in; ++i)
                    lane[i%32] = std::fma(reference[r*in+i], x[t*in+i], lane[i%32]);
                for (unsigned stride=16; stride; stride/=2)
                    for (unsigned i=0; i<stride; ++i) lane[i] += lane[i+stride];
                expected[t*out+r] = lane[0];
            }
        }
        for (unsigned n=1; n<=count; ++n) {
            for (bool residual : {false,true}) {
                for (unsigned i=0; i<out*count; ++i) y[i] = 0.5f;
                linear(w,x,y,in,out,n,residual);
                check(cudaDeviceSynchronize());
                for (unsigned i=0; i<out*count; ++i) {
                    float want = i < n*out ? expected[i]+(residual ? 0.5f : 0.f) : 0.5f;
                    if (y[i] != want) throw std::runtime_error("incorrect projection");
                }
            }
        }
        check(cudaFree(tokens)); check(cudaFree(w)); check(cudaFree(x)); check(cudaFree(y));
    }
    for (unsigned n : {576u,1024u,2048u,2560u}) {
        constexpr unsigned rows=17;
        auto weights=managed<Weight>(n);
        auto x=managed<float>(rows*n), a=managed<float>(rows*n), b=managed<float>(rows*n);
        for (unsigned i=0; i<n; ++i) weights[i]=__float2bfloat16(float(sin(0.31*i)));
        for (unsigned i=0; i<rows*n; ++i) x[i]=float(cos(0.17*i))*(1+i%7);
        auto rounded=managed<Weight>(rows*n);
        rms<<<rows,256>>>(x,weights,rounded,n,1e-6f);
        rms<<<rows,256>>>(x,weights,a,n,1e-6f);
        normalize(x,weights,b,n,rows,1e-6f);
        check(cudaDeviceSynchronize());
        for (unsigned i=0; i<rows*n; ++i)
            if (a[i]!=b[i]) throw std::runtime_error("RMS reduction changed");
        for (unsigned i=0; i<rows*n; ++i)
            if (float(rounded[i])!=float(Weight(a[i])))
                throw std::runtime_error("BF16 RMS rounding changed");
        check(cudaFree(rounded));
        check(cudaFree(weights)); check(cudaFree(x)); check(cudaFree(a)); check(cudaFree(b));
    }
    for (unsigned width : {1024u,2048u,2560u,3072u}) {
        constexpr unsigned capacity=512;
        const unsigned size=capacity*width;
        auto weights=managed<Weight>(width);
        auto x=managed<float>(size), temp=managed<float>(size);
        auto expected=managed<B>(2*size), actual=managed<B>(2*size);
        for (unsigned i=0;i<width;++i) weights[i]=float(sin(0.31*i));
        for (unsigned i=0;i<size;++i) x[i]=float(cos(0.17*i))*(1+i%7);
        for (unsigned n : {17u,31u,32u,33u,129u,255u,511u,512u}) {
            const unsigned padded=(n+31)/32*32*width;
            for (bool correct : {false,true}) {
                check(cudaMemset(expected,0x55,2*size*sizeof(B)));
                check(cudaMemset(actual,0x55,2*size*sizeof(B)));
                normalize(x,weights,temp,width,n,1e-6f);
                if (correct) split<true,true><<<padded/256,256>>>(temp,expected,n*width,padded);
                else split<true,false><<<padded/256,256>>>(temp,expected,n*width,padded);
                auto run=correct ? normalize_packed<true> : normalize_packed<false>;
                run(x,weights,actual,temp,width,n,1e-6f);
                check(cudaDeviceSynchronize());
                if (std::memcmp(expected,actual,2*size*sizeof(B)))
                    throw std::runtime_error("packed normalization changed output or padding");
            }
        }
        check(cudaFree(weights)); check(cudaFree(x)); check(cudaFree(temp));
        check(cudaFree(expected)); check(cudaFree(actual));
    }
    puts("Raw and cached decode, two decode vector, 96 projection, four RMS and 64 packed RMS cases passed");
}
