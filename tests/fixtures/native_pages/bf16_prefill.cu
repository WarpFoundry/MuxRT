#include <muxrt/bf16_span.cuh>
#include <muxrt/bf16_split.cuh>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <stdexcept>
#include <algorithm>
using namespace muxrt::cuda;
using B=__nv_bfloat16;
void check(cudaError_t rc) {
    if (rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
template<class T>
T* alloc(size_t n) {
    T* p=nullptr;
    check(cudaMallocManaged(&p,n*sizeof(T)));
    return p;
}

template<int D, bool Correct=false, bool Rounded=false, bool Span=false,bool Split=false,unsigned Group=4>
void verify(unsigned start,unsigned n) {
    constexpr unsigned H=Group*2,K=2;
    unsigned pages=(start+n+15)/16;
    auto pos=alloc<Position>(n);
    auto ids=alloc<uint32_t>(pages+1);
    auto q=alloc<float>(n*H*D);
    auto out=alloc<float>(n*H*D);
    auto reference=alloc<float>(n*H*D);
    auto keys=alloc<float>(pages*16*K*D);
    auto values=alloc<float>(pages*16*K*D);
    auto k=alloc<B>(pages*16*K*D);
    auto v=alloc<B>(pages*16*K*D);
    for(unsigned i=0;i<n;++i) pos[i]={1,start+i};
    for(unsigned i=0;i<pages;++i) ids[1+i]=pages-1-i;
    for(unsigned i=0;i<n*H*D;++i) q[i]=sinf(i*0.0243f);
    if constexpr (Rounded)
        for(unsigned i=0;i<n*H*D;++i) q[i]=float(B(q[i]));
    for(unsigned i=0;i<pages*16*K*D;++i) {
        // The reversed page table maps the final partial page to page zero.
        const bool unused=(n+start)%16 && i/(K*D)<16 && i/(K*D)>=(n+start)%16;
        k[i]=B(unused ? NAN : cosf(i*0.0103f));
        v[i]=B(unused ? NAN : sinf(i*0.0391f));
        keys[i]=float(k[i]);
        values[i]=float(v[i]);
    }
    if constexpr (Split) {
        static_assert(D==128 && !Correct && Rounded && H==Group*K);
        if (n!=1) throw std::runtime_error("split fixture needs one token");
        constexpr size_t elements=split_elements<Group>(K);
        auto parts=alloc<float>(elements);
        std::fill(parts,parts+elements,NAN);
        auto last=(ids[1+start/16]*16+start%16)*K*D;
        for (unsigned i=0;i<K*D;++i) k[last+i]=v[last+i]=B(NAN);
        auto launch=[&](unsigned context,size_t capacity) {
            return bf16_split_decode<Group>(pos,ids,q,keys+last,values+last,k,v,out,K,context,parts,capacity);
        };
        if (launch(4097,elements)!=cudaErrorInvalidValue ||
            launch(1024,elements-1)!=cudaErrorInvalidValue)
            throw std::runtime_error("invalid split launch accepted");
        check(launch(start<1024 ? 1024 : 4096,elements));
        check(cudaDeviceSynchronize());
        for (unsigned i=0;i<pages*16*K*D;++i)
            if ((std::isfinite(keys[i]) && float(k[i])!=keys[i]) ||
                (std::isfinite(values[i]) && float(v[i])!=values[i]))
                throw std::runtime_error("unexpected KV write");
        check(cudaFree(parts));
    } else if constexpr (Span) {
        static_assert(D==128 && !Correct);
        if (bf16_span_prefill(pos,ids,q,k,v,out,n,H-1,K)!=cudaErrorInvalidValue ||
            bf16_span_prefill(pos,ids,q,k,v,out,0,H,K)!=cudaErrorInvalidValue)
            throw std::runtime_error("invalid span configuration accepted");
        check(bf16_span_prefill(pos,ids,q,k,v,out,n,H,K));
    } else {
        if (bf16_paged_prefill<D,Correct>(pos,ids,q,k,v,out,n,H-1,K)!=cudaErrorInvalidValue)
            throw std::runtime_error("invalid head ratio accepted");
        check(bf16_paged_prefill<D,Correct>(pos,ids,q,k,v,out,n,H,K));
        // Force the alternate grid even for the small offset fixtures.
        check(bf16_paged_prefill<D,Correct>(pos,ids,q,k,v,reference,n,H,K,nullptr,1));
        check(cudaDeviceSynchronize());
        if (std::memcmp(out,reference,n*H*D*sizeof(float)))
            throw std::runtime_error("attention grid order changed output");
        if constexpr (Rounded) {
            static_assert(Correct);
            check(bf16_paged_prefill<D,true,true>(pos,ids,q,k,v,reference,n,H,K,nullptr,1));
            check(cudaDeviceSynchronize());
            if (std::memcmp(out,reference,n*H*D*sizeof(float)))
                throw std::runtime_error("skipping the zero query correction changed output");
        }
    }
    // Compare to the original CUDA reduction using FP32 queries and the same KV values.
    detail::attend<D><<<dim3(n,H),dim3(32,16)>>>(pos,ids,16,q,keys,values,K,reference);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    // Recompute every causal row from the stored values in FP64.
    constexpr double tolerance=Correct ? 3e-5 : 0.004;
    double maximum=0;
    for(unsigned i=0;i<n;++i) for(unsigned h=0;h<H;++h) {
        auto base=(i*H+h)*D;
        double total=0,sum[D]={};
        for(unsigned t=0;t<=start+i;++t) {
            unsigned offset=((ids[1+t/16]*16+t%16)*K+h/(H/K))*D;
            double dot=0;
            for(int j=0;j<D;++j) dot+=q[base+j]*float(k[offset+j]);
            double weight=exp(dot/sqrt(double(D)));
            for(int j=0;j<D;++j) sum[j]+=weight*float(v[offset+j]);
            total+=weight;
        }
        for(int j=0;j<D;++j) {
            auto err=fabs(sum[j]/total-out[base+j]);
            if (!(fabs(sum[j]/total-reference[base+j])<2e-5) ||
                !(fabs(reference[base+j]-out[base+j])<tolerance) || !(err<tolerance)) throw std::runtime_error("inaccurate attention");
            maximum=std::max(maximum,err);
        }
    }
    printf("D=%d start=%u rows=%u corrected=%d rounded=%d span=%d max=%.8f\n",D,start,n,Correct,Rounded,Span,maximum);
    for(void* p:{(void*)pos,(void*)ids,(void*)q,(void*)out,(void*)reference,(void*)keys,(void*)values,(void*)k,(void*)v}) check(cudaFree(p));
}
// Compare one combined grid with isolated launches on disjoint, reversed
// page tables. Include partial tiles at the row and causal boundaries.
template<unsigned H=8,unsigned Group=4>
void verify_pair(unsigned boundary, unsigned second) {
    constexpr unsigned K=H/Group,D=128,stride=H*D,pages=128;
    unsigned n=boundary+second;
    auto pos=alloc<Position>(n);
    auto ids=alloc<uint32_t>(pages);
    auto q=alloc<float>(n*stride);
    auto k=alloc<B>(pages*16*K*D);
    auto v=alloc<B>(pages*16*K*D);
    auto packed=alloc<B>(n*stride);
    auto expected=alloc<B>(n*stride);
    auto actual=alloc<B>(n*stride+2);
    for(unsigned i=0;i<pages;++i) ids[i]=pages-i-1;
    for(unsigned i=0;i<n;++i)
        pos[i]=i<boundary ? Position{0,17+i} : Position{pages/2,31+i-boundary};
    for(unsigned i=0;i<n*stride;++i) {
        q[i]=sinf(0.014f*i);
        packed[i]=B(q[i]);
    }
    for(unsigned i=0;i<pages*16*K*D;++i) {
        k[i]=B(cosf(i*0.0103f));
        v[i]=B(sinf(i*0.0391f));
    }
    if (bf16_span_prefill(pos,ids,q,k,v,actual,n,H,K,nullptr,n)!=cudaErrorInvalidValue)
        throw std::runtime_error("accepted empty second span");
    check(bf16_span_prefill(pos,ids,q,k,v,expected,boundary,H,K));
    check(bf16_span_prefill(pos+boundary,ids,q+boundary*stride,k,v,
                             expected+boundary*stride,second,H,K));
    check(bf16_span_prefill(pos,ids,q,k,v,actual,n,H,K,nullptr,boundary));
    check(cudaDeviceSynchronize());
    if(std::memcmp(expected,actual,n*stride*sizeof(B)))
        throw std::runtime_error("combined grid changed causal attention");
    check(bf16_span_prefill(pos,ids,packed,k,v,actual,n,H,K,nullptr,boundary));
    check(cudaDeviceSynchronize());
    if(std::memcmp(expected,actual,n*stride*sizeof(B)))
        throw std::runtime_error("packed queries changed attention");
    // Exercise the scalar fallback with a two-byte offset and guards.
    actual[0]=B(17.f);
    actual[n*stride+1]=B(23.f);
    check(bf16_span_prefill(pos,ids,packed,k,v,actual+1,n,H,K,nullptr,boundary));
    check(cudaDeviceSynchronize());
    if(float(actual[0])!=17.f || float(actual[n*stride+1])!=23.f ||
       std::memcmp(expected,actual+1,n*stride*sizeof(B)))
        throw std::runtime_error("misaligned BF16 output changed attention or guard bytes");
    const unsigned ends[]={boundary,n};
    for (unsigned width:{1u,2u}) {
        check(cudaMemset(actual,0,n*stride*sizeof(B)));
        check(bf16_terminal_attention<D>(pos,ids,packed,k,v,actual,ends[width-1],H,K,ends,width));
        check(cudaDeviceSynchronize());
        for (unsigned r=0;r<n;++r) {
            if (r+1==boundary || (width==2 && r+1==n)) {
                if (std::memcmp(expected+r*stride,actual+r*stride,stride*sizeof(B)))
                    throw std::runtime_error("selected span changed attention");
            } else for (unsigned c=0;c<stride;++c)
                if (float(actual[r*stride+c])!=0)
                    throw std::runtime_error("selected span wrote an unselected row");
        }
    }
    for (unsigned last : {boundary-1,n-1}) {
        check(bf16_span_prefill(pos+last,ids,packed+last*stride,k,v,actual,1,H,K));
        check(cudaDeviceSynchronize());
        if(std::memcmp(expected+last*stride,actual,stride*sizeof(B)))
            throw std::runtime_error("terminal query changed attention");
    }
    for(void* p:{(void*)pos,(void*)ids,(void*)q,(void*)packed,(void*)k,(void*)v,(void*)expected,(void*)actual})
        check(cudaFree(p));
}

// Peer completion must not change the attention reduction on a live row.
template<unsigned Group,unsigned T=1024>
void verify_decode_width() {
    constexpr unsigned K=2,H=Group*K,D=128;
    constexpr size_t capacity=2*split_elements<Group>(K);
    auto pos=alloc<Position>(2);
    auto ids=alloc<uint32_t>(2*T/16);
    auto q=alloc<float>(2*H*D);
    auto key=alloc<float>(2*K*D);
    auto value=alloc<float>(2*K*D);
    auto k=alloc<B>(2*T*K*D);
    auto v=alloc<B>(2*T*K*D);
    auto parts=alloc<float>(capacity);
    auto out=alloc<float>(2*H*D);
    auto single=alloc<float>(2*H*D);
    for(unsigned i=0;i<2*T/16;++i) ids[i]=2*T/16-i-1;
    for(unsigned i=0;i<2*H*D;++i) q[i]=float(B(sinf(i*0.0243f)));
    for(unsigned i=0;i<2*K*D;++i) {
        key[i]=cosf(i*0.013f);
        value[i]=sinf(i*0.051f);
    }
    for(unsigned i=0;i<2*T*K*D;++i) {
        k[i]=B(cosf(i*0.0103f));
        v[i]=B(sinf(i*0.0391f));
    }
    for(unsigned start:{0,127,128,511,512,639,640,767,768,895,896,1023}) {
        pos[0]={0,start};
        pos[1]={T/16,T-1-start};
        check(bf16_split_decode<Group>(pos,ids,q,key,value,k,v,out,K,T,parts,capacity,nullptr,2,
                                bf16_detail::ScalarStore{},DecodeSplit::fixed_eight));
        for(unsigned r=0;r<2;++r)
            check(bf16_split_decode<Group>(pos+r,ids,q+r*H*D,key+r*K*D,value+r*K*D,
                                    k,v,single+r*H*D,K,T,parts,capacity));
        check(cudaDeviceSynchronize());
        if(std::memcmp(out,single,2*H*D*sizeof(float)))
            throw std::runtime_error("decode attention changed with batch width");
    }
    for(auto ptr:{q,key,value,parts,out,single}) check(cudaFree(ptr));
    check(cudaFree(k));
    check(cudaFree(v));
    check(cudaFree(pos));
    check(cudaFree(ids));
}

int main() {
    verify_decode_width<4>();
    verify_decode_width<2>();
    verify_decode_width<4,4096>();
    verify_decode_width<2,4096>();
    verify<128,false,false,true>(4063,33);
    verify_pair<16,2>(1,17);
    verify_pair<16,2>(31,721);
    verify_pair<16,2>(721,31);
    for (unsigned start:{0,15,127,128,255,901})
        verify<128,false,false,true,false,2>(start,35);
    verify_pair(1,17);
    verify_pair(124,119);
    verify_pair(128,192);
    verify_pair(207,64);
    verify_pair(960,960);
    // Eight head groups. Compare 47 and 48 tiles, including both orders
    // of unequal spans with independent, non-aligned starting positions.
    verify_pair<32>(31,720);
    verify_pair<32>(31,721);
    verify_pair<32>(721,31);
    verify_pair<32>(384,384);
    for (unsigned start:{0,15,16,64,127,128,157,256,511,512,901,1023,1024,1152,2047,2048,3072,4094,4095})
    {
        verify<128,false,true,false,true>(start,1);
        verify<128,false,true,false,true,2>(start,1);
    }
    // Cross each 16-key dispatch boundary within a later 128-key span.
    // The preceding cached prefix is deliberately not page aligned.
    for(unsigned end=144;end<=256;end+=16)
        for(unsigned n:{16,17}) verify<128,false,false,true>(end-15,n);
    verify<128,false,false,true>(0,1);
    verify<128,false,false,true>(0,192);
    // The newest span has no visible keys for the first seven rows.
    verify<128,false,false,true>(121,19);
    verify<128,false,false,true>(901,29);
    verify<64>(0,1);
    verify<64>(0,16);
    verify<64>(7,33);
    verify<128>(0,65);
    verify<128>(17,128);
    verify<128>(901,29);
    verify<64,true>(7,33);
    verify<128,true>(0,65);
    verify<128,true>(17,128);
    verify<128,true>(901,29);
    verify<64,true,true>(7,33);
    verify<128,true,true>(0,65);
    verify<128,true,true>(17,128);
    verify<128,true,true>(901,29);
}
