// Check standard RoPE, nonconsecutive KV pages and per-request decode.
#include "../window_rotary.cuh"
#include <muxrt/bf16_span.cuh>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using namespace dense::window;
using muxrt::cuda::Position;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T> T* buffer(size_t count) {
    T* p;
    check(cudaMallocManaged(&p,count*sizeof(T)));
    return p;
}

int main() {
    constexpr unsigned heads=32, h=heads*64, span=256, n=4*span;
    auto pos=buffer<Position>(n);
    auto pages=buffer<unsigned>(n/16);
    auto table=buffer<float2>(span*64);
    auto input=buffer<B>(n*3*h);
    auto query=buffer<B>(n*h), keys=buffer<B>(n*h), values=buffer<B>(n*h);
    auto out=buffer<B>(n*h), last=buffer<B>(4*h), result=buffer<B>(4*h);
    auto ends=buffer<Position>(4);
    std::mt19937 rng(7303);
    std::uniform_real_distribution<float> value(-1.f,1.f);
    std::iota(pages,pages+n/16,0);
    std::shuffle(pages,pages+n/16,rng);
    for (unsigned i=0;i<n;++i) pos[i]={i/span*(span/16),i%span};
    for (unsigned i=0;i<n*3*h;++i) input[i]=B(value(rng));
    coefficients<<<span,64>>>(130000.f,table);
    append_mha64<<<dim3(n,heads),32>>>(input,query,pos,table,pages,keys,values);
    check(cudaDeviceSynchronize());
    auto slot=[&](unsigned i){return pages[i/16]*16+i%16;};
    for (unsigned i=0;i<n;++i) {
        for (unsigned j=0;j<h;++j) {
            auto src=input+i*3*h+j;
            auto cs=table[i%span*64+2*(j%32)];
            float sign=j%64<32 ? -1.f : 1.f;
            auto rotate=[&](const B* row) {
                return float(B(std::fma(cs.x,float(*row),sign*cs.y*float(row[j%64<32 ? 32 : -32]))));
            };
            if (float(query[i*h+j])!=rotate(src) || float(keys[slot(i)*h+j])!=rotate(src+h)
                || float(values[slot(i)*h+j])!=float(src[2*h]))
                throw std::runtime_error("wrong rotary or page mapping");
        }
    }
    constexpr unsigned lengths[]={1,16,33,254};
    for(unsigned i=0;i<4;++i) {
        const unsigned start=i*span, end=start+lengths[i]-1;
        ends[i]=pos[end];
        std::copy_n(query+end*h,h,last+i*h);
    }
    for(unsigned i=0;i<4;++i) {
        unsigned base=i*span;
        check(muxrt::cuda::bf16_mha64(pos+base,pages,query+base*h,keys,values,out+base*h,lengths[i],heads));
    }
    check(muxrt::cuda::bf16_mha64<true>(ends,pages,last,keys,values,result,4,heads));
    check(cudaDeviceSynchronize());
    // Compare all channels with the one-warp schedule. Start in the
    // middle of a page and leave entire warps inactive in the last block.
    auto shared=buffer<B>(span*h);
    auto reference=buffer<B>(span*h);
    for (unsigned count:{33u,65u,143u,225u}) {
        const unsigned base=2*span+7;
        auto run=[&](B* dst,unsigned sms) {
            check(muxrt::cuda::bf16_mha64(pos+base,pages,query+base*h,keys,values,
                                          dst,count,heads,nullptr,sms));
        };
        run(reference,0);
        for (unsigned width:{2u,4u}) {
            const unsigned sms=(count/16)*heads/(4*width);
            if (muxrt::cuda::mha64_tiles(count,heads,sms)!=width)
                throw std::runtime_error("wrong MHA64 tile grouping");
            check(cudaMemset(shared,0xff,span*h*sizeof(B)));
            run(shared,sms);
            check(cudaDeviceSynchronize());
            if (std::memcmp(reference,shared,count*h*sizeof(B)))
                throw std::runtime_error("shared KV changed MHA64 output");
            for (unsigned i=count*h;i<span*h;++i)
                if (!std::isnan(float(shared[i])))
                    throw std::runtime_error("MHA64 wrote beyond the last query");
        }
    }
    check(cudaFree(shared));
    check(cudaFree(reference));
    // Pack unequal prefixes starting mid-page into adjacent rows.
    auto packed=buffer<Position>(n);
    auto inputs=buffer<B>(n*h), baseline=buffer<B>(n*h), batch=buffer<B>(n*h);
    int sms=0;
    check(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,0));
    for (unsigned width:{2u,3u,4u}) for (unsigned cap:{17u,65u,129u,249u}) {
        unsigned cuts[4]={},total=0;
        for (unsigned i=0;i<width;++i) {
            unsigned begin=i*span+7, len=cap-i*5;
            std::copy_n(pos+begin,len,packed+total);
            std::copy_n(query+begin*h,len*h,inputs+total*h);
            cuts[i]=(total+=len);
        }
        auto run=[&](bool grouped,unsigned sm) {
            if (grouped) return check(muxrt::cuda::bf16_mha64_batch(packed,pages,inputs,
                keys,values,batch,total,heads,cuts,width,nullptr,sm));
            for (unsigned i=0,base=0;i<width;base=cuts[i++])
                check(muxrt::cuda::bf16_mha64(packed+base,pages,inputs+base*h,keys,values,
                    baseline+base*h,cuts[i]-base,heads,nullptr,sm));
        };
        run(false,0);
        for (unsigned sm:{0u,unsigned(sms),total/16*heads/8,1u}) {
            check(cudaMemset(batch,0xff,n*h*sizeof(B)));
            run(true,sm);
            check(cudaDeviceSynchronize());
            if (std::memcmp(batch,baseline,total*h*sizeof(B)))
                throw std::runtime_error("packed attention changed output");
            for (unsigned i=total*h;i<n*h;++i)
                if (!std::isnan(float(batch[i])))
                    throw std::runtime_error("packed attention wrote past the batch");
        }
        auto terminal=[&] {
            return muxrt::cuda::bf16_terminal_attention<64>(packed,pages,inputs,keys,values,
                batch,total,heads,heads,cuts,width);
        };
        check(cudaMemset(batch,0xff,n*h*sizeof(B)));
        check(terminal());
        check(cudaDeviceSynchronize());
        for (unsigned r=0;r<n;++r) {
            if (std::find(cuts,cuts+width,r+1)!=cuts+width) {
                if (std::memcmp(batch+r*h,baseline+r*h,h*sizeof(B)))
                    throw std::runtime_error("terminal MHA changed result");
            } else for (unsigned j=0;j<h;++j)
                if (!std::isnan(float(batch[r*h+j])))
                    throw std::runtime_error("terminal MHA modified unrelated row");
        }
        if (std::getenv("MUXRT_BENCH_MHA")) {
            cudaEvent_t a,b;
            check(cudaEventCreate(&a));
            check(cudaEventCreate(&b));
            float us[2]={};
            for (bool grouped:{false,true,true,false}) {
                for(int i=0;i<10;++i) run(grouped,sms);
                check(cudaEventRecord(a));
                for(int i=0;i<100;++i) run(grouped,sms);
                check(cudaEventRecord(b));
                check(cudaEventSynchronize(b));
                float ms=0;
                check(cudaEventElapsedTime(&ms,a,b));
                us[grouped]+=ms*5;
            }
            printf("%u x %u separate %.3f us packed %.3f us\n",width,cap,us[0],us[1]);
            check(cudaEventDestroy(a));
            check(cudaEventDestroy(b));
        }
        cuts[0]=cuts[1];
        if (terminal()!=cudaErrorInvalidValue)
            throw std::runtime_error("accepted empty terminal range");
        if (muxrt::cuda::bf16_mha64_batch(packed,pages,inputs,keys,values,batch,total,
                heads,cuts,width)!=cudaErrorInvalidValue)
            throw std::runtime_error("accepted empty sequence");
    }
    check(cudaFree(packed));
    check(cudaFree(inputs));
    check(cudaFree(baseline));
    check(cudaFree(batch));
    // Compare the BF16 outputs to an independent double-precision
    // reference and to the same kernel without probability correction.
    auto coarse=buffer<B>(n*h);
    for (unsigned i=0;i<4;++i) {
        const unsigned start=i*span;
        muxrt::cuda::bf16_detail::forward<64,1,false,true,true,false,B>
            <<<dim3(heads,(lengths[i]+15)/16),32>>>(
                pos+start,pages,query+start*h,keys,values,coarse+start*h,lengths[i],heads);
    }
    check(cudaDeviceSynchronize());
    double worst=0,squared=0,uncorrected=0;
    unsigned samples=0;
    for (unsigned i=0;i<4;++i) {
        const unsigned start=i*span, end=start+lengths[i]-1;
        for(unsigned j=0;j<h;++j)
            if(float(result[i*h+j])!=float(out[end*h+j]))
                throw std::runtime_error("decode differs from causal prefill");
        for(unsigned row=start;row<=end;++row) {
            const unsigned off=(row%heads)*64;
            double sum=0, accum[64]={};
            for(unsigned t=start;t<=row;++t) {
                double dot=0;
                for(unsigned j=0;j<64;++j)
                    dot+=double(float(query[row*h+off+j]))*float(keys[slot(t)*h+off+j]);
                double weight=std::exp(dot/8);
                sum+=weight;
                for(unsigned j=0;j<64;++j)
                    accum[j]+=weight*float(values[slot(t)*h+off+j]);
            }
            for(unsigned j=0;j<64;++j) {
                double err=std::abs(float(out[row*h+off+j])-accum[j]/sum);
                if (!(err<=0.008)) throw std::runtime_error("causal attention error");
                worst=std::max(worst,err);
                double old=float(coarse[row*h+off+j])-accum[j]/sum;
                uncorrected+=old*old;
                squared+=err*err;
                ++samples;
            }
        }
    }
    check(cudaFree(coarse));
    if (!samples || !(squared<uncorrected))
        throw std::runtime_error("probability correction failed to reduce squared error");
    printf("MHA64 %u outputs, RMS error %.9f -> %.9f\n",samples,
           std::sqrt(uncorrected/samples),std::sqrt(squared/samples));
    for (void* p:std::initializer_list<void*>{pos,pages,table,input,query,keys,values,out,last,result,ends})
        check(cudaFree(p));
    printf("MHA64 shuffled pages, max absolute error %.6f\n",worst);
}
