// Compare packed cache writes with a scalar E4M3 reference. Then compare
// attention reads against the same code points expanded to BF16.
#include "hybrid.cuh"
#ifndef MUXRT_EXPERIMENTAL_MATRIX
namespace mixed_moe {
#include "matrix/recurrent.cuh"
#include "matrix/causal.cuh"
#include "matrix/partition.cuh"
#include "matrix/mixer.cuh"
}
#endif
#include <cstring>
#include <type_traits>
#include <iostream>
using namespace mixed_moe;
using F8=__nv_fp8_e4m3;
static_assert(sizeof(F8)==1 && sizeof(B)==2);

static float expand(unsigned code) {
    int exponent=(code>>3)&15;
    float magnitude=std::ldexp(float((exponent?8:0)+(code&7)),exponent?exponent-10:-9);
    return code&128?-magnitude:magnitude;
}

static unsigned encode(float value) {
    unsigned sign=std::signbit(value)?128:0;
    float x=std::abs(value);
    for (unsigned i=0;i<126;++i) {
        float mid=(expand(i)+expand(i+1))*0.5f;
        if (x<mid || (x==mid && !(i&1))) return sign|i;
    }
    return sign|126;
}

template<class T> static void upload(Buffer<T>& d,const std::vector<T>& data) {
    checked(cudaMemcpy(d.data(),data.data(),data.size()*sizeof(T),cudaMemcpyHostToDevice));
}
template<class T> static std::vector<T> readback(const Buffer<T>& d,size_t n) {
    std::vector<T> out(n);
    checked(cudaMemcpy(out.data(),d.data(),n*sizeof(T),cudaMemcpyDeviceToHost));
    return out;
}

template<class T> __global__ void reference_attention(const B* query,const float* raw,const T* keys,const T* values,
                          int length,B* out) {
    int i=threadIdx.x,head=blockIdx.x;
    int kv=(head/8)*256+i;
    float q=float(query[head*256+i]),peak=-CUDART_INF_F,den=0,acc=0;
    for(int t=0;t<length;t++) {
        float score=block_sum<256>(q*float(keys[t*512+kv]))/16.f;
        float next=fmaxf(peak,score),a=expf(peak-next),b=expf(score-next);
        acc=acc*a+b*float(values[t*512+kv]);
        den=den*a+b;
        peak=next;
    }
    float gate=round_bf(sigmoid(round_bf(raw[head*512+256+i])));
    out[head*256+i]=__float2bfloat16(round_bf(acc/den)*gate);
}
template<class T> static void check_tiles(const float* raw,const B* scale,const T* k,const T* v) {
    Buffer<B> q(65*4096),actual(65*4096),expected(65*4096);
    for (unsigned rows:{1u,2u,3u,4u,5u,6u,7u,8u,32u,33u,64u,65u}) {
        const int pos=65-rows;
        rotate_heads<<<dim3(16,rows),256>>>(raw,scale,q.data(),512,pos,1.e7f);
        if (rows>=32) span_attention<<<dim3(16,rows),64>>>(q.data(),raw,k,v,pos+1,actual.data());
        else attention<<<dim3(16,rows),256>>>(q.data(),raw,k,v,pos+1,actual.data());
        for (unsigned i=0;i<rows;++i) {
            rotate_heads<<<16,256>>>(raw+i*8192,scale,q.data(),512,pos+i,1.e7f);
            reference_attention<<<16,256>>>(q.data(),raw+i*8192,k,v,pos+i+1,expected.data()+i*4096);
        }
        size_t count=rows*4096;
        if (std::memcmp(readback(actual,count).data(),readback(expected,count).data(),count*sizeof(B)))
            throw std::runtime_error("causal tile differs from serial attention");
    }
}

// Vary the grant at every step and carry both rings through wraparound.
template<int D> static void check_conv() {
    constexpr unsigned width=256,ring=3*D*width;
    Buffer<B> tiled(ring),serial(ring),taps(4*width),input(tile_rows*width),
              actual(tile_rows*width),expected(tile_rows*width);
    std::vector<B> data(tile_rows*width);
    for (unsigned i=0;i<data.size();++i) data[i]=B((int(i%53)-26)/32.f);
    upload(input,data);
    data.resize(4*width);
    upload(taps,data);
    checked(cudaMemset(tiled.data(),0,ring*sizeof(B)));
    checked(cudaMemset(serial.data(),0,ring*sizeof(B)));
    int pos=0;
    for (unsigned rows=1;rows<=tile_rows;++rows) {
        causal_conv<D><<<1,width>>>(tiled.data(),taps.data(),input.data(),actual.data(),pos,width,rows);
        for (unsigned r=0;r<rows;++r)
            causal_conv<D><<<1,width>>>(serial.data(),taps.data(),input.data()+r*width,
                                        expected.data()+r*width,pos+r,width,1);
        const size_t count=rows*width;
        if (std::memcmp(readback(actual,count).data(),readback(expected,count).data(),count*sizeof(B)) ||
            std::memcmp(readback(tiled,ring).data(),readback(serial,ring).data(),ring*sizeof(B)))
            throw std::runtime_error("causal convolution output or history mismatch");
        pos+=rows;
    }
}

// Frozen single-row reference from before the span-local state optimization.
__global__ void serial_delta(float* state,const B* qkv,const float* a,const float* b,
                           const B* log_rate,const B* bias,const B* scale,const float* z,B* out,unsigned rows) {
    int h=blockIdx.x,i=threadIdx.x,ch=h*128+i;
    __shared__ float q[128],k[128];
    float* col=state+h*16384+i;
    for (unsigned row=0;row<rows;++row) {
        float u=float(qkv[(h/2)*128+i]),v=float(qkv[2048+(h/2)*128+i]);
        float nq=rsqrtf(block_sum<128>(u*u)+1.e-6f);
        float nk=rsqrtf(block_sum<128>(v*v)+1.e-6f);
        q[i]=u*nq*rsqrtf(128.f);
        k[i]=v*nk;
        __syncthreads();
        float r=round_bf(a[h])+float(bias[h]);
        float decay=expf(-expf(float(log_rate[h]))*(fmaxf(r,0.f)+log1pf(expf(-fabsf(r)))));
        float predicted=0;
        for (int j=0;j<128;++j) predicted+=k[j]*(col[128*j]*decay);
        float correction=(float(qkv[4096+ch])-predicted)*round_bf(sigmoid(round_bf(b[h])));
        float value=0;
        for (int j=0;j<128;++j) {
            float next=col[128*j]*decay+k[j]*correction;
            col[128*j]=next;
            value+=q[j]*next;
        }
        value=round_bf(value);
        float norm=rsqrtf(block_sum<128>(value*value)/128+1.e-6f);
        float gate=round_bf(z[ch]);
        out[ch]=__float2bfloat16(round_bf(float(scale[i])*round_bf(value*norm))*sigmoid(gate));
        qkv+=8192; a+=32; b+=32; z+=4096; out+=4096;
    }
}
// Compare every output and the entire FP32 recurrence across changing grants.
static void check_delta() {
    constexpr unsigned matrix=32*128*128;
    Buffer<float> original(matrix),tiled(matrix),serial(matrix),rates(32*grid_rows),biases(32*grid_rows),z(4096*grid_rows);
    Buffer<float> normalized(4096*grid_rows);
    Buffer<B> qkv(8192*grid_rows),params(192),actual(4096*grid_rows),expected(4096*grid_rows);
    unsigned seed=17;
    auto fill=[&](auto& d,size_t n) {
        using T=std::remove_pointer_t<decltype(d.data())>;
        std::vector<T> v(n);
        for (auto& x:v) {
            seed=1664525u*seed+1013904223u;
            x=T(float(seed>>8)/8388608.f-1.f);
        }
        upload(d,v);
    };
    fill(tiled,matrix);
    checked(cudaMemcpy(serial.data(),tiled.data(),matrix*sizeof(float),cudaMemcpyDeviceToDevice));
    checked(cudaMemcpy(original.data(),tiled.data(),matrix*sizeof(float),cudaMemcpyDeviceToDevice));
    fill(params,192);
    for (unsigned rows:{grid_rows,256u,128u,64u,32u,16u,8u,7u,6u,5u,4u,3u,2u,1u}) {
        fill(qkv,8192*rows);
        fill(z,4096*rows);
        fill(rates,32*rows);
        fill(biases,32*rows);
        auto p=params.data();
        for (unsigned i=0;i<rows;++i)
            serial_delta<<<32,128>>>(serial.data(),qkv.data()+8192*i,rates.data()+32*i,
                biases.data()+32*i,p,p+32,p+64,z.data()+4096*i,expected.data()+4096*i,1);
        delta_span<<<32,128>>>(original.data(),qkv.data(),rates.data(),biases.data(),
                                 p,p+32,p+64,z.data(),actual.data(),rows);
        if (std::memcmp(readback(actual,4096*rows).data(),readback(expected,4096*rows).data(),4096*rows*sizeof(B)) ||
            std::memcmp(readback(original,matrix).data(),readback(serial,matrix).data(),matrix*sizeof(float)))
            throw std::runtime_error("original delta span differs from serial recurrence");
        recurrent_span(tiled.data(),qkv.data(),rates.data(),biases.data(),p,p+32,p+64,z.data(),
                       actual.data(),rows,normalized.data());
        size_t n=4096*rows;
        if (std::memcmp(readback(actual,n).data(),readback(expected,n).data(),n*sizeof(B)) ||
            std::memcmp(readback(tiled,matrix).data(),readback(serial,matrix).data(),matrix*sizeof(float)))
            throw std::runtime_error("delta span differs from serial recurrence");
    }
}

// Check all simultaneously live views at the maximum span of each grant.
// Widths below count floats, including for the packed BF16 views.
static void check_workspace() {
    auto slab=std::make_unique<float[]>(512*16384);
    auto updates=std::make_unique<float[]>(512*2048);
    for (unsigned n=1;n<=512;++n) {
        Work w(slab.get(),updates.get(),n);
        if (w.capacity!=n) throw std::runtime_error("short prefill span");
        using Span=std::pair<const void*,size_t>;
        auto stage=[&](std::initializer_list<Span> views) {
            auto address=[](const void* ptr) { return reinterpret_cast<uintptr_t>(ptr); };
            auto end=[&](Span s) { return address(s.first)+s.second*n*sizeof(float); };
            for (auto i=views.begin();i!=views.end();++i) {
                auto begin=address(i->first);
                auto fits=[&](float* base,size_t width) {
                    return address(base)<=begin && end(*i)<=address(base+width*n);
                };
                if (!fits(slab.get(),16384) && !fits(updates.get(),2048))
                    throw std::runtime_error("prefill view out of bounds");
                for (auto j=views.begin();j<i;++j)
                    if (begin<end(*j) && address(j->first)<end(*i))
                        throw std::runtime_error("overlapping live prefill views");
            }
        };
        Span mixed{w.mixed,1024}, gains{w.gains,4}, norm{w.norm,4096};
        Span temp{w.temp,4096}, gated{w.gated,4096}, first{w.first,8192};
        Span scratch{w.scratch,2048}, context{w.context,2048}, recurrent{w.recurrent,2048};
        // Sparse lookup and convolution
        stage({mixed,scratch});
        stage({mixed,first,{w.second,2048}});
        stage({first,temp,{w.second,2048}});
        stage({temp,norm,gated,{w.second,2048}});
        // Mixer and injection
        stage({norm,{w.first,256},{w.bottleneck,128},gains});
        stage({norm,{w.bottleneck,128},{w.second,8192},mixed,gains});
        // Linear attention
        Span z{w.second,4096}, rates{w.third,64};
        stage({mixed,gains,scratch,first,z,rates});
        stage({first,temp,z,rates,gains});
        stage({gated,temp,z,rates,gains});
        stage({gated,z,rates,gains,recurrent,{w.scratch,4096}});
        // Full attention and the two output projections
        stage({mixed,gains,scratch,first,{w.second,512},{w.third,512}});
        stage({first,temp,{w.second,512},{w.third,512},gains});
        stage({first,temp,context,gains});
        for (auto input : {context,recurrent})
            stage({input,{w.scratch,4096},{w.result,2048},gains});
    }
}

// Compare against the separate three-plane projections, including all
// eight-row remainders of the 64-row expansion grid.
static void check_mixer() {
    constexpr unsigned limit=512;
    Buffer<B> weights(516*8192),norm(limit*8192),mid(limit*256),original(limit*256);
    Buffer<B> out(limit*2048),expected(limit*2048);
    Buffer<float> partial(limit*780),down_out(limit*256),up_out(limit*8192);
    Buffer<float> gains(limit*4),reference(limit*4);
    unsigned seed=31;
    auto fill=[&](Buffer<B>& target,size_t size) {
        std::vector<B> v(size);
        for (auto& x:v) {
            seed=1664525u*seed+1013904223u;
            x=B((float(seed>>8)/8388608.f-1.f)/8.f);
        }
        upload(target,v);
    };
    fill(weights,516*8192);
    fill(norm,limit*8192);
    auto p=[&](unsigned first,unsigned n,unsigned k) {
        auto ptr=reinterpret_cast<const uint8_t*>(weights.data()+first*8192);
        return Projection{ptr,nullptr,n,k,Encoding::BF16,1};
    };
    auto down=p(0,256,8192),gate=p(256,4,8192),up=p(260,8192,256);
    for (unsigned rows=128;rows<=limit;rows+=8) {
        matrix<8192,3>(down,norm.data(),down_out.data(),rows);
        matrix<8192,3>(gate,norm.data(),reference.data(),rows);
        shrink_gate<<<rows,256>>>(down_out.data(),original.data(),4);
        matrix<256,1>(up,original.data(),up_out.data(),rows);
        merge_groups<<<dim3(8,rows),256>>>(norm.data(),up_out.data(),expected.data(),2048,4);
        prefill_mix(down,gate,up,norm.data(),partial.data(),mid.data(),gains.data(),out.data(),rows);
        auto compare=[&](auto& a,auto& b,size_t n) {
            if (std::memcmp(readback(a,n).data(),readback(b,n).data(),n*sizeof(*a.data())))
                throw std::runtime_error("mixer mismatch at "+std::to_string(rows)+" rows, "+std::to_string(n)+" elements");
        };
        compare(gains,reference,4*rows);
        compare(mid,original,256*rows);
        compare(out,expected,2048*rows);
    }
}
int main() try {
    check_workspace();
    check_mixer();
    check_delta();
    check_conv<1>();
    check_conv<3>();
    constexpr size_t n=65536;
    Buffer<float> raw(65*8192);
    Buffer<F8> keys(n),values(n);
    std::vector<float> input(n);
    for (unsigned i=0;i<n;++i) {
        uint32_t bits=i<<16;
        std::memcpy(&input[i],&bits,4);
        if (!std::isfinite(input[i])) input[i]=0;
    }
    upload(raw,input);
    cast_bf<<<n/256,256>>>(raw.data(),values.data());
    auto codes=readback(values,n);
    for (size_t i=0;i<n;++i)
        if (codes[i].__x!=encode(input[i])) throw std::runtime_error("E4M3 rounding mismatch");

    constexpr int length=65;
    Buffer<B> scale(256),q(4096),expanded_k(n),expanded_v(n),actual(4096),expected(4096);
    upload(scale,std::vector<B>(256,B(0.125f)));
    std::vector<B> query(4096);
    for (int i=0;i<4096;++i) query[i]=B(std::cos(float(i)));
    upload(q,query);
    input.resize(65*8192);
    for (int i=0;i<int(input.size());++i) input[i]=std::sin(float(i)*0.03125f)*3.f;
    upload(raw,input);
    cast_bf<<<n/256,256>>>(raw.data(),values.data());
    for (int pos=0;pos<length;++pos) {
        rotate_heads<<<2,256>>>(raw.data()+pos*512,scale.data(),keys.data()+pos*512,256,pos,1.e7f);
        rotate_heads<<<2,256>>>(raw.data()+pos*512,scale.data(),expanded_k.data()+pos*512,256,pos,1.e7f);
    }
    auto k=readback(keys,length*512),v=readback(values,length*512);
    auto bf=readback(expanded_k,k.size());
    std::vector<B> value(v.size());
    for (size_t i=0;i<k.size();++i) {
        if (k[i].__x!=encode(float(bf[i]))) throw std::runtime_error("rotated key mismatch");
        bf[i]=B(expand(k[i].__x));
        value[i]=B(expand(v[i].__x));
    }
    upload(expanded_k,bf);
    upload(expanded_v,value);
    for (int rows:{1,7,8,9,15,16,17,63,64,65}) {
        attention<<<16,256>>>(q.data(),raw.data(),keys.data(),values.data(),rows,actual.data());
        reference_attention<<<16,256>>>(q.data(),raw.data(),expanded_k.data(),expanded_v.data(),rows,expected.data());
        if (std::memcmp(readback(actual,4096).data(),readback(expected,4096).data(),4096*sizeof(B)))
            throw std::runtime_error("packed attention mismatch");
    }
    check_tiles(raw.data(),scale.data(),keys.data(),values.data());
    check_tiles(raw.data(),scale.data(),expanded_k.data(),expanded_v.data());
    // At the context limit, compare all 32 tail sizes with the
    // original serial path. Give every position a distinct key/value.
    constexpr int limit=2048;
    Buffer<F8> long_keys(limit*512),long_values(limit*512);
    std::vector<F8> data(limit*512);
    uint32_t state=1;
    for (auto* target:{&long_keys,&long_values}) {
        for (auto& x:data) {
            state=1664525u*state+1013904223u;
            x=F8(float(int(state>>24)-128)/64.f);
        }
        upload(*target,data);
    }
    for (int length=limit-31;length<=limit;++length) {
        attention<<<16,256>>>(q.data(),raw.data(),long_keys.data(),long_values.data(),length,actual.data());
        reference_attention<<<16,256>>>(q.data(),raw.data(),long_keys.data(),long_values.data(),length,expected.data());
        if (std::memcmp(readback(actual,4096).data(),readback(expected,4096).data(),4096*sizeof(B)))
            throw std::runtime_error("original long attention mismatch");
        span_attention<<<16,64>>>(q.data(),raw.data(),long_keys.data(),long_values.data(),length,actual.data());
        if (std::memcmp(readback(actual,4096).data(),readback(expected,4096).data(),4096*sizeof(B)))
            throw std::runtime_error("long attention mismatch at "+std::to_string(length));
    }
    std::cout<<"E4M3 rounding, rotated keys, expanded and tiled causal attention, and recurrent and mixer spans agree\n";
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
