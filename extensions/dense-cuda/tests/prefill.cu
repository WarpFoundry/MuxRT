#include <stdexcept>
#include "../ops.cuh"
#include "../prefill_tuning.cuh"
#include <muxrt/greedy.cuh>
#include <algorithm>
#include <cassert>
#include <cstring>
#include <cstdio>
#include <vector>

using namespace dense;
using muxrt::cuda::greedy::Choice;
using muxrt::cuda::greedy::argmax;

template<typename T>
T* managed(size_t n) {
    T* ptr;
    check(cudaMallocManaged(&ptr, n*sizeof(T)));
    return ptr;
}

__global__ void pairs(Weight* output) {
    unsigned i = blockIdx.x*blockDim.x + threadIdx.x;
    const unsigned result = expand_pair(__byte_perm(i,0x43,0x4140));
    memcpy(output+2*i,&result,sizeof(result));
}

// Same output with deliberately different work on a nondefault stream.
__global__ void delayed_write(unsigned* result, unsigned cycles) {
    const auto start=clock64();
    while (clock64()-start<cycles) {}
    *result=17;
}

void verify_stream_selection() {
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    auto result=managed<unsigned>(1);
    muxrt::cuda::KernelPairTuning<2,1> pairs;
    for (unsigned bucket:{0u,1u}) {
        assert(!pairs.prefers_primary(0,bucket));
        pairs.begin();
        for (int i=0;i<6;++i)
            pairs.run(0,bucket,[&](bool primary){
                delayed_write<<<1,1,0,stream>>>(result,primary==bool(bucket) ? 0 : 1000000);
            },stream);
        check(cudaStreamSynchronize(stream));
        pairs.finish();
        assert(pairs.prefers_primary(0,bucket)==bool(bucket));
        assert(*result==17);
    }
    pairs.begin();
    for (unsigned bucket:{0u,1u})
        pairs.run(0,bucket,[&](bool primary){ assert(primary==bool(bucket)); },stream);
    // Abandon the preceding turn. Only completed uses of bucket 0
    // should expire it, independently of layer count.
    for (unsigned turn=0;turn<64;++turn) {
        pairs.begin();
        for (int j=0;j<8;++j)
            pairs.run(0,0,[](bool primary){ assert(!primary); },stream);
        pairs.finish();
    }
    for (unsigned launches:{4u,6u}) {
        pairs.begin();
        for (unsigned j=0;j<launches;++j)
            pairs.run(0,0,[&](bool primary){
                assert(primary==bool(j%2));
                delayed_write<<<1,1,0,stream>>>(result,primary ? 0 : 1000000);
            },stream);
        pairs.run(0,1,[](bool primary){ assert(primary); },stream);
        check(cudaStreamSynchronize(stream));
        pairs.finish();
        assert(pairs.prefers_primary(0,0)==(launches==6));
    }
    pairs.begin();
    pairs.run(0,0,[](bool primary){ assert(primary); },stream);
    pairs.finish();
    muxrt::cuda::KernelTuning<1,1,3> triple;
    for (unsigned launches:{8u,9u}) {
        triple.begin();
        for (unsigned j=0;j<launches;++j)
            triple.run(0,0,[&](unsigned v) {
                assert(v==j%3);
                delayed_write<<<1,1,0,stream>>>(result,v==2 ? 0 : 1000000);
            },stream);
        check(cudaStreamSynchronize(stream));
        triple.finish();
    }
    triple.begin();
    triple.run(0,0,[](unsigned v){ assert(v==2); },stream);
    triple.finish();
    check(cudaFree(result));
    check(cudaStreamDestroy(stream));
}

void verify_tuning() {
    for (unsigned n=1;n<=512;++n)
        assert(half_tile(n)==(n>32 && (n+15)/16<2*((n+31)/32)));
    PrefillTuning<512> tuning;
    auto pass = [&](unsigned n, Site site, int layers) {
        tuning.begin();
        std::vector<bool> choices;
        for (int i=0;i<layers;++i) {
            tuning.run(site,n,[&](bool four) { choices.push_back(four); });
        }
        check(cudaDeviceSynchronize());
        tuning.finish();
        return choices;
    };
    const std::vector<bool> probes{true,false,true,false,true,false};
    // Neither an abandoned turn nor an incomplete sample can populate a bucket.
    tuning.begin();
    for (int i=0;i<6;++i) tuning.run(Site::Qkv,33,[](bool){});
    assert(pass(33,Site::Qkv,2)==std::vector<bool>({true,false}));
    assert(pass(33,Site::Qkv,6)==probes);
    const auto cached=pass(64,Site::Qkv,8);
    assert(std::all_of(cached.begin(),cached.end(),[&](bool v){return v==cached.front();}));
    assert(pass(65,Site::Qkv,6)==probes);
    assert(pass(33,Site::Down,6)==probes);
    assert(pass(512,Site::GateUp,6)==probes);

    // Five full layers and one trimmed layer cannot form a timing pair.
    tuning.begin();
    for (int i=0;i<5;++i) tuning.run(Site::Output,128,[](bool){});
    tuning.run(Site::Output,32,[](bool primary){ assert(primary); });
    check(cudaDeviceSynchronize());
    tuning.finish();
    assert(pass(128,Site::Output,6)==probes);
    assert(pass(32,Site::Output,6)==probes);
}

void verify_gate() {
    constexpr unsigned h=256, inner=512, rows=512;
    auto x=managed<float>(rows*h);
    auto scratch=managed<Weight>(2*rows*h);
    auto gate=managed<float>(rows*inner);
    auto up=managed<float>(rows*inner);
    auto expected=managed<Weight>(2*rows*inner);
    auto actual=managed<Weight>(2*rows*inner);
    auto codes=managed<signed char>(2*inner*h);
    auto scales=managed<float>(2*inner);
    for (unsigned i=0;i<rows*h;++i) x[i]=sinf(i*0.037f);
    for (unsigned i=0;i<2*inner*h;++i) codes[i]=int((i*71+i/h*13)%251)-125;
    for (unsigned i=0;i<2*inner;++i) scales[i]=(i%37+1)*0.00019f;
    Projections pair{{nullptr,gate,inner,codes,scales},
                     {nullptr,up,inner,codes+inner*h,scales+inner},{}};
    for (unsigned n:{17u,32u,33u,127u,256u,511u}) {
        unsigned padded=(n+31)/32*32*inner;
        linear(pair,x,h,n,false,scratch);
        swiglu<<<n*inner/256,256>>>(gate,up,n*inner);
        split<true,true><<<padded/256,256>>>(gate,expected,n*inner,padded);
        for (bool four:{false,true}) {
            check(cudaMemset(actual,0xff,2*padded*sizeof(Weight)));
            channel::launch<true>(pair,scratch,h,n,false,four,actual);
            check(cudaDeviceSynchronize());
            if (std::memcmp(expected,actual,2*padded*sizeof(Weight)))
                throw std::runtime_error("fused gate changed packed activation");
        }
    }
    auto weights=managed<Weight>(3*inner*h);
    auto ref=managed<float>(rows*h);
    auto result=managed<float>(rows*h);
    for (unsigned i=0;i<3*inner*h;++i) weights[i]=sinf(i*0.013f)*0.03f;
    pair={{weights,gate,inner},{weights+inner*h,up,inner},{}};
    for (unsigned n:{17u,31u,32u,33u,48u,49u,65u,129u,144u,145u,511u,512u}) for (bool correct:{false,true}) {
        const unsigned padded=(n+31)/32*32*inner;
        std::copy(x,x+rows*h,ref);
        std::copy(x,x+rows*h,result);
        linear(pair,x,h,n,false,scratch,correct);
        swiglu<<<n*inner/256,256>>>(gate,up,n*inner);
        Projections down{{weights+2*inner*h,ref,h},{},{}};
        linear(down,gate,inner,n,true,expected,correct);
        down.first.output=result;
        check(cudaMemset(actual,0xff,2*padded*sizeof(Weight)));
        auto dispatch=[&](Site,Projections,auto launch) {
            launch(correct && half_tile(n) ? PrefillVariant::Wide : PrefillVariant::Standard);
        };
        if (correct) bf16_mlp<true>(pair,down,scratch,actual,h,inner,n,dispatch);
        else bf16_mlp<false>(pair,down,scratch,actual,h,inner,n,dispatch);
        check(cudaDeviceSynchronize());
        if (std::memcmp(expected,actual,(1+correct)*padded*sizeof(Weight)) ||
            std::memcmp(ref,result,rows*h*sizeof(float)))
            throw std::runtime_error("fused BF16 MLP changed activation or residual");
    }
    check(cudaFree(weights)); check(cudaFree(ref)); check(cudaFree(result));
    for (void* ptr:{(void*)x,(void*)scratch,(void*)gate,(void*)up,(void*)expected,
                   (void*)actual,(void*)codes,(void*)scales}) check(cudaFree(ptr));
}

template<unsigned D,unsigned H,unsigned K>
void attention_columns() {
    using namespace muxrt::cuda;
    constexpr unsigned rows=96, width=D*H;
    auto pos=managed<Position>(rows);
    auto pages=managed<unsigned>(rows/16);
    auto q=managed<float>(rows*width);
    auto k=managed<float>(rows*K*D),v=managed<float>(rows*K*D);
    auto keys=managed<B>(rows*K*D),values=managed<B>(rows*K*D);
    auto out=managed<float>(rows*width);
    auto ref=managed<B>(rows*width+1),actual=managed<B>(rows*width+1);
    for (unsigned i=0;i<rows;++i) pos[i]={0,i};
    for (unsigned i=0;i<rows/16;++i) pages[i]=rows/16-1-i;
    for (unsigned i=0;i<rows*width;++i) q[i]=float(sin(0.31*i));
    for (unsigned i=0;i<rows*K*D;++i) {
        k[i]=float(cos(0.77*i));
        v[i]=float(sin(0.13*i));
    }
    AttentionPlan plan;
    check(plan.prepare<D,B,AttentionColumns>(H,K,16));
    for (unsigned n:{17u,31u,32u,33u,63u,65u}) {
        const unsigned size=n*width,padded=(n+31)/32*32*width;
        check(cudaMemset(actual,0xff,(padded+1)*sizeof(B)));
        check(cudaMemset(ref,0xff,(padded+1)*sizeof(B)));
        check(planned_attention<D>(pos,pages,16,q,k,v,keys,values,out,n,H,K,nullptr,{}));
        split<packed(width),false><<<padded/256,256>>>(out,ref,size,padded);
        AttentionColumns dest{actual,size,padded-size,packed(width)};
        check(planned_attention<D>(pos,pages,16,q,k,v,keys,values,dest,n,H,K,nullptr,plan));
        check(cudaDeviceSynchronize());
        if (std::memcmp(actual,ref,(padded+1)*sizeof(B)))
            throw std::runtime_error("direct attention changed columns, padding or guard");
    }
    check(cudaFree(pos)); check(cudaFree(pages));
    for (auto ptr:{q,k,v,out}) check(cudaFree(ptr));
    for (auto ptr:{keys,values,ref,actual}) check(cudaFree(ptr));
}

void four_inputs(unsigned width) {
    constexpr unsigned channels=101, elements=4*channels+1;
    auto input=managed<float>(4*width);
    auto normalized=managed<float>(4*width);
    auto norm=managed<Weight>(width);
    auto weights=managed<Weight>(channels*width);
    auto actual=managed<float>(elements),expected=managed<float>(elements);
    for (unsigned i=0;i<4*width;++i) input[i]=float(sin(0.34*i));
    for (unsigned i=0;i<width;++i) norm[i]=float(cos(0.72*i));
    for (unsigned i=0;i<channels*width;++i) weights[i]=float(cos(0.16*i));
    auto group=[&](float* y) {
        return Projections{{weights,y,49},{weights+49*width,y+4*49,32},
                           {weights+81*width,y+4*81,20}};
    };
    constexpr float eps=1e-5f;
    std::fill(actual,actual+elements,-0.5f);
    std::fill(expected,expected+elements,-0.5f);
    normalize(input,norm,normalized,width,4,eps);
    linear(group(expected),normalized,width,4);
    if (!normalized_four(group(actual),input,norm,normalized,width,4,eps))
        throw std::runtime_error("expected four-way projection");
    check(cudaDeviceSynchronize());
    if (memcmp(expected,actual,sizeof(float)*elements))
        throw std::runtime_error("four-way output or guard changed");
    // Compare the fused four-way path with independently rounded input
    // and projection output. The extra element remains a guard.
    normalize(input,norm,normalized,width,4,eps);
    check(cudaDeviceSynchronize());
    for (unsigned i=0;i<4*width;++i) normalized[i]=float(B(normalized[i]));
    linear(group(expected),normalized,width,4);
    auto rounded=group(actual);
    rounded.bf16_activations=true;
    if (!normalized_four(rounded,input,norm,normalized,width,4,eps))
        throw std::runtime_error("expected BF16 four-way projection");
    check(cudaDeviceSynchronize());
    for (unsigned i=0;i<elements-1;++i) expected[i]=float(B(expected[i]));
    if (memcmp(expected,actual,sizeof(float)*elements))
        throw std::runtime_error("BF16 projection rounding changed");
    auto mixed=group(actual);
    mixed.second.codes=reinterpret_cast<const signed char*>(weights);
    if (normalized_four(mixed,input,norm,normalized,width,4,eps) ||
        normalized_four(group(actual),input,norm,normalized,width,3,eps) ||
        normalized_four(group(actual),input,norm,normalized+1,width,4,eps) ||
        normalized_four(group(actual),input,norm,normalized,256,4,eps))
        throw std::runtime_error("unsupported four-way input");
    for (auto ptr:{input,normalized,actual,expected}) check(cudaFree(ptr));
    check(cudaFree(norm)); check(cudaFree(weights));
}

void residual_precision() {
    constexpr unsigned width=256, channels=128;
    auto input=managed<float>(32*width);
    auto weights=managed<B>(channels*width);
    auto scratch=managed<B>(32*width);
    auto result=managed<float>(32*channels);
    std::fill(weights,weights+channels*width,B(0.f));
    for (unsigned i=0;i<channels;++i) weights[i*width]=B(1.f);
    std::fill(input,input+32*width,0.00392f);
    // The two operands round independently. Rounding their sum before
    // normalization would lose the low bits of this particular example.
    const float initial=1.003f;
    const float sum=float(B(initial))+float(B(input[0]));
    assert(float(B(sum))!=sum);
    for (unsigned rows : {1u,4u,32u}) {
        std::fill(result,result+32*channels,initial);
        Projections projection{{weights,result,channels},{},{},true};
        linear(projection,input,width,rows,true,scratch,false);
        check(cudaDeviceSynchronize());
        for (unsigned i=0;i<32*channels;++i)
            assert(result[i]==(i<rows*channels ? sum : initial));
    }
    check(cudaFree(input)); check(cudaFree(weights));
    check(cudaFree(scratch)); check(cudaFree(result));
}

int main() {
    residual_precision();
    for (unsigned width:{64,257,576,896,1152,1600}) four_inputs(width);
    attention_columns<64,9,3>();
    attention_columns<64,8,8>();
    attention_columns<128,8,2>();
    attention_columns<128,8,4>();
    verify_gate();
    verify_tuning();
    verify_stream_selection();
    auto expanded = managed<Weight>(65536*2);
    pairs<<<256,256>>>(expanded);
    check(cudaDeviceSynchronize());
    for (unsigned i=0; i<65536; ++i) {
        for (unsigned lane=0; lane<2; ++lane) {
            int byte = (i>>(8*lane))&255;
            if (__bfloat162float(expanded[2*i+lane]) != float(byte<128 ? byte : byte-256))
                throw std::runtime_error("incorrect signed byte expansion");
        }
    }
    check(cudaFree(expanded));
    constexpr unsigned out=128, count=257;
    double error = 0;
    for (unsigned in : {576u,1024u}) {
        auto scratch = managed<Weight>(512*in);
        auto w = managed<Weight>(in*out);
        auto x = managed<float>(in*count);
        auto y = managed<float>(out*count);
        std::vector<float> reference(in*out);
        for (unsigned i=0; i<in*out; ++i) {
            w[i] = __float2bfloat16(float(sin(1.7*i)));
            reference[i] = __bfloat162float(w[i]);
        }
        for (unsigned i=0; i<in*count; ++i) x[i] = float(cos(i*0.731));
        if (packed(in)) pack<<<in*out/256,256>>>(w);
        check(cudaDeviceSynchronize());
        for (unsigned n : {17u,63u,64u,65u,256u}) {
            for (bool residual : {false,true}) {
                std::fill(y,y+out*count,-0.25f);
                linear(w,x,y,in,out,n,residual,scratch);
                check(cudaDeviceSynchronize());
                for (unsigned i=0; i<out*count; ++i) {
                    if (i>=out*n) {
                        if (y[i]!=-0.25f) throw std::runtime_error("tail overwritten");
                        continue;
                    }
                    double want = residual ? -0.25 : 0;
                    for (unsigned j=0; j<in; ++j)
                        want += double(x[i/out*in+j])*reference[i%out*in+j];
                    double diff = fabs(y[i]-want);
                    if (!(diff<0.002)) throw std::runtime_error("incorrect tensor projection");
                    error = fmax(error,diff);
                }
            }
        }
        // Each projection keeps its own base pointer and channel stride.
        auto triple=managed<float>(3*out*count);
        for (unsigned n : {33u,48u,65u,144u,240u}) {
            Projections group{{w,triple,out},{w,triple+out*count,out},{w,triple+2*out*count,out}};
            std::fill(triple,triple+3*out*count,-0.25f);
            linear(group,x,in,n,true,scratch);
            check(cudaDeviceSynchronize());
            std::vector<float> expected(triple,triple+3*out*count);
            std::fill(triple,triple+3*out*count,-0.25f);
            linear(group,x,in,n,true,scratch,true,PrefillVariant::Wide);
            check(cudaDeviceSynchronize());
            if (std::memcmp(expected.data(),triple,expected.size()*sizeof(float)))
                throw std::runtime_error("wide grouped projection changed output or tail");
        }
        // Paged BF16 attention returns exactly representable inputs. Verify
        // skipping the correction plane even when tuning chose wide tiles.
        auto rounded=managed<float>(in*count);
        for (unsigned i=0; i<in*count; ++i)
            rounded[i]=__bfloat162float(__float2bfloat16(x[i]));
        for (unsigned n : {17u,33u,63u,65u,144u,240u}) {
            Projections single{{w,y,out},{},{}};
            std::fill(y,y+out*count,-0.25f);
            linear(single,rounded,in,n,true,scratch,false);
            check(cudaDeviceSynchronize());
            std::vector<float> expected(y,y+out*count);
            for (auto variant : {PrefillVariant::Standard,PrefillVariant::Wide}) {
                std::fill(y,y+out*count,-0.25f);
                linear(single,rounded,in,n,true,scratch,true,variant);
                check(cudaDeviceSynchronize());
                if (std::memcmp(expected.data(),y,expected.size()*sizeof(float)))
                    throw std::runtime_error("BF16 correction changed projection or tail");
            }
        }
        check(cudaFree(rounded));
        check(cudaFree(triple));
        // Compare the two narrow outputs with slices of the wider one.
        auto k = managed<float>(64*count), v = managed<float>(64*count);
        for (unsigned n : {1u,2u,13u,16u,17u,129u,256u}) {
            linear({{w,y,out},{w,k,64},{w+64*in,v,64}}, x,in,n,false,scratch);
            check(cudaDeviceSynchronize());
            for (unsigned t=0; t<n; ++t)
                for (unsigned d=0; d<64; ++d)
                    if (k[t*64+d] != y[t*out+d] || v[t*64+d] != y[t*out+64+d])
                        throw std::runtime_error("grouped projection mismatch");
        }
        auto codes = managed<signed char>(in*out);
        auto scales = managed<float>(out);
        for (unsigned i=0; i<in*out; ++i)
            codes[i] = int((i*13+i/in*23)%256)-128;
        for (unsigned r=0; r<out; ++r) scales[r] = (r+1)/16384.f;
        if (packed(in)) pack<<<in*out/256,256>>>(codes);
        check(cudaDeviceSynchronize());
        for (unsigned n : {1u,2u,13u,16u,17u,31u,32u,33u,65u,256u}) {
            std::fill(y,y+out*count,-0.25f);
            std::fill(k,k+64*count,-0.25f);
            std::fill(v,v+64*count,-0.25f);
            Projections group{{nullptr,y,out,codes,scales},{nullptr,k,64,codes,scales},
                               {nullptr,v,64,codes+64*in,scales+64}};
            linear(group,x,in,n,true,scratch);
            check(cudaDeviceSynchronize());
            if (n>scalar_limit) {
                std::vector<float> reference(y,y+out*count);
                std::fill(y,y+out*count,-0.25f);
                std::fill(k,k+64*count,-0.25f);
                std::fill(v,v+64*count,-0.25f);
                linear(group,x,in,n,true,scratch,true,PrefillVariant::FourWarps);
                check(cudaDeviceSynchronize());
                if (std::memcmp(reference.data(),y,reference.size()*sizeof(float)))
                    throw std::runtime_error("warp count changed W8 output");
            }
            for (unsigned i=0; i<out*count; ++i) {
                unsigned r=i%out, t=i/out;
                double want = -0.25;
                if (t<n) {
                    for (unsigned j=0; j<in; ++j) {
                        int code = int(((r*in+j)*13+r*23)%256)-128;
                        want += double(x[t*in+j])*code*scales[r];
                    }
                }
                float part = (r<64 ? k : v)[t*64+r%64];
                if (!(fabs(y[i]-want)<0.003) || part!=y[i])
                    throw std::runtime_error("incorrect W8 projection");
            }
        }
        check(cudaFree(codes)); check(cudaFree(scales));
        check(cudaFree(k)); check(cudaFree(v));
        check(cudaFree(scratch));
        check(cudaFree(x)); check(cudaFree(y)); check(cudaFree(w));
    }
    // The specialized streaming kernels must reproduce the generic
    // packed single-token reduction exactly, including residual writes.
    for (unsigned in : {2560u,4096u,9728u}) {
        auto codes = managed<signed char>(in*out);
        auto scales = managed<float>(out);
        auto x = managed<float>(in);
        auto y = managed<float>(out);
        auto ref = managed<float>(out);
        for (unsigned i=0; i<in*out; ++i) codes[i] = int((i*17+i/in)%256)-128;
        for (unsigned i=0; i<in; ++i) x[i] = float(sin(0.17*i));
        for (unsigned i=0; i<out; ++i) {
            scales[i] = float(i+1)/8192;
            y[i] = ref[i] = 0.25f;
        }
        Projections group{{nullptr,y,out,codes,scales},{},{}};
        linear(group,x,in,1,true);
        group.first.output=ref;
        project<1,true,true><<<out/4,dim3(32,4)>>>(group,x,in,true);
        check(cudaDeviceSynchronize());
        for (unsigned i=0; i<out; ++i)
            if (y[i]!=ref[i]) throw std::runtime_error("streaming W8 projection changed");
        check(cudaFree(x)); check(cudaFree(y)); check(cudaFree(ref));
        check(cudaFree(codes)); check(cudaFree(scales));
    }
    constexpr unsigned size = 151936;
    auto scores = managed<float>(2*size);
    auto pick = managed<Choice>(2);
    for (float best : {-23.f, 0.f, 42.f, INFINITY}) {
        std::fill(scores,scores+size,-INFINITY);
        scores[size-1] = best;
        scores[32767] = -0.f == best ? -0.f : best;
        *pick = 0;
        argmax<<<128,256>>>(scores,size,pick);
        check(cudaDeviceSynchronize());
        if (~unsigned(*pick) != 32767) throw std::runtime_error("incorrect greedy token");
        std::fill(scores+size,scores+2*size,-INFINITY);
        scores[size+32768]=scores[2*size-1]=best;
        pick[0]=pick[1]=0;
        argmax<<<dim3(128,2),256>>>(scores,size,pick);
        check(cudaDeviceSynchronize());
        if (~unsigned(pick[0])!=32767 || ~unsigned(pick[1])!=32768)
            throw std::runtime_error("cross-row greedy selection");
    }
    check(cudaFree(scores)); check(cudaFree(pick));
    printf("tensor projection max absolute error %.9g, greedy ties passed\n",error);
}
