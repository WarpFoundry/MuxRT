// Scalar cross-check of a full routed block using original embedding rows.
// Inject a host allocation failure without exhausting system memory.
// Limit the overload to the packed byte pages used by this test binary.
#include "projection.cuh"
namespace mixed_moe {
static int fail_page=-1;
static int page_calls=0;
static cudaError_t cudaMallocHost(uint8_t** data,size_t bytes) {
    if (page_calls++==fail_page) return cudaErrorMemoryAllocation;
    return ::cudaMallocHost(data,bytes);
}
}
#include "experts.cuh"
#include <iostream>
#include <cstring>
#include <set>
using namespace mixed_moe;
using Vec=std::vector<float>;

// Test every FP4 nibble in all four vector positions against the scalar
// BF16 path, including both signs of zero and subnormal block scales.
__global__ void product_errors(unsigned* failed) {
    unsigned code=threadIdx.x,scale=blockIdx.x;
    if ((scale&127)==127) return; // reserved E4M3 encodings
    alignas(2) uint8_t packed[2]={uint8_t(code*17),uint8_t(code*17)};
    uint8_t block=scale;
    Projection p{packed,&block,1,16,Encoding::NVFP4,1.f};
    auto v=weight_quad<Encoding::NVFP4>(p,0);
    auto grouped=weight_quad<Encoding::NVFP4,true>(p,0);
    unsigned ref=__float_as_uint(float(__float2bfloat16(e2m1(code)*e4m3(block))));
    if (__float_as_uint(grouped.x)!=ref || __float_as_uint(grouped.y)!=ref ||
        __float_as_uint(grouped.z)!=ref || __float_as_uint(grouped.w)!=ref) atomicAdd(failed,1u);
    if (__float_as_uint(v.x)!=ref || __float_as_uint(v.y)!=ref ||
        __float_as_uint(v.z)!=ref || __float_as_uint(v.w)!=ref) atomicAdd(failed,1u);
}
// Compare with the previous arithmetic independently of projection layout.
// Cover every BF16 activation and E4M3 code at every block-scale byte.
__global__ void scale_errors(unsigned* failed) {
    unsigned raw=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned biased=blockIdx.y;
    float x=raw<65536 ? float(__ushort_as_bfloat16(static_cast<unsigned short>(raw)))
                      : e4m3(static_cast<uint8_t>(raw-65536));
    float ref=ldexpf(x,int(biased)-127);
    float got=mx_scale(x,biased);
    if (__float_as_uint(ref)!=__float_as_uint(got) && !(isnan(ref) && isnan(got)))
        atomicAdd(failed,1u);
}
static void check_scales() {
    Buffer<unsigned> failed(1);
    checked(cudaMemset(failed.data(),0,sizeof(unsigned)));
    scale_errors<<<dim3(257,256),256>>>(failed.data());
    checked(cudaGetLastError());
    unsigned errors;
    checked(cudaMemcpy(&errors,failed.data(),sizeof(errors),cudaMemcpyDeviceToHost));
    if (errors) throw std::runtime_error("MXFP8 scaling mismatches: "+std::to_string(errors));
    product_errors<<<256,16>>>(failed.data());
    checked(cudaGetLastError());
    checked(cudaMemcpy(&errors,failed.data(),sizeof(errors),cudaMemcpyDeviceToHost));
    if (errors) throw std::runtime_error("NVFP4 product mismatches: "+std::to_string(errors));
}

static void check_ranking() {
    constexpr unsigned rows=6;
    for (unsigned count : {1,31,32,33,255,256}) {
        const unsigned k=std::min(8u,count);
        Vec logits(rows*(count+1),-9.f);
        for (unsigned i=0;i<count;++i) {
            logits[i]=i%2 ? -0.f : 0.f;
            logits[count+i]=1.f+float(i%13)*.0001f;
            logits[2*count+i]=float(int((i*103)%257)-129)*.1f;
            logits[3*count+i]=i==count-1 ? -INFINITY : float(i);
            logits[4*count+i]=i==0 ? NAN : float(i);
        }
        logits[rows*count+5]=INFINITY;
        Buffer<float> scores(logits.size()),out(rows*(k+1));
        checked(cudaMemcpy(scores.data(),logits.data(),logits.size()*sizeof(float),cudaMemcpyHostToDevice));
        rank_rows<<<rows,32>>>(scores.data(),out.data(),count,k);
        std::vector<unsigned> got(rows*(k+1));
        checked(cudaMemcpy(got.data(),out.data(),got.size()*sizeof(unsigned),cudaMemcpyDeviceToHost));
        for (unsigned row=0;row<rows;++row) {
            auto keys=got.data()+row*(k+1);
            if (row>=3) {
                try {
                    rank_score(keys[row==5 ? k : 0]);
                    throw std::logic_error("accepted nonfinite routing score");
                } catch (const std::runtime_error&) {}
                continue;
            }
            auto values=logits.data()+row*count;
            for (unsigned i=0;i<count;++i) values[i]=float(__float2bfloat16(values[i]));
            std::vector<unsigned> ids(count);
            std::iota(ids.begin(),ids.end(),0);
            std::stable_sort(ids.begin(),ids.end(),[&](unsigned a,unsigned b){return values[a]>values[b];});
            for (unsigned i=0;i<k;++i)
                if (rank_score(keys[i])!=values[ids[i]] || 0xffff-(keys[i]&0xffff)!=ids[i])
                    throw std::runtime_error("device router differs from stable BF16 order");
            if (rank_score(keys[k])!=-9.f) throw std::runtime_error("wrong shared score");
        }
    }
}

template<Encoding kind,bool a4>
__global__ void quad_test(Projection p,const __nv_bfloat16* input,const float* rounded,float* output) {
    dot_quad<kind,a4>(p,input,rounded,output);
}

// Compare all output bits to the original 128-thread reduction. Exercise
// short final warps, partial column strides and non-vector-aligned weights.
template<Encoding kind,bool a4=false>
static void check_quad(unsigned cols,unsigned offset) {
    const bool wide_mx=kind==Encoding::MXFP8 && (cols==2048 || cols==4096);
    const bool wide_bf=kind==Encoding::BF16 && (cols==256 || cols==2048 || cols==8192);
    const unsigned rows=(cols==160 || wide_mx) ? 513 : (wide_bf ? 257 : 13);
    size_t n=size_t(rows)*cols;
    std::vector<__nv_bfloat16> input(cols);
    Vec rounded(cols);
    for (unsigned i=0;i<cols;++i) {
        input[i]=float(int((i*59)%89)-44)/31;
        rounded[i]=float(input[i])*0.25f;
    }
    std::vector<uint8_t> values(offset+n*2),scales(n/16);
    for (size_t i=0;i<n;++i) {
        if constexpr (kind==Encoding::BF16) {
            auto v=input[(i*13+i/cols)%cols];
            std::memcpy(values.data()+offset+2*i,&v,2);
        } else values[offset+i]=kind==Encoding::NVFP4 ? uint8_t(i*19) : uint8_t((i%127)|((i/13%2)<<7));
    }
    for (size_t i=0;i<scales.size();++i)
        scales[i]=kind==Encoding::MXFP8 ? 120+i%12 : i%127;
    Buffer<uint8_t> packed(values.size()),blocks(scales.size());
    Buffer<__nv_bfloat16> x(cols);
    Buffer<float> r(cols),y(rows);
    checked(cudaMemcpy(packed.data(),values.data(),values.size(),cudaMemcpyHostToDevice));
    checked(cudaMemcpy(blocks.data(),scales.data(),scales.size(),cudaMemcpyHostToDevice));
    checked(cudaMemcpy(x.data(),input.data(),cols*sizeof(input[0]),cudaMemcpyHostToDevice));
    checked(cudaMemcpy(r.data(),rounded.data(),cols*sizeof(float),cudaMemcpyHostToDevice));
    Projection p{packed.data()+offset,blocks.data(),rows,cols,kind,0.37f};
    Vec ref(rows),got(rows);
    matvec<kind,a4><<<rows,128>>>(p,x.data(),r.data(),y.data());
    checked(cudaMemcpy(ref.data(),y.data(),rows*sizeof(float),cudaMemcpyDeviceToHost));
    checked(cudaMemset(y.data(),0xff,rows*sizeof(float)));
    quad_test<kind,a4><<<quad_grid(rows),128>>>(p,x.data(),r.data(),y.data());
    checked(cudaMemcpy(got.data(),y.data(),rows*sizeof(float),cudaMemcpyDeviceToHost));
    if (std::memcmp(ref.data(),got.data(),rows*sizeof(float)))
        throw std::runtime_error("vector projection changed output bits");
    if constexpr (kind!=Encoding::NVFP4) {
        // Distinct inputs for every row, with the same shifted weight
        // addresses as the vector test. Compare the original reduction.
        const unsigned m=rows-1;
        p.rows=m;
        std::vector<__nv_bfloat16> batch(grid_rows*cols);
        Vec activations(batch.size());
        for (unsigned i=0;i<batch.size();++i) {
            batch[i]=input[(i+17*(i/cols))%cols];
            activations[i]=float(batch[i])*0.25f;
        }
        Buffer<__nv_bfloat16> bx(batch.size());
        Buffer<float> br(batch.size()),by(tile_rows*m);
        checked(cudaMemcpy(bx.data(),batch.data(),batch.size()*sizeof(batch[0]),cudaMemcpyHostToDevice));
        checked(cudaMemcpy(br.data(),activations.data(),batch.size()*sizeof(float),cudaMemcpyHostToDevice));
        ref.resize(tile_rows*m);
        got.resize(tile_rows*m);
        size_t bytes=got.size()*sizeof(float);
        tile_dot<kind,tile_rows><<<m,128>>>(p,bx.data(),br.data(),by.data());
        checked(cudaMemcpy(ref.data(),by.data(),bytes,cudaMemcpyDeviceToHost));
        checked(cudaMemset(by.data(),0xff,bytes));
        channel_tile<kind,4><<<m/4,channel_threads(p,br.data(),bx.data())>>>(p,bx.data(),br.data(),by.data());
        checked(cudaMemcpy(got.data(),by.data(),bytes,cudaMemcpyDeviceToHost));
        if (std::memcmp(ref.data(),got.data(),bytes))
            throw std::runtime_error("channel tile changed output bits");
        if constexpr (kind==Encoding::BF16) {
            if (channel_threads(p,nullptr,bx.data())!=(offset ? 128u : 64u) ||
                channel_threads(p,nullptr,bx.data()+1)!=128)
                throw std::runtime_error("wrong BF16 channel alignment");
        }
        // Uneven channel counts exercise partial blocks at each boundary.
        Projection narrow=p;
        narrow.rows=3;
        narrow.global=0.125f;
        Buffer<float> scratch(batch.size()),outputs(grid_rows*2*(m+3));
        Vec separate(grid_rows*2*(m+3)),joint(separate.size());
        // Independent launches are the oracle for the second grid axis.
        // Narrow targets and wide targets have different output strides.
        for (unsigned n : {2*tile_rows,3*tile_rows,4*tile_rows,6*tile_rows,112u,128u,136u,256u,grid_rows}) {
            auto first=outputs.data();
            auto next=first+3*n;
            const auto size=size_t(n)*(m+3)*sizeof(float);
            for (unsigned r=0;r<n;r+=tile_rows) {
                auto src=bx.data()+r*cols;
                tile_project<kind>(narrow,src,first+r*3,scratch.data(),tile_rows);
                tile_project<kind>(p,src,next+r*m,scratch.data(),tile_rows);
            }
            checked(cudaMemcpy(separate.data(),first,size,cudaMemcpyDeviceToHost));
            for (bool grouped : {false,true}) {
                checked(cudaMemset(first,0xff,size));
                if (grouped) fanout<kind>(bx.data(),scratch.data(),n,{{narrow,first},{p,next}});
                else {
                    tile_project<kind>(narrow,bx.data(),first,scratch.data(),n);
                    tile_project<kind>(p,bx.data(),next,scratch.data(),n);
                }
                checked(cudaMemcpy(joint.data(),first,size,cudaMemcpyDeviceToHost));
                if (std::memcmp(joint.data(),separate.data(),size))
                    throw std::runtime_error("projection grid changed output bits");
            }
        }
        for (unsigned n : {0u,tile_rows+1,grid_rows+tile_rows}) {
            try {
                tile_project<kind>(p,bx.data(),outputs.data(),scratch.data(),n);
                throw std::runtime_error("invalid grid accepted");
            } catch (const std::invalid_argument&) {}
        }
        if constexpr (kind==Encoding::MXFP8) {
            if (channel_threads(p,br.data(),bx.data())!=(offset ? 128u : 64u) ||
                channel_threads(p,br.data()+1,bx.data())!=128)
                throw std::runtime_error("wrong packed channel policy");
            // The last wide target is shifted by a byte. The entire
            // launch must retain the safe reader, including earlier items.
            if (!offset && wide_tile(p)) {
                Projection shifted=p;
                ++shifted.values;
                Buffer<float> split(2*m*tile_rows),together(2*m*tile_rows);
                auto size=m*tile_rows;
                tile_project<kind>(p,bx.data(),split.data(),scratch.data(),tile_rows);
                tile_project<kind>(shifted,bx.data(),split.data()+size,scratch.data(),tile_rows);
                fanout<kind>(bx.data(),scratch.data(),tile_rows,
                             {{p,together.data()},{shifted,together.data()+size}});
                checked(cudaMemcpy(separate.data(),split.data(),2*bytes,cudaMemcpyDeviceToHost));
                checked(cudaMemcpy(joint.data(),together.data(),2*bytes,cudaMemcpyDeviceToHost));
                if (std::memcmp(separate.data(),joint.data(),2*bytes))
                    throw std::runtime_error("mixed alignment changed joint output");
            }
        }
        for (unsigned n : {1u,2u,3u,4u,5u,6u,7u,tile_rows,128u,136u}) {
            auto first=outputs.data();
            auto next=first+3*n;
            auto second=next+m*n;
            auto last=second+3*n;
            auto size=2*n*(m+3)*sizeof(float);
            tile_project<kind>(narrow,bx.data(),first,scratch.data(),n);
            tile_project<kind>(p,bx.data(),next,scratch.data(),n);
            tile_project<kind>(narrow,bx.data(),second,scratch.data(),n);
            tile_project<kind>(p,bx.data(),last,scratch.data(),n);
            checked(cudaMemcpy(separate.data(),first,size,cudaMemcpyDeviceToHost));
            checked(cudaMemset(first,0xff,size));
            fanout<kind>(bx.data(),scratch.data(),n,{{narrow,first},{p,next},{narrow,second},{p,last}});
            checked(cudaMemcpy(joint.data(),first,size,cudaMemcpyDeviceToHost));
            if (std::memcmp(joint.data(),separate.data(),size))
                throw std::runtime_error("joint projection changed output bits");
        }
    }
}

static void check_rounding() {
    // Group zero has gain 2 and block scale 2, hence unit 1.
    // Group one underflows to E4M3 zero. Group two saturates.
    Vec x(64,0),expected(64,0);
    Vec ties{.25f,.75f,1.25f,1.75f,2.5f,3.5f,5.f,6.f};
    Vec even{0,1,1,2,2,4,4,6};
    for (size_t i=0;i<8;i++) {
        x[i]=ties[i]; x[i+8]=-ties[i];
        expected[i]=2*even[i]; expected[i+8]=-2*even[i];
    }
    x[16]=0.0001f;
    x[32]=4096;
    expected[32]=448*6;
    std::vector<__nv_bfloat16> values(x.begin(),x.end());
    Buffer<__nv_bfloat16> input(64);
    Buffer<float> output(64);
    checked(cudaMemcpy(input.data(),values.data(),128,cudaMemcpyHostToDevice));
    nv_activation<<<1,128>>>(input.data(),output.data(),64,2);
    checked(cudaMemcpy(x.data(),output.data(),256,cudaMemcpyDeviceToHost));
    if (x!=expected) throw std::runtime_error("NVFP4 activation rounding mismatch");
}

static float bf(float x) {
    uint32_t bits;
    std::memcpy(&bits,&x,4);
    bits=(bits+32767+((bits>>16)&1))&0xffff0000;
    std::memcpy(&x,&bits,4);
    return x;
}
static float read8(unsigned b) {
    int e=(b>>3)&15;
    if ((b&127)==127) throw std::runtime_error("invalid FP8");
    return (b&128 ? -1 : 1)*std::ldexp(float((b&7)+(e ? 8 : 0)),e ? e-10 : -9);
}
static Vec rounded(Vec x) {
    for (size_t i=0;i<x.size();i+=32) {
        float a=0;
        for (size_t j=i;j<i+32;j++) a=std::max(a,std::abs(x[j]));
        double scale=1;
        while (scale*448<a) scale*=2;
        while (a>0 && scale*224>=a) scale/=2;
        for (size_t j=i;j<i+32;j++) {
            double v=std::abs(x[j])/scale;
            double ulp=std::ldexp(1.,std::max(-6,v ? std::ilogb(v) : -6)-3);
            x[j]=float(std::copysign(std::nearbyint(v/ulp)*ulp*scale,x[j]));
        }
    }
    return x;
}
template<class T> std::vector<T> fetch(const Tensor& t) {
    std::vector<T> v(t.bytes/sizeof(T));
    t.read(v.data(),0,t.bytes);
    return v;
}
static Vec dense(const Tensor& t,const Vec& x) {
    auto data=fetch<uint16_t>(t);
    Vec y(t.shape[0]);
    for (size_t i=0;i<y.size();i++) {
        double sum=0;
        for (size_t j=0;j<x.size();j++) {
            uint32_t bits=uint32_t(data[i*x.size()+j])<<16;
            float w;
            std::memcpy(&w,&bits,4);
            sum+=double(x[j])*w;
        }
        y[i]=bf(float(sum));
    }
    return y;
}
static Vec scalar(const Matrix& m,const Vec& x) {
    auto data=fetch<uint8_t>(*m.weight), scales=fetch<uint8_t>(*m.blocks);
    Vec y(m.weight->shape[0]);
    Vec a=m.global ? x : rounded(x);
    const double global=m.global ? fetch<float>(*m.global)[0] : 1.;
    for (size_t i=0;i<y.size();i++) {
        double sum=0;
        for (size_t j=0;j<x.size();j++) {
            size_t k=i*x.size()+j;
            float w;
            if (m.global) {
                unsigned n=(data[k/2]>>(4*(k%2)))&15;
                unsigned exp=(n>>1)&3;
                float v=exp ? std::ldexp(float(2+(n&1)),int(exp)-2) : (n&1)*.5f;
                w=bf((n&8 ? -v : v)*read8(scales[k/16]));
            } else w=std::ldexp(read8(data[k]),int(scales[k/32])-127);
            sum+=double(a[j])*w;
        }
        y[i]=float(sum*global);
    }
    return y;
}
static Vec expert(const Layout& l,const std::string& key,const Vec& x) {
    auto gate=scalar(l.matrix(key+"gate_proj.weight"),x);
    auto up=scalar(l.matrix(key+"up_proj.weight"),x);
    for (size_t i=0;i<up.size();i++) up[i]=bf(float(up[i]*double(gate[i])/(1+std::exp(-double(gate[i])))));
    return scalar(l.matrix(key+"down_proj.weight"),up);
}
static Vec reference(const Layout& l,const std::string& prefix,const Vec& x,const std::vector<Route>& routes) {
    auto scores=dense(l.tensor(prefix+"gate.weight"),x);
    std::vector<unsigned> ids(scores.size());
    std::iota(ids.begin(),ids.end(),0);
    std::stable_sort(ids.begin(),ids.end(),[&](unsigned a,unsigned b){return scores[a]>scores[b];});
    double denom=0;
    for (size_t i=0;i<routes.size();i++) denom+=std::exp(double(scores[ids[i]]));
    Vec out(x.size());
    for (size_t i=0;i<routes.size();i++) {
        float p=bf(float(std::exp(double(scores[ids[i]]))/denom));
        if (routes[i].expert!=ids[i] || routes[i].probability!=p)
            throw std::runtime_error("route mismatch at "+prefix+std::to_string(i));
        auto v=expert(l,prefix+"experts."+std::to_string(ids[i])+".",x);
        for (size_t j=0;j<out.size();j++) out[j]+=p*v[j];
    }
    auto shared=expert(l,prefix+"shared_expert.",x);
    auto gain=dense(l.tensor(prefix+"shared_expert_gate.weight"),x)[0];
    for (size_t j=0;j<out.size();j++) out[j]+=shared[j]/(1+std::exp(-gain));
    return out;
}

static void check_pages(const Layout& layout,int fail_after) {
    fail_page=fail_after;
    page_calls=0;
    const std::string root="model.language_model.layers.19.mlp.experts.";
    ExpertCache cache(layout,2048,512,1,0,20,20);
    if (cache.pinned_bytes()) throw std::runtime_error("eager pinned allocation");
    for (unsigned i=0;i<20;++i) {
        cache.acquire(root+std::to_string(i)+".",i);
        if (cache.pinned_bytes()>20*cache.slot_bytes()) throw std::runtime_error("excess pinned pages");
    }
    // There is room for 18 whole slots in the first 32 MiB block.
    // A real low-memory failure may precede the injected failure.
    size_t pinned=cache.pinned_bytes();
    bool none=page_calls==1 && pinned==0;
    bool partial=page_calls==2 && fail_after!=0 && pinned==18*cache.slot_bytes();
    bool full=page_calls==2 && fail_after<0 && pinned==20*cache.slot_bytes();
    if (!(none || partial || full)) throw std::runtime_error("unexpected pinned allocation or retry");
    std::cerr<<"page failure "<<fail_after<<" calls "<<page_calls<<" pinned bytes "<<cache.pinned_bytes()<<" of "<<cache.host_bytes()<<"\n";
    for (unsigned i=0;i<20;++i) {
        auto e=cache.acquire(root+std::to_string(i)+".",i);
        auto& t=layout.tensor(root+std::to_string(i)+".gate_proj.weight");
        std::vector<uint8_t> original(t.bytes),restored(t.bytes);
        t.read(original.data(),0,t.bytes);
        checked(cudaMemcpy(restored.data(),e.gate.values,t.bytes,cudaMemcpyDeviceToHost));
        if (restored!=original) throw std::runtime_error("host page contents changed");
    }
    if (cache.restores()!=20) throw std::runtime_error("missing page restores");
}

static void check_scatter(const Layout& layout,const fs::path& config) {
    Shard file(config);
    char expected[12],actual[12];
    file.read(expected,3,sizeof(expected));
    iovec parts[]={{actual+7,5},{actual,7}};
    file.scatter(3,parts,2);
    if (std::memcmp(expected,actual+7,5) || std::memcmp(expected+5,actual,7))
        throw std::runtime_error("scatter reordered file data");
    // EOF at a slice boundary and inside either slice must all fail.
    for (size_t available : {2u,5u,8u}) {
        iovec short_read[]={{actual,5},{actual+5,7}};
        try {
            file.scatter(fs::file_size(config)-available,short_read,2);
        } catch (const std::runtime_error&) { continue; }
        throw std::runtime_error("accepted short scatter read");
    }
    std::vector<uint8_t> packed(3*(524288+65536)),reference(packed.size());
    for (unsigned layer : {0u,9u,19u,27u,39u}) {
        const auto key="model.language_model.layers."+std::to_string(layer)+".mlp.experts.255.";
        ExpertReader reader{packed};
        auto expert=reader.load(layout,key,2048,512);
        size_t offset=0;
        auto compare=[&](const Tensor& t,const uint8_t* ptr) {
            if (ptr!=packed.data()+offset || t.bytes>packed.size()-offset)
                throw std::runtime_error("wrong expert destination");
            t.read(reference.data()+offset,0,t.bytes);
            offset+=t.bytes;
        };
        auto projection=[&](const char* name,const Projection& p) {
            const auto& matrix=layout.matrix(key+name+"_proj.weight");
            compare(*matrix.weight,p.values);
            compare(*matrix.blocks,p.scales);
        };
        projection("gate",expert.gate);
        projection("up",expert.up);
        projection("down",expert.down);
        if (offset!=packed.size() || packed!=reference)
            throw std::runtime_error("scatter changed expert bytes");
    }
}

static void check_read_queue(const Layout& layout) {
    const std::string root="model.language_model.layers.19.mlp.experts.";
    const auto a=root+"0.",b=root+"1.",bad=root+"256.";
    ExpertCache cache(layout,2048,512,1,0,256);
    using Read=ExpertCache::Pending;
    {
        Read abandoned;
        if (!cache.prepare(abandoned,0,a)) throw std::runtime_error("missing speculative read");
    }
    Read first,second;
    if (!cache.prepare(first,0,a) || !cache.prepare(second,1,bad) ||
        cache.loads() || cache.allocated() || cache.host_bytes() || cache.pinned_bytes())
        throw std::runtime_error("read changed cache before acquisition");
    try {
        cache.acquire(b,1,&first);
        throw std::runtime_error("wrong read accepted");
    } catch (const std::logic_error&) {}
    cache.acquire(a,0,&first);
    try {
        cache.acquire(bad,256,&second);
        throw std::runtime_error("missing expert accepted");
    } catch (const std::out_of_range&) {}
    cache.acquire(a,0);
    if (cache.hits()!=1 || cache.loads()!=1 || cache.restores() || cache.prepare(first,0,a))
        throw std::runtime_error("failed read evicted resident expert");
    if (!cache.prepare(second,1,b)) throw std::runtime_error("failed reader did not recover");
    cache.acquire(b,1,&second);
    if (cache.prepare(first,0,a)) throw std::runtime_error("host-backed expert reread");
    cache.acquire(a,0);
    if (cache.loads()!=2 || cache.restores()!=1 || cache.pinned_bytes() || cache.host_bytes()!=2*cache.slot_bytes())
        throw std::runtime_error("incorrect recovery after read failure");
}

static void check_route_queues() {
    RouteQueues work;
    work.reset(256,4096);
    auto* queues=work.queues.data();
    auto* links=work.next.data();
    for (unsigned n : {4096u,8u,1024u,4096u}) {
        work.reset(256,n);
        if (queues!=work.queues.data() || links!=work.next.data())
            throw std::runtime_error("route buffers grew on a smaller grant");
        std::vector<std::vector<size_t>> expected(256);
        for (unsigned slot=0;slot<n;++slot) {
            unsigned id=slot%3 ? 255 : (slot*17)%256;
            work.append(id,slot);
            expected[id].push_back(slot);
        }
        for (unsigned id=0;id<256;++id) {
            auto slot=work.queues[id].first;
            for (auto wanted : expected[id]) {
                if (slot!=wanted) throw std::runtime_error("route queue order");
                slot=work.next[slot];
            }
            if (slot!=RouteQueues::end) throw std::runtime_error("stale route");
        }
    }
}

int main(int argc,char** argv) try {
    check_route_queues();
    if (argc!=3) throw std::invalid_argument("expected CHECKPOINT LAYOUT");
    const Layout layout(argv[1],argv[2]);
    // Promote a host expert, then promote its displaced predecessor.
    // Read every expert back through two replaceable slots in both orders.
    const unsigned orders[][8]={{6,3,0,2,1,4,5,7},{4,3,6,2,1,0,5,7}};
    for (const auto& order:orders) for (unsigned pins:{0,2,4}) {
        const std::string prefix="model.language_model.layers.19.mlp.experts.";
        ExpertCache staged(layout,2048,512,6,4,4,pins);
        auto pending=staged.stage(prefix,8);
        if (uniform_matrix && staged.pinned_bytes()!=pins*staged.slot_bytes())
            throw std::runtime_error("requested page coverage unavailable");
        staged.finish_staging(1,8);
        if (staged.retention()) throw std::runtime_error("tight cache reserved expert slots");
        for (unsigned i=0;i<4;++i)
            staged.promote(prefix+std::to_string(order[i])+".",pending);
        if (!pending.empty() || staged.replaceable()!=2 || staged.host_bytes()!=4*staged.slot_bytes())
            throw std::runtime_error("invalid provisional ownership");
        std::vector<uint8_t> expected(staged.slot_bytes()),actual(expected.size());
        for (bool reverse:{false,true}) for (unsigned i=0;i<8;++i) {
            unsigned rank=reverse ? 7-i : i;
            auto key=prefix+std::to_string(order[rank])+".";
            ExpertReader reader{expected};
            auto ref=reader.load(layout,key,2048,512);
            auto expert=staged.acquire(key,rank);
            checked(cudaMemcpy(actual.data(),expert.gate.values,actual.size(),cudaMemcpyDeviceToHost));
            auto local=expert.rebase(expert.gate.values,expected.data());
            auto equal=[](Projection a,Projection b) {
                return a.values==b.values && a.scales==b.scales && a.global==b.global &&
                    a.input_gain==b.input_gain && a.encoding==b.encoding && a.cols==b.cols && a.rows==b.rows;
            };
            if (actual!=expected || !equal(ref.gate,local.gate) || !equal(ref.up,local.up) || !equal(ref.down,local.down))
                throw std::runtime_error("staged expert mismatch");
        }
        if (staged.loads()!=8 || staged.allocated()!=6*staged.slot_bytes())
            throw std::runtime_error("staged expert reread or over-allocation");
    }
    if (uniform_matrix) {
        std::cout<<"Promotion and eviction checks passed with zero, two and four pinned slots\n";
        return 0;
    }
    check_scatter(layout,fs::path(argv[1])/"config.json");
    check_read_queue(layout);
    for (int fail : {0,1,-1}) check_pages(layout,fail);
    ExpertCache cache(layout,2048,512,8);
    Buffer<__nv_bfloat16> input(2048);
    Buffer<float> output(2048);
    Json results=Json::array();
    Vec first_output;
    for (unsigned layer : {0,19,39,0}) {
        std::string prefix="model.language_model.layers."+std::to_string(layer)+".mlp.";
        SparseLayer block(cache,prefix,256,8,512);
        std::vector<__nv_bfloat16> row(2048);
        unsigned token=layer==0 ? 248045 : layer==19 ? 17 : 30070;
        layout.tensor("model.language_model.embed_tokens.weight").row(token,row.data(),4096);
        Vec x(row.begin(),row.end());
        checked(cudaMemcpy(input.data(),row.data(),4096,cudaMemcpyHostToDevice));
        Vec gpu(2048), again(2048);
        auto routes=block.decode(input.data(),output.data());
        checked(cudaMemcpy(gpu.data(),output.data(),8192,cudaMemcpyDeviceToHost));
        block.decode(input.data(),output.data());
        checked(cudaMemcpy(again.data(),output.data(),8192,cudaMemcpyDeviceToHost));
        if (gpu!=again) throw std::runtime_error("unstable warm result");
        if (results.empty()) first_output=gpu;
        else if (layer==0 && gpu!=first_output) throw std::runtime_error("changed after reload");
        auto cpu=reference(layout,prefix,x,routes);
        double err=0, norm=0, peak=0;
        for (size_t j=0;j<gpu.size();j++) {
            double delta=double(gpu[j])-cpu[j];
            err+=delta*delta;
            norm+=double(cpu[j])*cpu[j];
            peak=std::max(peak,std::abs(delta));
        }
        double ratio=std::sqrt(err/norm);
        std::vector<unsigned> selected;
        for (auto r:routes) selected.push_back(r.expert);
        std::cerr<<layer<<" rel_L2="<<ratio<<" max_abs="<<peak<<'\n';
        if (!(norm>0 && ratio<0.001)) throw std::runtime_error("expert mismatch");
        results.push_back({{"layer",layer},{"embedding_id",token},{"selected",selected},
            {"relative_l2",ratio},{"maximum_absolute",peak}});
    }
    if (cache.loads()!=32 || cache.hits()!=32 || results.front()!=results.back())
        throw std::runtime_error("incorrect cache reuse or reload");
    const std::vector<unsigned> tokens{17,248045,30070,17,248045,30070,248045,17};
    const auto rows=tokens.size();
    Buffer<__nv_bfloat16> batch_input(rows*2048);
    Buffer<float> batch_output(rows*2048);
    RoutedRows workspace(rows,2048,8,512);
    // Force a full replacement on each layer switch. The second pair
    // must consume restored slots in the first wave without a host wait.
    {
        ExpertCache alternating(layout,2048,512,8,0,16,7);
        SparseLayer left(alternating,"model.language_model.layers.0.mlp.",256,8,512);
        SparseLayer right(alternating,"model.language_model.layers.19.mlp.",256,8,512);
        Buffer<float> pairs(4*2048);
        for (unsigned i=0;i<4;++i)
            (i%2 ? right : left).prefill(input.data(),pairs.data()+2048*i,1,workspace);
        Vec both(4*2048);
        checked(cudaMemcpy(both.data(),pairs.data(),both.size()*sizeof(float),cudaMemcpyDeviceToHost));
        if (alternating.loads()!=16 || alternating.restores()!=16 ||
            std::memcmp(both.data(),both.data()+4096,4096*sizeof(float)))
            throw std::runtime_error("cross-stream expert restore changed results");
    }
    std::vector<__nv_bfloat16> embedded(rows*2048);
    for (size_t i=0;i<rows;++i)
        layout.tensor("model.language_model.embed_tokens.weight").row(tokens[i],embedded.data()+i*2048,4096);
    checked(cudaMemcpy(batch_input.data(),embedded.data(),rows*4096,cudaMemcpyHostToDevice));
    ExpertCache small(layout,2048,512,2);
    SparseLayer block(small,"model.language_model.layers.19.mlp.",256,8,512);
    block.prefill(batch_input.data(),batch_output.data(),rows,workspace);
    Vec packed(rows*2048),single(rows*2048);
    checked(cudaMemcpy(packed.data(),batch_output.data(),rows*8192,cudaMemcpyDeviceToHost));
    auto grouped=small.loads();
    ExpertCache serial(layout,2048,512,2);
    SparseLayer separate(serial,"model.language_model.layers.19.mlp.",256,8,512);
    std::set<unsigned> unique;
    for (size_t i=0;i<rows;++i) {
        auto routes=separate.decode(batch_input.data()+i*2048,batch_output.data()+i*2048);
        for (auto r : routes) unique.insert(r.expert);
    }
    checked(cudaMemcpy(single.data(),batch_output.data(),rows*8192,cudaMemcpyDeviceToHost));
    if (single!=packed || grouped!=unique.size() || grouped>=serial.loads())
        throw std::runtime_error("grouped prefill mismatch");
    // Force evictions while reserving a fixed expert and retaining the
    // original packed bytes of the remaining experts on the host.
    const unsigned quota=*unique.begin()+1;
    ExpertCache tier(layout,2048,512,3,quota,256-quota);
    SparseLayer replay(tier,"model.language_model.layers.19.mlp.",256,8,512);
    for (int pass=0;pass<2;++pass) {
        replay.prefill(batch_input.data(),batch_output.data(),rows,workspace);
        checked(cudaMemcpy(single.data(),batch_output.data(),rows*8192,cudaMemcpyDeviceToHost));
        if (single!=packed || tier.loads()!=unique.size() ||
            tier.host_bytes()!=(unique.size()-1)*tier.slot_bytes() ||
            tier.allocated()>3*tier.slot_bytes())
            throw std::runtime_error("host expert replay mismatch");
    }
    if (tier.hits()!=1 || tier.restores()!=unique.size()-1)
        throw std::runtime_error("expected one fixed hit and a full host replay");
    // Coalescing by ID must not decide which expert gets the fixed slot.
    ExpertOrder by_route(256,true),by_id(256,false),other(256,true);
    if (by_route.observe(211)!=0 || by_route.observe(4)!=1 ||
        by_route.observe(211)!=0 || other.observe(4)!=0 || by_id.observe(211)!=211)
        throw std::runtime_error("unstable expert placement order");
    ExpertCache first_cache(layout,2048,512,3,1,255);
    SparseLayer first_layer(first_cache,"model.language_model.layers.19.mlp.",256,8,512,true);
    for (int pass=0;pass<2;++pass) {
        first_layer.prefill(batch_input.data(),batch_output.data(),rows,workspace);
        checked(cudaMemcpy(single.data(),batch_output.data(),rows*8192,cudaMemcpyDeviceToHost));
        if (single!=packed || first_cache.loads()!=unique.size() ||
            first_cache.host_bytes()!=(unique.size()-1)*first_cache.slot_bytes() ||
            first_cache.allocated()>3*first_cache.slot_bytes())
            throw std::runtime_error("first-route changed expert outputs or exceeded its quota");
    }
    if (first_cache.hits()!=1 || first_cache.restores()!=unique.size()-1)
        throw std::runtime_error("first-route failed to retain its first expert");
    // Three layers compete for eight shared slots. Protect one host-backed
    // image per layer, scan all the others, then release and evict it.
    {
        ExpertCache cache(layout,2048,512,20,4,12);
        auto prefix=[](unsigned i) {
            return "model.language_model.layers."+std::to_string(17+i)+".mlp.experts.";
        };
        auto key=[&](unsigned i,unsigned id) { return prefix(i)+std::to_string(id)+"."; };
        for (unsigned i=0;i<3;++i) cache.stage(prefix(i),8);
        cache.finish_staging(3,8);
        if (cache.retention()!=1) throw std::runtime_error("incorrect expert retention budget");
        for (unsigned i=0;i<3;++i) {
            cache.acquire(key(i,4),4);
            cache.retain(key(i,4),true);
        }
        auto sweep=[&] {
            for (unsigned i=0;i<3;++i)
                for (unsigned j=5;j<8;++j) cache.acquire(key(i,j),j);
        };
        sweep();
        auto hits=cache.hits();
        for (unsigned i=0;i<3;++i) cache.acquire(key(i,4),4);
        if (cache.hits()!=hits+3 || cache.replaceable()!=5)
            throw std::runtime_error("retained expert displaced by a scan");
        cache.retain(key(0,4),false);
        sweep();
        auto copies=cache.restores();
        cache.acquire(key(0,4),4);
        if (cache.restores()!=copies+1 || cache.replaceable()!=6 ||
            cache.allocated()!=20*cache.slot_bytes() || cache.host_bytes()!=12*cache.slot_bytes())
            throw std::runtime_error("released expert did not return to LRU");
    }
    {
        ExpertCache staged(layout,2048,512,10,8,248);
        SparseLayer layer(staged,"model.language_model.layers.19.mlp.",256,8,512,true);
        layer.stage();
        for (int pass=0;pass<2;++pass) {
            layer.prefill(batch_input.data(),batch_output.data(),rows,workspace);
            checked(cudaMemcpy(single.data(),batch_output.data(),rows*8192,cudaMemcpyDeviceToHost));
            if (single!=packed || staged.loads()!=256 || staged.host_bytes()!=248*staged.slot_bytes())
                throw std::runtime_error("staged routes changed output or ownership");
        }
    }
    check_rounding();
    check_scales();
    check_ranking();
    for (unsigned shift : {0,1}) {
        check_quad<Encoding::BF16>(256,shift*2);
        check_quad<Encoding::MXFP8>(4096,shift);
    }
    for (unsigned n : {32,160,512,2048,8192}) for (unsigned shift : {0,1}) {
        check_quad<Encoding::BF16>(n,shift*2);
        check_quad<Encoding::MXFP8>(n,shift);
        check_quad<Encoding::NVFP4>(n,shift);
        check_quad<Encoding::NVFP4,true>(n,shift);
    }
    replay.prefill(batch_input.data(),batch_output.data(),rows,workspace,true);
    checked(cudaMemcpy(single.data(),batch_output.data(),rows*8192,cudaMemcpyDeviceToHost));
    if (single==packed || !std::all_of(single.begin(),single.end(),[](float a){return std::isfinite(a);}))
        throw std::runtime_error("invalid A4 output");
    for (size_t i=0;i<rows;++i)
        block.prefill(batch_input.data()+i*2048,batch_output.data()+i*2048,1,workspace,true);
    Vec split(single.size());
    checked(cudaMemcpy(split.data(),batch_output.data(),rows*8192,cudaMemcpyDeviceToHost));
    if (split!=single) throw std::runtime_error("A4 replay changed across chunk or residency");
    // Keep enough distinct slots for full waves, then exercise a partial
    // final wave. Compare against the two-slot and serial paths above.
    ExpertCache wide(layout,2048,512,64);
    // Noncontiguous source rows and scattered destinations expose any
    // confusion between token, wave and output indices. Include a singleton.
    {
        const std::string key="model.language_model.layers.19.mlp.experts.";
        auto first=wide.acquire(key+"0.",0);
        auto second=wide.acquire(key+"1.",1);
        ExpertWave wave{};
        const unsigned input_rows[]={2,4,0,5,7};
        for (unsigned boundary : {4u,3u,2u}) {
            for (unsigned i=0;i<5;++i)
                wave.jobs[i]={i>=boundary ? second : first,input_rows[i],(i*3)%5};
            RouteGroups groups(wave,5);
            if (groups.count!=2 || groups.start[1]!=boundary || groups.start[2]!=5)
                throw std::runtime_error("incorrect route group boundaries");
            for (bool a4 : {false,true}) {
                auto run=[&](const ExpertWave& jobs,unsigned count) {
                    if (a4) workspace.run<true>(jobs,count,batch_input.data());
                    else workspace.run<false>(jobs,count,batch_input.data());
                };
                for (unsigned i=0;i<5;++i) {
                    ExpertWave one{};
                    one.jobs[0]=wave.jobs[i];
                    run(one,1);
                }
                Vec expected(5*2048),actual(expected.size());
                checked(cudaMemcpy(expected.data(),workspace.values.data(),5*8192,cudaMemcpyDeviceToHost));
                checked(cudaMemset(workspace.values.data(),0xff,5*8192));
                run(wave,5);
                checked(cudaMemcpy(actual.data(),workspace.values.data(),5*8192,cudaMemcpyDeviceToHost));
                if (std::memcmp(actual.data(),expected.data(),5*8192))
                    throw std::runtime_error("grouped route scatter changed output bits");
                // A shifted weight in the second group must disable packed
                // loads for the whole wave, including on the down projection.
                if (boundary==3) {
                    if (!groups.aligned) throw std::runtime_error("aligned experts rejected");
                    for (auto field : {&Expert::gate,&Expert::up,&Expert::down}) {
                        auto moved=wave;
                        const auto& p=second.*field;
                        size_t bytes=size_t(p.rows)*p.cols/2;
                        Buffer<uint8_t> copy(bytes+1);
                        checked(cudaMemcpy(copy.data()+1,p.values,bytes,cudaMemcpyDeviceToDevice));
                        for (unsigned i=boundary;i<5;++i)
                            (moved.jobs[i].expert.*field).values=copy.data()+1;
                        if (RouteGroups(moved,5).aligned)
                            throw std::runtime_error("misaligned expert accepted");
                        checked(cudaMemset(workspace.values.data(),0xff,5*8192));
                        run(moved,5);
                        checked(cudaMemcpy(actual.data(),workspace.values.data(),5*8192,cudaMemcpyDeviceToHost));
                        if (std::memcmp(actual.data(),expected.data(),5*8192))
                            throw std::runtime_error("unaligned route fallback changed output bits");
                    }
                }
            }
        }
    }
    // All 64 output slots must survive a change in projection workspace.
    // Compare a full batch and partial batches with direct singleton launches.
    {
        const std::string key="model.language_model.layers.19.mlp.experts.";
        auto first=wide.acquire(key+"0.",0);
        auto second=wide.acquire(key+"1.",1);
        PrefillWave wave{};
        constexpr auto limit=PrefillWave::limit;
        if (workspace.prefer_wide(127,256,false) || !workspace.prefer_wide(128,256,false) ||
            workspace.prefer_wide(512,256,true) || workspace.prefer_wide(1,1,false))
            throw std::runtime_error("wrong routed batch policy");
        if (!workspace.fits_prefill() || rows*workspace.k!=limit)
            throw std::runtime_error("unexpected wide route geometry");
        Vec expected(limit*2048),actual(expected.size());
        for (unsigned i=0;i<limit;++i) {
            auto& job=wave.jobs[i];
            job={i%7<5 ? first : second,(i*3)%rows,(i*5)%limit};
            ExpertWave one{};
            one.jobs[0]={job.expert,job.row,job.slot};
            workspace.run<false>(one,1,batch_input.data());
        }
        checked(cudaMemcpy(expected.data(),workspace.values.data(),limit*8192,cudaMemcpyDeviceToHost));
        // A view beginning one BF16 element into storage must not enter
        // the aligned group reader. All scattered results must survive.
        Buffer<__nv_bfloat16> shifted(1+rows*2048);
        checked(cudaMemcpy(shifted.data()+1,batch_input.data(),rows*4096,cudaMemcpyDeviceToDevice));
        checked(cudaMemset(workspace.values.data(),0xff,limit*8192));
        workspace.run<false>(wave,limit,shifted.data()+1);
        checked(cudaMemcpy(actual.data(),workspace.values.data(),limit*8192,cudaMemcpyDeviceToHost));
        if (std::memcmp(actual.data(),expected.data(),limit*8192))
            throw std::runtime_error("shifted route input changed output bits");
        for (unsigned count : {2u,3u,6u,17u,limit-1,limit}) {
            checked(cudaMemset(workspace.values.data(),0xff,limit*8192));
            workspace.run<false>(wave,count,batch_input.data());
            checked(cudaMemcpy(actual.data(),workspace.values.data(),limit*8192,cudaMemcpyDeviceToHost));
            for (unsigned i=0;i<limit;++i) {
                size_t offset=wave.jobs[i].slot*2048;
                if (i<count) {
                    if (std::memcmp(actual.data()+offset,expected.data()+offset,8192))
                        throw std::runtime_error("wide route changed output bits");
                } else if (!std::all_of(actual.begin()+offset,actual.begin()+offset+2048,
                                       [](float value){ return std::isnan(value); }))
                    throw std::runtime_error("wide route wrote a stale slot");
            }
        }
        RoutedRows narrow(8,1024,8,512);
        if (narrow.fits_prefill()) throw std::runtime_error("overcommitted route scratch");
        try {
            narrow.run<false>(wave,limit,batch_input.data());
            throw std::runtime_error("short scratch accepted");
        } catch (const std::invalid_argument&) {}
    }
    // Compare readout reuse with independent jobs. A final partial batch
    // must leave both the inactive slots and readout guard words intact.
    {
        const std::string key="model.language_model.layers.19.mlp.experts.";
        auto first=wide.acquire(key+"0.",0);
        auto second=wide.acquire(key+"1.",1);
        constexpr unsigned limit=SlabWave::limit;
        constexpr unsigned words=2*limit*512;
        RoutedRows routes((limit+7)/8,2048,8,512);
        Buffer<float> readout(words+2);
        SlabWave wave{};
        for (unsigned i=0;i<limit;++i) {
            auto& job=wave.jobs[i];
            job={i%9<6 ? first : second,(i*3)%rows,(i*5)%limit};
            ExpertWave one{};
            one.jobs[0]={job.expert,job.row,job.slot};
            routes.run<false>(one,1,batch_input.data());
        }
        Vec expected(limit*2048),actual(expected.size());
        checked(cudaMemcpy(expected.data(),routes.values.data(),limit*8192,cudaMemcpyDeviceToHost));
        routes.borrow_readout(readout.data()+1,words-1);
        try {
            routes.run<false>(wave,limit,batch_input.data());
            throw std::runtime_error("short readout accepted");
        } catch (const std::invalid_argument&) {}
        routes.borrow_readout(readout.data()+1,words);
        // Exercise each live group size in the large wave, both at
        // the first group and after a complete group. The one-job
        // reference above always takes the ungrouped projection path.
        for (unsigned n : {1u,2u,3u,4u,5u,6u,7u,8u,9u,63u,65u,limit-1,limit}) {
            checked(cudaMemset(readout.data(),0xff,(words+2)*sizeof(float)));
            checked(cudaMemset(routes.values.data(),0xff,limit*8192));
            routes.run<false>(wave,n,batch_input.data());
            checked(cudaMemcpy(actual.data(),routes.values.data(),limit*8192,cudaMemcpyDeviceToHost));
            for (unsigned i=0;i<limit;++i) {
                size_t j=wave.jobs[i].slot*2048;
                if (i<n) {
                    if (std::memcmp(actual.data()+j,expected.data()+j,8192))
                        throw std::runtime_error("readout reuse changed results");
                } else if (!std::all_of(actual.begin()+j,actual.begin()+j+2048,
                            [](float v){ return std::isnan(v); }))
                    throw std::runtime_error("inactive route overwritten");
            }
            for (unsigned i : {0u,1+2*n*512}) {
                unsigned bits;
                checked(cudaMemcpy(&bits,readout.data()+i,sizeof(bits),cudaMemcpyDeviceToHost));
                if (bits!=~0u) throw std::runtime_error("readout overrun");
            }
        }
    }
    SparseLayer batched(wide,"model.language_model.layers.19.mlp.",256,8,512);
    // Cross density, partial wave and parameter size boundaries using identical
    // per-token routes. The two-slot cache must flush before any reuse.
    {
        constexpr unsigned length=513;
        RoutedRows long_rows(length,2048,8,512);
        Buffer<__nv_bfloat16> inputs(length*2048);
        Buffer<float> outputs(length*2048);
        std::vector<__nv_bfloat16> repeated(length*2048);
        Vec expected(length*2048),actual(length*2048);
        for (unsigned i=0;i<length;++i) {
            std::copy_n(embedded.data()+(i%rows)*2048,2048,repeated.data()+i*2048);
            std::copy_n(packed.data()+(i%rows)*2048,2048,expected.data()+i*2048);
        }
        checked(cudaMemcpy(inputs.data(),repeated.data(),length*4096,cudaMemcpyHostToDevice));
        for (auto* layer : {&block,&batched}) {
            for (auto n : {127u,128u,129u,511u,512u,length}) {
                layer->prefill(inputs.data(),outputs.data(),n,long_rows,false);
                checked(cudaMemcpy(actual.data(),outputs.data(),n*8192,cudaMemcpyDeviceToHost));
                if (std::memcmp(actual.data(),expected.data(),n*8192))
                    throw std::runtime_error("route dispatch changed across density or coefficient boundary");
            }
        }
    }
    for (bool a4 : {false,true}) {
        const auto& expected=a4 ? single : packed;
        for (size_t n : {rows,rows-1,size_t(1)}) {
            batched.prefill(batch_input.data(),batch_output.data(),n,workspace,a4);
            checked(cudaMemcpy(split.data(),batch_output.data(),n*8192,cudaMemcpyDeviceToHost));
            if (!std::equal(split.begin(),split.begin()+n*2048,expected.begin()))
                throw std::runtime_error("wide expert wave mismatch");
        }
    }
    // Repeated rows force four consecutive assignments per selected
    // expert. Distinct tail rows exercise the mixed scatter and rank order.
    for (size_t i=1;i<5;++i)
        std::copy_n(embedded.data(),2048,embedded.data()+i*2048);
    checked(cudaMemcpy(batch_input.data(),embedded.data(),rows*4096,cudaMemcpyHostToDevice));
    for (bool a4 : {false,true}) {
        for (size_t i=0;i<rows;++i)
            block.prefill(batch_input.data()+i*2048,batch_output.data()+i*2048,1,workspace,a4);
        checked(cudaMemcpy(single.data(),batch_output.data(),rows*8192,cudaMemcpyDeviceToHost));
        for (size_t n : {size_t(4),size_t(5),rows}) {
            batched.prefill(batch_input.data(),batch_output.data(),n,workspace,a4);
            checked(cudaMemcpy(split.data(),batch_output.data(),n*8192,cudaMemcpyDeviceToHost));
            if (std::memcmp(split.data(),single.data(),n*8192))
                throw std::runtime_error("grouped routed projection changed output bits");
        }
    }
    try {
        block.prefill(batch_input.data(),batch_output.data(),rows+1,workspace);
        throw std::runtime_error("workspace overflow accepted");
    } catch (const std::invalid_argument&) {}
    std::cout<<Json{{"fixed_hits",tier.hits()},{"host_restores",tier.restores()},{"host_bytes",tier.host_bytes()},{"grouped_loads",grouped},{"serial_loads",serial.loads()},
        {"prefill_rows",rows},{"grouped_cache_bytes",small.allocated()},{"cases",results},{"loads",cache.loads()},{"hits",cache.hits()},
        {"device_cache_bytes",cache.allocated()}}.dump(2)<<'\n';
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
