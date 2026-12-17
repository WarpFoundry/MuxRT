#pragma once
#include <muxrt/bf16_gemm.cuh>
#include <muxrt/bf16_prefix.cuh>
#include <muxrt/bf16_swiglu.cuh>
#ifdef MUXRT_SHORT_BF16
#include <muxrt/bf16_short_plan.cuh>
#endif
#include <muxrt/bf16_vector.cuh>
#include <muxrt/bf16_dual.cuh>
#include <muxrt/bf16_rows.cuh>
#include <muxrt/bf16_views.cuh>
#include <muxrt/bf16_span.cuh>
#include <muxrt/terminal_rows.cuh>
#include <muxrt/bf16_split.cuh>
#include "ops.cuh"
#include "window_rotary.cuh"

// Qwen3-4B BF16 and NVFP4 plans. The shape guard in Checkpoint fixes all block widths.
// Keep the matrix reductions, RMS order and rotary rounding in one plan.
namespace dense::window {

#ifdef MUXRT_DENSE_NVFP4
// One warp merges a 128-channel head. Retain the BF16 boundary before
// E2M1 quantization and keep scale bytes after all rows of packed codes.
struct AttentionPack {
    static constexpr unsigned width=4;
    float global;
    __device__ void operator()(unsigned char* codes,unsigned i,const float (&v)[width]) const {
        float rounded[width];
        #pragma unroll
        for(unsigned j=0;j<width;++j) rounded[j]=bf(v[j]);
        const unsigned channels=gridDim.x*128;
        muxrt::cuda::nvfp4::store<width>(codes,codes+gridDim.y*channels/2,global,i,channels/16,rounded);
    }
};

template<unsigned Width>
__device__ inline void pack_norm(B* storage,const B (&rounded)[Width],unsigned column,float global) {
    auto codes=reinterpret_cast<unsigned char*>(storage);
    float values[Width];
    #pragma unroll
    for(unsigned i=0;i<Width;++i) values[i]=float(rounded[i]);
    muxrt::cuda::nvfp4::store<Width>(codes,codes+gridDim.x*1280,global,
                                   (blockIdx.x*2560+column)/Width,160,values);
}
#endif

// Reduce eight adjacent elements per lane. Explicitly round the squares
// before addition for the input norm following an MLP residual.

template<bool Add=false,bool Pack=false,bool Post=false,unsigned Hidden=2560,bool AfterDown=false>
__global__ void grouped_rms(float* x,Matrix weight,B* y,float eps,const B* add=nullptr,float global=0.f) {
    unsigned lane=threadIdx.x;
    unsigned d=lane*8;
    unsigned offset=blockIdx.x*Hidden+d;
    float v[8]={};
    if (d<Hidden) {
        const auto src=reinterpret_cast<const float4*>(x+offset);
        float4 lo=src[0], hi=src[1];
        memcpy(v,&lo,16);
        memcpy(v+4,&hi,16);
        if constexpr(Add) {
            B residual[8];
            uint4 word=*reinterpret_cast<const uint4*>(add+offset);
            memcpy(residual,&word,16);
            #pragma unroll
            for(int i=0;i<8;++i) {
                // The 1024-wide plan rounds the carried layer input once.
                // Keep the two additions within a layer in FP32.
                if constexpr(Post || Hidden==2048 || (Hidden==1024 && !AfterDown)) v[i]=bf(v[i]);
                v[i]+=float(residual[i]);
            }
            memcpy(&lo,v,16);
            memcpy(&hi,v+4,16);
            auto dest=reinterpret_cast<float4*>(x+offset);
            dest[0]=lo;
            dest[1]=hi;
        }
    }
    float a[8];
    #pragma unroll
    for (int i=0;i<8;++i) a[i]=__fmul_rn(v[i],v[i]);
    // The 4B full BF16 post-attention norm fuses its first pair of squares.
    static_assert(!Post || (Add && !Pack));
    #pragma unroll
    for(int i=0;i<8;++i) if(!(i&2)) {
        if constexpr(Post) a[i]=__fmaf_rn(v[i],v[i],a[i+2]);
        else a[i]+=a[i+2];
    }
    #pragma unroll
    for(int step : {4,1}) {
        if constexpr(Hidden==1024) if(step==1) continue;
        #pragma unroll
        for (int i=0;i<8;++i) if(!(i&step)) a[i]+=a[i+step];
    }
    float total=a[0];
    if constexpr(Hidden==1024) {
        // Each lane keeps even and odd channel sums separate until all
        // four 256-channel stripes have contributed.
        __shared__ float2 partial[128];
        partial[lane]=make_float2(a[0],a[1]);
        __syncthreads();
        const unsigned col=lane%32;
        float even=(partial[col].x+partial[col+32].x)+(partial[col+64].x+partial[col+96].x);
        float odd=(partial[col].y+partial[col+32].y)+(partial[col+64].y+partial[col+96].y);
        total=even+odd;
        #pragma unroll
        for(int step=16;step;step/=2) total+=__shfl_xor_sync(0xffffffff,total,step);
    } else {
        #pragma unroll
        for(int step=16;step;step/=2) total+=__shfl_xor_sync(0xffffffff,total,step);
        __shared__ float sums[16];
        if (lane%32==0) sums[lane/32]=total;
        __syncthreads();
        constexpr unsigned warps=Hidden==2048 ? 8 : 16;
        total=sums[lane%warps];
        #pragma unroll
        for(int step=warps/2;step;step/=2) total+=__shfl_xor_sync(0xffffffff,total,step);
    }
    float scale=rsqrtf(__fdividef(total,float(Hidden))+eps);
    if (d<Hidden) {
        B weights[8], values[8];
        uint4 packed=*reinterpret_cast<const uint4*>(weight+d);
        // The MHA plan rounds before the learned scale.
        memcpy(weights,&packed,16);
        #pragma unroll
        for (int i=0;i<8;++i) values[i]=B((Hidden==2048 ? bf(v[i]*scale) : v[i]*scale)*float(weights[i]));
#ifdef MUXRT_DENSE_NVFP4
        if constexpr(Pack) return pack_norm(y,values,d,global);
#endif
        memcpy(&packed,values,16);
        *reinterpret_cast<uint4*>(y+offset)=packed;
    }
}

// The embedding and post-attention residual use three 1024-wide stripes.
template<bool Add=false,bool Pack=false>
__global__ void post_rms(float* x,Matrix weight,B* y,float eps,const B* add=nullptr,float global=0.f) {
    const unsigned d=threadIdx.x*4;
    x+=blockIdx.x*2560;
    if constexpr(!Pack) y+=blockIdx.x*2560;
    if constexpr (Add) add+=blockIdx.x*2560;
    float vals[3][4]={};
    #pragma unroll
    for(int j=0;j<3;++j) {
        unsigned t=j*1024+d;
        if(t>=2560) continue;
        float4 chunk=*reinterpret_cast<const float4*>(x+t);
        memcpy(vals[j],&chunk,16);
        if constexpr (Add) {
            uint2 word=*reinterpret_cast<const uint2*>(add+t);
            B inc[4];
            memcpy(inc,&word,8);
            #pragma unroll
            for(int i=0;i<4;++i) vals[j][i]=bf(vals[j][i])+float(inc[i]);
            memcpy(&chunk,vals[j],16);
            *reinterpret_cast<float4*>(x+t)=chunk;
        }
    }
    float a[4];
    #pragma unroll
    for(int i=0;i<4;++i) {
        float first=vals[0][i],second=vals[1][i];
        float sum=__fmaf_rn(first,first,__fmul_rn(second,second));
        if(d<512) {
            float last=vals[2][i];
            sum=__fmaf_rn(last,last,sum);
        }
        a[i]=sum;
    }
    float total=(a[0]+a[2])+(a[1]+a[3]);
    #pragma unroll
    for(int step=16;step;step/=2) total+=__shfl_xor_sync(0xffffffff,total,step);
    __shared__ float sums[8];
    if (threadIdx.x%32==0) sums[threadIdx.x/32]=total;
    __syncthreads();
    total=sums[threadIdx.x%8];
    #pragma unroll
    for(int step=4;step;step/=2) total+=__shfl_xor_sync(0xffffffff,total,step);
    float scale=rsqrtf(__fdividef(total,2560.f)+eps);
    #pragma unroll
    for (int j=0;j<3;++j) {
        unsigned t=j*1024+d;
        if (t>=2560) continue;
        uint2 word=*reinterpret_cast<const uint2*>(weight+t);
        B w[4],result[4];
        memcpy(w,&word,8);
        #pragma unroll
        for(int i=0;i<4;++i) result[i]=B(vals[j][i]*scale*float(w[i]));
#ifdef MUXRT_DENSE_NVFP4
        if constexpr(Pack) {
            pack_norm(y,result,t,global);
            continue;
        }
#endif
        memcpy(&word,result,8);
        *reinterpret_cast<uint2*>(y+t)=word;
    }
}
template<bool Round=false>
__global__ void combine(const B* y,float* residual,unsigned count) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<count) residual[i]=(Round ? bf(residual[i]) : residual[i])+__bfloat162float(y[i]);
}

__global__ void activate(const B* in,B* out,unsigned width) {
    unsigned col=blockIdx.y*256+threadIdx.x;
    unsigned row=blockIdx.x;
    auto src=in+row*2*width+col;
    float a=__bfloat162float(src[0]);
    out[row*width+col]=__float2bfloat16(__fdividef(a,1.f+expf(-a))*__bfloat162float(src[width]));
}


__global__ void select_ends(const float* x,float* residual,unsigned boundary,unsigned n) {
    const unsigned i=blockIdx.x*256+threadIdx.x;
    const unsigned row=blockIdx.y;
    const unsigned src=(row || !boundary ? n : boundary)-1;
    residual[row*2560+i]=x[src*2560+i];
}

__global__ void finish_ends(const B* add,const float* residual,float* x,unsigned boundary,unsigned n) {
    const unsigned i=blockIdx.x*256+threadIdx.x;
    const unsigned row=blockIdx.y;
    const unsigned dst=(row || !boundary ? n : boundary)-1;
    x[dst*2560+i]=residual[row*2560+i]+float(add[row*2560+i]);
}

#ifdef MUXRT_DENSE_FP4_TILES
template<unsigned K,class Weight>
inline void striped(const Weight& w,unsigned char* packed,B* out,unsigned n) {
    namespace tile=muxrt::cuda::nvfp4::decode;
    constexpr unsigned rows=2560;
    auto op=n==1 ? tile::product<K,1,32> : n==2 ? tile::product<K,2,32> : tile::product<K,8,32>;
    auto codes=reinterpret_cast<unsigned*>(packed);
    op<<<rows/32,64>>>(w.tiles,codes,codes+n*K/8,w.fp4.alpha,out,rows,n);
}
#endif

class Plan {
    muxrt::cuda::TerminalRows<Shape::max_width,Shape::span*Shape::max_width> terminal;
    // cuBLAS may change the reduction order at small M. Compare each
    // shape on its first long prefill and retain the decision locally.
    enum class Tail : unsigned char { unknown, full, compact };
    Tail reductions[Shape::span_width][Shape::span*Shape::span_width+1]={};
    unsigned cache_tokens=0;
    const float2* rotary=nullptr;
    B* restored=nullptr;
    B* view_arena=nullptr;
    Json view_report=Json::array();
    muxrt::cuda::Bf16PanelPlan<4> panels;
    muxrt::cuda::Bf16SwiGLU activation;
    bool row_reduction=false;
    unsigned attention_sms=0;
    bool full_bf16=false, dual_decode=false, grouped_post_norm=false;
#ifdef MUXRT_SHORT_BF16
    muxrt::cuda::ShortBf16Plan<4> short_plan;
#endif
    muxrt::cuda::Bf16Gemm gemm;
#ifdef MUXRT_DENSE_NVFP4
    muxrt::cuda::nvfp4::Gemm fp4;
#endif
    static std::string release_digest(const Json& plan,const std::string& name) {
        if (!plan.contains("release")) return {};
        const auto& objects=plan.at("release");
        if (!objects.contains(name)) return {};
        const auto& item=objects.at(name);
        if (!item.contains("sha256") || !item.at("sha256").is_string()) return {};
        auto digest=item.at("sha256").get<std::string>();
        if (digest.size()!=64 || digest.find_first_not_of("0123456789abcdef")!=std::string::npos)
            return {};
        return digest;
    }
    static Json timing_identity(const Json& plan,const muxrt_cuda_device_v1& hardware) {
        const char* gpu=std::getenv("CUDA_VISIBLE_DEVICES");
        if (!gpu || std::strncmp(gpu,"GPU-",4)!=0) return nullptr;
        auto digest=release_digest(plan,"worker");
        if (digest.empty()) return nullptr;
        return Json::array({digest,gpu,muxrt::cuda::device_report<Json>(hardware)});
    }
public:
    Json restore_timings(const Json& plan,const Shape& shape,const muxrt_cuda_device_v1& hardware) {
        Json hits=Json::object();
        const char* root=std::getenv("MUXRT_CACHE");
        if (!root || !*root) return hits;
        auto identity=timing_identity(plan,hardware);
        if (identity.is_null()) return hits;
#ifdef MUXRT_FLASHINFER_ACTIVATION
        hits["swiglu"]=activation.attach_cache(root,identity.dump());
#endif
        if (!dual_decode) return hits;
        // Register the matrix geometry before the first prompt. A compact
        // tail or a restored layer may otherwise change first-use order.
        const unsigned h=shape.hidden,q=shape.q_size(),k=shape.kv_size(),inner=shape.inner;
        const std::array<muxrt::cuda::ProjectionSite,4> sites{{
            {q+2*k,h,16},{h,q,16},{2*inner,h,16},{h,inner,32}
        }};
        identity.push_back({shape.projection_bytes,shape.prefill_layers,shape.pair_layers});
        if (shape.measured_bytes) identity.push_back(shape.measured_bytes);
        if (!view_report.empty()) {
            identity.push_back(shape.prefill_probe);
            for (const auto& group:view_report) identity.push_back(group.at("copies"));
        }
        const auto key=identity.dump();
#ifdef MUXRT_SHORT_BF16
        hits["direct"]=short_plan.attach_cache(root,key,gemm,sites);
#endif
        if (restored && row_reduction) {
            auto result=panels.attach_cache(root,key,gemm,sites);
            hits["panel_short"]=result.short_rows;
            hits["panel_long"]=result.long_rows;
        }
        return hits;
    }
    void begin_prefill() {
        activation.begin();
        if (restored) panels.begin();
#ifdef MUXRT_SHORT_BF16
        short_plan.begin();
#endif
    }
    void finish_prefill() {
        activation.finish();
        if (restored) panels.finish();
#ifdef MUXRT_SHORT_BF16
        short_plan.finish();
#endif
    }
    template<class Layers>
    void upload_projections(const Checkpoint& cp,Layers& layers,muxrt::ProgramMemory& pool) {
        namespace tiles=muxrt::cuda::bf16_rows;
        const auto& s=cp.shape;
        restored=static_cast<B*>(pool.take(s.projection_scratch(),"BF16 projection scratch"));
        auto* used=reinterpret_cast<unsigned*>(restored+size_t(2)*s.inner*s.hidden);
        auto* dst=static_cast<unsigned*>(pool.take(s.projection_bytes,"BF16 single-copy projections"));
        size_t left=s.projection_bytes/sizeof(unsigned);
        // An optional load-time probe populates this same arena later.
        if (s.prefill_bytes())
            view_arena=static_cast<B*>(pool.take(s.prefill_bytes(),"BF16 prefill views"));
        auto* views=view_arena;
        const unsigned prefix_layers=s.prefill_probe ? 0 : s.prefill_layers;
        auto group=[&](unsigned*& output,unsigned k,std::initializer_list<std::string> names,
                       Matrix* view=nullptr) {
            Uploads uploads;
            size_t count=0;
            for (const auto& name:names) {
                const auto& t=cp.get(name);
                require((count*sizeof(B)+t.bytes)<=s.projection_scratch()-sizeof(unsigned),
                        "projection exceeds shared scratch");
                uploads.add(t,restored+count,false);
                count+=t.bytes/sizeof(B);
            }
            uploads.finish();
            if (view) {
                check(cudaMemcpyAsync(views,restored,count*sizeof(B),cudaMemcpyDeviceToDevice));
                *view=views;
                views+=count;
            }
            const unsigned tiles_count=count/tiles::tile_elements;
            const size_t fixed=size_t(tiles_count)*tiles::fixed_words;
            require(left>=fixed,"projection exceeds inspected size");
            const unsigned capacity=(left-fixed)/tiles::spill_words;
            check(cudaMemsetAsync(used,0,sizeof(unsigned)));
            auto encode=k==s.inner ? tiles::encode_standalone<32> : tiles::encode_standalone<16>;
            encode<<<tiles_count/4,128>>>(restored,dst,tiles_count,k,used,capacity);
            unsigned spills;
            check(cudaMemcpy(&spills,used,sizeof(unsigned),cudaMemcpyDeviceToHost));
            require(spills<=capacity,"projection exceptions exceed inspected size");
            output=dst;
            dst+=fixed+spills*tiles::spill_words;
            left-=fixed+spills*tiles::spill_words;
        };
        for (unsigned i=0;i<s.layers;++i) {
            auto& b=layers[i];
            const auto prefix="model.layers."+std::to_string(i)+".";
            const auto a=prefix+"self_attn.",m=prefix+"mlp.";
            group(b.pair_q,s.hidden,{a+"q_proj",a+"k_proj",a+"v_proj"},i<prefix_layers ? &b.q.bf16 : nullptr);
            group(b.pair_o,s.q_size(),{a+"o_proj"},i<prefix_layers ? &b.o.bf16 : nullptr);
            group(b.pair_gate,s.hidden,{m+"gate_proj",m+"up_proj"});
            group(b.pair_down,s.inner,{m+"down_proj"});
        }
        require(!left,"projection storage changed during load");
    }

    const Json& prefill_views() const { return view_report; }
    bool views_restored=false;

    template<class Layers>
    void place_views(const Shape& s,Layers& layers,const muxrt_cuda_device_v1& device,
                     float* stage,float* projection,const Json& plan,const Checkpoint& cp) {
        if (!view_arena || !s.prefill_probe) return;
        muxrt::cuda::Bf16Views views;
        for (auto& b:layers) {
            views.add({s.q_size()+2*s.kv_size(),s.hidden,16},b.pair_q,&b.q.bf16);
            views.add({s.hidden,s.q_size(),16},b.pair_o,&b.o.bf16);
            views.add({2*s.inner,s.hidden,16},b.pair_gate,&b.gate.bf16);
            views.add({s.hidden,s.inner,32},b.pair_down,&b.down.bf16);
        }
        auto layout=s.window_workspace();
        const char* root=std::getenv("MUXRT_CACHE");
        std::string key;
        if (root && *root) {
            auto identity=timing_identity(plan,device);
            if (!identity.is_null()) {
                // Record only content digests, never shard names or paths.
                for (const auto& name:cp.files) {
                    auto digest=release_digest(plan,name);
                    if (digest.empty()) { identity=nullptr; break; }
                    identity.push_back(digest);
                }
                if (!identity.is_null()) key=identity.dump();
            }
        }
        auto result=views.prepare(gemm,device,s.prefill_probe,view_arena,s.prefill_bytes()/sizeof(B),
            restored,2ull*s.inner*s.hidden,reinterpret_cast<B*>(stage),layout.stage*2,
            reinterpret_cast<B*>(projection),layout.projection*2,root ? root : "",key);
        views_restored=result.restored;
        for (size_t i=0;i<result.costs.size();++i) {
            const auto& cost=result.costs[i];
            const auto& site=result.sites[i];
            view_report.push_back({{"rows",site.m},{"columns",site.k},{"lanes",site.lanes},
                                   {"bytes",cost.bytes},{"copies",result.counts[i]},
                                   {"available",cost.copies},{"saving_us",cost.saving}});
        }
    }

    template<class Layers>
    void prepare(const Shape& shape,const Layers& layers,muxrt::ProgramMemory& pool,
                 const muxrt_cuda_device_v1& hardware) {
        auto table=static_cast<float2*>(pool.take(shape.rotary_bytes(),"rotary coefficients"));
        cache_tokens=shape.context;
        coefficients<<<cache_tokens,64>>>(shape.theta,table);
        check(cudaGetLastError());
        rotary=table;
        // cuBLAS can reduce partial sums in BF16 at widths 17-20.
        // The widened cached kernel always combines them in FP32.
        // The verified reduction policy also covers projections restored
        // from single-copy storage, which have no permanent BF16 pointer.
        check(activation.prepare(shape.inner,&hardware));
        attention_sms=hardware.sms;
        full_bf16=shape.full_reduction;
        grouped_post_norm=full_bf16 && !shape.striped_post;
        if (full_bf16) {
            // Keep the decode reduction tree independent of the number
            // of resident caches. Layout selection only changes weight reads.
            dual_decode=hardware.major==12 && hardware.minor==0;
            row_reduction=dual_decode && shape.row_cache();
            if (restored && row_reduction)
                panels.prepare(hardware,shape.window_workspace().projection*sizeof(float)/sizeof(B));
#ifdef MUXRT_SHORT_BF16
            if (dual_decode) short_plan.prepare(shape.window_workspace().projection*sizeof(float)/sizeof(B));
#endif
        }
#ifdef MUXRT_DENSE_NVFP4
        if (layers.front().q.fp4.codes) {
            require(hardware.major>=10,"native NVFP4 requires Blackwell or later");
            return fp4.prepare(pool.take(fp4.workspace_bytes,"NVFP4 GEMM workspace"));
        }
#endif
        // Each pair shares one GEMM without copying or repacking the weights.
        if (!restored) for (const auto& b:layers) {
            require(b.q.bf16+shape.q_size()*shape.hidden==b.k.bf16 && b.k.bf16+shape.kv_size()*shape.hidden==b.v.bf16 &&
                    b.gate.bf16+shape.inner*shape.hidden==b.up.bf16,"expected adjacent QKV and gate/up weights");
        }
        void* workspace=shape.scratchless_bf16() ? nullptr :
            pool.take(muxrt::cuda::Bf16Gemm::workspace_bytes,"BF16 GEMM workspace");
        gemm.prepare(workspace,full_bf16);
    }

    template<unsigned Rows,unsigned Columns>
    struct ProjectionSize {
        static constexpr unsigned rows=Rows, columns=Columns;
    };

    // Shared projection rows retain absolute page offsets. Group at most two
    // causal spans per launch. The last group may contain just one prompt.
    template<class Pair>
    static void shared_spans(unsigned total,const unsigned* ends,Pair pair) {
        static_assert(Shape::max_width==4 && Shape::span_width==2);
        pair(0,ends[1],ends[0]);
        pair(ends[1],total-ends[1],ends[2]==total ? 0 : ends[2]-ends[1]);
    }

    // Share BF16 projection, activation and residual code across the
    // row-cache profiles. Attention geometry is fixed at instantiation.
    template<bool Mha,class Layer>
    void rows(const Layer& b, bool first, Matrix next, bool initialize, unsigned boundary, unsigned n,
               float eps, const muxrt::cuda::Position* positions, const uint32_t* pages, float* x,
               float* stage, float* q, float* k, float* v, float* attention, float* up, bool need_logits, bool wide_decode, const unsigned* ends, muxrt::cuda::BatchPrefix prefix) {
        constexpr unsigned h=Mha ? 2048 : 1024, qd=2048, inner=Mha ? 8192 : 3072;
        auto norm=reinterpret_cast<B*>(stage);
        auto out=reinterpret_cast<B*>(up);
        auto context=reinterpret_cast<B*>(attention);
        auto keys=static_cast<B*>(b.keys), values=static_cast<B*>(b.values);
        // A two-token prompt has a causal dependency. Only independent
        // decode rows can reuse the one-row weight traversal.
        const bool decode=wide_decode || n==(boundary ? 2 : 1);
        auto project=[&](const auto& w,const unsigned* cache,const B* input,auto shape) {
            constexpr unsigned rows=decltype(shape)::rows, columns=decltype(shape)::columns;
            constexpr unsigned lanes=columns==inner ? 32 : 16;
            namespace tiles=muxrt::cuda::bf16_rows;
            Matrix weight=w.bf16;
            if (decode && cache) {
                auto run=[&](auto standalone) {
                    constexpr bool single=decltype(standalone)::value;
                    auto launch=n==1 ? tiles::product<columns,rows,lanes,1,true,single>
                                     : n==2 ? tiles::product<columns,rows,lanes,2,true,single>
                                     : n==3 ? tiles::product<columns,rows,lanes,3,true,single>
                                            : tiles::product<columns,rows,lanes,4,true,single>;
                    launch<<<rows*lanes/128,128>>>(cache,weight,input,out);
                };
                if (restored) run(std::true_type{});
                else run(std::false_type{});
                return;
            }
            // A retained view and a freshly restored matrix have different
            // cache histories. Keep the original direct path for short views.
            if (restored && weight && n<=256) {
                gemm.product(weight,input,out,rows,columns,n);
                return;
            }
            if (restored && !weight) {
                if (panels.try_product<lanes>(gemm,cache,restored,input,out,rows,columns,n)) return;
                constexpr unsigned count=rows*columns/256;
                tiles::materialize<lanes><<<count/4,128>>>(cache,restored,count,columns);
                weight=restored;
            }
            if (decode && row_reduction) {
                // Uncached layers follow the row cache's FP32 reduction
                // tree even when the entire cache is absent.
                namespace raw=muxrt::cuda::bf16_dual;
                auto launch=n==1 ? raw::product<columns,lanes,1>
                                 : n==2 ? raw::product<columns,lanes,2>
                                 : n==3 ? raw::product<columns,lanes,3>
                                        : raw::product<columns,lanes,4>;
                launch<<<rows*lanes/128,128>>>(weight,input,out,rows);
            } else if (n==1 && columns!=inner)
                muxrt::cuda::bf16_vector_product<columns><<<rows/2,32>>>(weight,input,out);
#ifdef MUXRT_SHORT_BF16
            else if (!short_plan.try_product(gemm,weight,input,out,rows,columns,n))
#else
            else
#endif
                gemm.product(weight,input,out,rows,columns,n);
        };
        if (first || initialize)
            grouped_rms<false,false,false,h><<<n,h/8>>>(x,b.input,norm,eps);
        project(b.q,b.pair_q,norm,ProjectionSize<Mha ? 3*qd : 4096,h>{});
        auto share_kv=[&] {
            if (prefix.length) check(muxrt::cuda::replicate_prefix<Mha ? qd : 1024,Shape::page>(
                positions,pages,keys,values,prefix,n,cudaStreamPerThread));
        };
        if constexpr (Mha) {
            append_mha64<<<dim3(n,32),32>>>(out,norm,positions,rotary,pages,keys,values);
            share_kv();
            check(cudaGetLastError());
            if (!next && !need_logits) return;
            if (decode) {
                check(muxrt::cuda::bf16_mha64<true>(positions,pages,norm,keys,values,context,n,32));
            } else {
                const unsigned pair[]={boundary,n};
                const unsigned width=ends ? (ends[2]==n ? 3 : 4) : (boundary ? 2 : 1);
                check(muxrt::cuda::bf16_mha64_batch(positions,pages,norm,keys,values,
                    context,n,32,ends ? ends : (boundary ? pair : pair+1),width,nullptr,attention_sms));
            }
        } else if (decode) {
            rotate_decode<16><<<dim3(n,6),dim3(32,4)>>>(out,q,k,v,b.q_norm,b.k_norm,
                positions,eps,rotary);
            check(muxrt::cuda::bf16_split_decode<2>(positions,pages,q,k,v,keys,values,
                context,8,cache_tokens,stage,Shape::span*Shape::span_width*qd/2,nullptr,n,
                muxrt::cuda::bf16_detail::ScalarStore{},muxrt::cuda::DecodeSplit::fixed_eight));
        } else {
            append_rotary<16><<<dim3(n,6),dim3(32,4)>>>(out,norm,b.q_norm,b.k_norm,
                positions,eps,rotary,pages,keys,values);
            share_kv();
            if (!next && !need_logits) {
                check(cudaGetLastError());
                return;
            }
            auto pair=[&](unsigned offset,unsigned count,unsigned split) {
                check(muxrt::cuda::bf16_span_prefill(positions+offset,pages,norm+offset*qd,
                    keys,values,context+offset*qd,count,16,8,nullptr,split));
            };
            if (ends) shared_spans(n,ends,pair);
            else pair(0,n,boundary);
        }
        auto finish=[&](const B* input,float* residual) {
            project(b.o,b.pair_o,input,ProjectionSize<h,qd>{});
            grouped_rms<true,false,false,h><<<n,h/8>>>(residual,b.post,norm,eps,out);
            project(b.gate,b.pair_gate,norm,ProjectionSize<2*inner,h>{});
            activation.run<inner>(out,norm,n,cudaStreamPerThread,!decode);
            project(b.down,b.pair_down,norm,ProjectionSize<h,inner>{});
            if (next) grouped_rms<true,false,false,h,true><<<n,h/8>>>(residual,next,norm,eps,out);
            else combine<Mha><<<n*h/256,256>>>(out,residual,n*h);
        };
        if (next || decode || !full_bf16 || n<256) {
            finish(context,x);
        } else {
            // The selected MLP fits before the full attention context.
            // The terminal buffer and KV scratch are dead until readout.
            static_assert(Shape::max_width*inner<=Shape::span*Shape::span_width*qd);
            const unsigned pair[]={boundary,n};
            const unsigned width=ends ? (ends[2]==n ? 3 : 4) : (boundary ? 2 : 1);
            terminal.run<h,qd>(n,ends ? ends : pair+!boundary,width,x,context,q,norm,
                reinterpret_cast<unsigned*>(k),[&](unsigned count,const B* input,float* residual) {
                    n=count;
                    finish(input,residual);
                },cudaStreamPerThread);
        }
        check(cudaGetLastError());
    }

    template<class Layer>
    void run(const Layer& b, bool first, Matrix next, bool initialize, unsigned boundary, unsigned n, float eps,
             const muxrt::cuda::Position* positions, const uint32_t* pages, float* x,
             float* stage, float* q, float* k, float* v, float* attention,
             float* up, bool need_logits, bool wide_decode=false, const unsigned* ends=nullptr) {
        constexpr unsigned h=2560, qd=4096, kd=1024, inner=9728;
        // Gate and up projections share the same BF16 output buffer.
        auto out=reinterpret_cast<B*>(up);
        const unsigned total=n, width=boundary ? 2 : 1;
        auto& policy=reductions[width-1][total];
        bool compact=!ends && !next && policy==Tail::compact;
#ifdef MUXRT_DENSE_NVFP4
        // The NVFP4 plan already excludes split-K reductions.
        if (!next && total>=128 && b.o.fp4.codes) compact=true;
#endif
        // A one-row BF16 product can select GEMV with a different reduction.
        // Use the same two-row GEMM for the comparison and terminal work.
        const unsigned tail_rows=b.o.bf16 ? 2 : width;
        const bool probe=!ends && first && total>=(boundary ? 288u : 512u) &&
                         policy==Tail::unknown && b.o.bf16;
        auto changed=reinterpret_cast<unsigned*>(k);
        // Each nonterminal layer leaves its residual in x and prepares the next
        // normalized input in scratch. A resumed turn owns only x, so it
        // must regenerate that input even in the middle of a prompt.
        // The first 16 MiB holds one of QKV input, span queries, split
        // decode partials or packed projections. The adjacent attention
        // output survives packing the O input. Only the later BF16 MLP
        // spans both regions. Compact residuals and probes stay in q.
        auto norm=reinterpret_cast<B*>(stage);
        auto scratch=norm;
        auto span_queries=norm;
        static_assert(h<=qd && inner*9/16<=qd*sizeof(B));

        // Only independent one-token rows may share the weight traversal.
        // A compacted prefill can also have two output rows.
        const bool dual=dual_decode && (wide_decode || (boundary==1 && total==2));
        namespace paired=muxrt::cuda::bf16_dual;
        auto project=[&](const auto& weight,const B* input,unsigned rows,unsigned columns,bool test=false,
                         const unsigned* cache=nullptr) {
#ifdef MUXRT_DENSE_NVFP4
            if (weight.fp4.codes)
                return fp4.product(weight.fp4,input,out,rows,columns,n,reinterpret_cast<unsigned char*>(scratch));
#endif
            // Keep GEMM for causal spans, compact tails and the one-row
            // down projection. Its reduction differs from strided FP32.
            if (cache && (dual || (n==1 && columns!=inner && !compact))) {
                auto launch=[&](auto shape,auto count) {
                    constexpr unsigned m=decltype(shape)::rows, k=decltype(shape)::columns;
                    constexpr unsigned inputs=decltype(count)::value;
                    constexpr unsigned lanes=k==inner ? 32 : 16;
                    constexpr unsigned threads=k==inner && inputs==4 ? 32 : 128;
                    muxrt::cuda::bf16_rows::product<k,m,lanes,inputs><<<m*lanes/threads,threads>>>(
                        cache,weight.bf16,input,out);
                };
                auto select=[&](auto count) {
                    if (columns==h) launch(ProjectionSize<qd+2*kd,h>{},count);
                    else if (columns==qd) launch(ProjectionSize<h,qd>{},count);
                    else launch(ProjectionSize<h,inner>{},count);
                };
                if (n==1) select(std::integral_constant<unsigned,1>{});
                else if (n==2) select(std::integral_constant<unsigned,2>{});
                else if (n==3) select(std::integral_constant<unsigned,3>{});
                else select(std::integral_constant<unsigned,4>{});
                return;
            }
            if (dual) {
                auto launch=[&](auto count) {
                    constexpr unsigned inputs=decltype(count)::value;
                    if (columns==h) paired::product<h,16,inputs><<<rows/8,128>>>(weight.bf16,input,out,rows);
                    else if (columns==qd) paired::product<qd,16,inputs><<<rows/8,128>>>(weight.bf16,input,out,rows);
                    else paired::product<inner,32,inputs><<<rows/4,128>>>(weight.bf16,input,out,rows);
                };
                if (n==2) launch(std::integral_constant<unsigned,2>{});
                else if (n==3) launch(std::integral_constant<unsigned,3>{});
                else launch(std::integral_constant<unsigned,4>{});
                return;
            }
            if (!compact && n==1 && columns==h) {
                muxrt::cuda::bf16_vector_product<h><<<rows/2,32>>>(weight.bf16,input,out);
                return;
            }
            if (!compact && n==1 && columns==qd) {
                muxrt::cuda::bf16_vector_product<qd><<<rows/2,32>>>(weight.bf16,input,out);
                return;
            }
            // A tile check compares two full products. The compact-tail
            // check below must also run when the tile plan handled down.
#ifdef MUXRT_SHORT_BF16
            if (columns!=inner || !short_plan.try_product(gemm,weight.bf16,input,out,rows,columns,n))
#endif
                gemm.product(weight.bf16,input,out,rows,columns,n);
            if (test) {
                // The dedicated decode buffer fits the largest two-row probe.
                auto reduced=reinterpret_cast<B*>(q);
                gemm.product(weight.bf16,input,reduced,rows,columns,tail_rows);
                muxrt::cuda::compare_projection<<<tail_rows*rows/256,256>>>(out,reduced,changed);
            }
        };

        // A short prompt still has causal dependencies between tokens.
        // Only one token per independent session is a decode step.
        const bool decode=wide_decode || n==width;
        const bool span=!decode;
#ifdef MUXRT_DENSE_NVFP4
        const bool fused=b.q.fp4.codes;
        auto packed_input=[&](const auto& w,unsigned rows) {
#ifdef MUXRT_DENSE_FP4_TILES
            if (n<=8 && w.tiles) {
                namespace tile=muxrt::cuda::nvfp4::decode;
                auto launch=n==1 ? tile::product<h,1> : n==2 ? tile::product<h,2> : tile::product<h,8>;
                auto codes=reinterpret_cast<const unsigned*>(scratch);
                launch<<<rows/32,64>>>(w.tiles,codes,codes+n*h/8,w.fp4.alpha,out,rows,n);
                return;
            }
#endif
            fp4.packed_product(w.fp4,out,rows,h,n,reinterpret_cast<unsigned char*>(scratch));
        };
        if (fused) {
            if (first) post_rms<false,true><<<n,256>>>(x,b.input,scratch,eps,nullptr,b.q.fp4.global);
            else if (initialize) grouped_rms<false,true><<<n,512>>>(x,b.input,scratch,eps,nullptr,b.q.fp4.global);
            packed_input(b.q,qd+2*kd);
        } else
#endif
        {
            if (first) post_rms<<<n,256>>>(x,b.input,norm,eps);
            else if (initialize) grouped_rms<<<n,512>>>(x,b.input,norm,eps);
            project(b.q,norm,qd+2*kd,h,false,b.pair_q);
        }

        // A single NVFP4 row keeps its normal decode reduction. The
        // other session can still share all four projection launches.
        // For a KV-only tail, append both sessions without splitting.
#ifdef MUXRT_DENSE_NVFP4
        const bool mixed=fused && span && boundary && (boundary==1 || boundary+1==total)
                         && (next || need_logits);
#else
        constexpr bool mixed=false;
#endif
        const unsigned single=boundary==1 ? 0 : total-1;
        const unsigned start=mixed && boundary==1 ? 1 : 0;
        const unsigned prompt_rows=mixed ? total-1 : total;
        if (mixed)
            rotate_decode<<<dim3(1,10),dim3(32,4)>>>(out+single*(qd+2*kd),q,k,v,b.q_norm,b.k_norm,
                positions+single,eps,rotary);
        if (span)
            append_rotary<<<dim3(prompt_rows,10),dim3(32,4)>>>(out+start*(qd+2*kd),span_queries+start*qd,b.q_norm,b.k_norm,
                positions+start,eps,rotary,pages,static_cast<B*>(b.keys),static_cast<B*>(b.values));
        else
            rotate_decode<<<dim3(n,10),dim3(32,4)>>>(out,q,k,v,b.q_norm,b.k_norm,positions,eps,rotary);
        // A nonterminal prompt chunk only commits KV. In the last
        // layer the span kernel above has finished producing both caches.
        // Decode instead appends its KV inside split_decode below.
        if (!next && span && !need_logits) {
            check(cudaGetLastError());
            return;
        }
        if (decode) {
            // Projection scratch is idle between rotary embedding and output packing.
            constexpr size_t elements=Shape::span*Shape::span_width*qd*sizeof(B)/sizeof(float);
            static_assert(elements>=Shape::max_width*muxrt::cuda::split_elements(8));
            auto split=[&](auto dest,auto... options) {
                check(muxrt::cuda::bf16_split_decode(positions,pages,q,k,v,static_cast<B*>(b.keys),
                      static_cast<B*>(b.values),dest,8,cache_tokens,reinterpret_cast<float*>(scratch),
                      elements,nullptr,n,options...));
            };
#ifdef MUXRT_DENSE_NVFP4
            // Preserve the single-row reduction when a peer joins or exits.
            // A BF16 rounding change here can flip a packed E2M1 code.
            if (fused) split(reinterpret_cast<unsigned char*>(attention),AttentionPack{b.o.fp4.global},
                             muxrt::cuda::DecodeSplit::fixed_eight);
            else
#endif
            if (dual) split(reinterpret_cast<B*>(attention),muxrt::cuda::bf16_detail::ScalarStore{},
                            muxrt::cuda::DecodeSplit::fixed_eight);
            else split(reinterpret_cast<B*>(attention));
        } else if (compact) {
            // Prompt K/V rows were appended by rotate. The final layer only
            // needs the last query of each session. Preserve the 128-key
            // attention reduction even when issuing just one query.
            for (unsigned i=0;i<width;++i) {
                const unsigned last=(i || !boundary ? total : boundary)-1;
                if (mixed && last==single) continue;
                check(muxrt::cuda::bf16_span_prefill(positions+last,pages,
                      span_queries+last*qd,static_cast<B*>(b.keys),
                      static_cast<B*>(b.values),reinterpret_cast<B*>(attention)+i*qd,1,32,8));
            }
        } else if (ends) {
            // Positions hold absolute page-table offsets. Slice only the
            // query and output rows, preserving the page table base.
            auto pair=[&](unsigned offset,unsigned count,unsigned split) {
                check(muxrt::cuda::bf16_span_prefill(positions+offset,pages,span_queries+offset*qd,
                    static_cast<B*>(b.keys),static_cast<B*>(b.values),
                    reinterpret_cast<B*>(attention)+offset*qd,count,32,8,nullptr,split));
            };
            shared_spans(total,ends,pair);
        } else {
            check(muxrt::cuda::bf16_span_prefill(positions+start,pages,span_queries+start*qd,static_cast<B*>(b.keys),
                  static_cast<B*>(b.values),reinterpret_cast<B*>(attention)+start*qd,
                  prompt_rows,32,8,nullptr,mixed ? 0 : boundary));
        }
        if (mixed) {
            // Span queries are dead, so split partials can reuse scratch.
            // The second output moves to slot one in a compact tail.
            const unsigned target=compact && single ? 1 : single;
            check(muxrt::cuda::bf16_split_decode(positions+single,pages,q,k,v,static_cast<B*>(b.keys),
                  static_cast<B*>(b.values),reinterpret_cast<B*>(attention)+target*qd,8,cache_tokens,
                  reinterpret_cast<float*>(scratch),muxrt::cuda::split_elements(8)));
        }
        if (probe) check(cudaMemsetAsync(changed,0,sizeof(unsigned)));
        if (compact) {
            // A single prompt needs just one attention result. Give the
            // unused GEMM row defined inputs and commit only the real row.
            if (tail_rows>width)
                check(cudaMemsetAsync(reinterpret_cast<B*>(attention)+qd,0,qd*sizeof(B)));
            select_ends<<<dim3(h/256,tail_rows),256>>>(x,q,boundary,total);
            n=tail_rows;
        }
#ifdef MUXRT_DENSE_NVFP4
#ifdef MUXRT_DENSE_FP4_TILES
        if (decode && b.o.tiles) striped<qd>(b.o,reinterpret_cast<unsigned char*>(attention),out,n);
        else
#endif
        if (decode && fused) fp4.packed_product(b.o.fp4,out,h,qd,n,reinterpret_cast<unsigned char*>(attention));
        else
#endif
            project(b.o,reinterpret_cast<B*>(attention),h,qd,probe,b.pair_o);
#ifdef MUXRT_DENSE_NVFP4
        if (fused) {
            post_rms<true,true><<<n,256>>>(compact ? q : x,b.post,scratch,eps,out,b.gate.fp4.global);
            packed_input(b.gate,2*inner);
        } else
#endif
        {
            if (grouped_post_norm) grouped_rms<true,false,true><<<n,512>>>(compact ? q : x,b.post,norm,eps,out);
            else post_rms<true><<<n,256>>>(compact ? q : x,b.post,norm,eps,out);
            if (dual && b.pair_gate) {
                auto gate_product=n==2 ? paired::cached_product<h,2*inner,2>
                                 : n==3 ? paired::cached_product<h,2*inner,3>
                                        : paired::cached_product<h,2*inner,4>;
                gate_product<<<2*inner/64,128>>>(b.pair_gate,b.gate.bf16,norm,out);
            } else if (decode && !wide_decode && b.pair_gate) {
                auto gate_product=n==1 ? muxrt::cuda::bf16_pair::vector_product<h,2*inner>
                                       : muxrt::cuda::bf16_pair::product<h,2*inner>;
                gate_product<<<2*inner/64,128>>>(b.pair_gate,b.gate.bf16,norm,out);
            } else if (b.pair_gate && !compact && n<=(full_bf16 ? 32u : 16u)) {
                // Larger cuBLAS shapes can change reduction order. Keep
                // terminal probes and their compact replays on the same GEMM.
                auto short_gate=n<=8 ? muxrt::cuda::bf16_pair::span_product<h,2*inner,1>
                                     : n<=16 ? muxrt::cuda::bf16_pair::span_product<h,2*inner,2>
                                     : n<=24 ? muxrt::cuda::bf16_pair::span_product<h,2*inner,3>
                                             : muxrt::cuda::bf16_pair::span_product<h,2*inner,4>;
                short_gate<<<2*inner/64,128>>>(b.pair_gate,b.gate.bf16,norm,out,n);
            } else project(b.gate,norm,2*inner,h,probe);
        }
#ifdef MUXRT_DENSE_NVFP4
        if (b.down.fp4.codes) {
            // Packing consumes both halves of out before GEMM overwrites it.
            auto packed=reinterpret_cast<unsigned char*>(scratch);
#ifdef MUXRT_DENSE_FP4_TILES
            if (decode && b.down.tiles) {
                muxrt::cuda::nvfp4::pack<true><<<(n*inner/4+127)/128,128>>>(
                    out,packed,packed+n*inner/2,n,inner/16,b.down.fp4.global);
                striped<inner>(b.down,packed,out,n);
            } else
#endif
                fp4.product<true>(b.down.fp4,out,out,h,inner,n,packed);
        } else
#endif
        {
            auto middle=reinterpret_cast<B*>(stage);
            if (span && !compact) activation.run<inner>(out,middle,n,cudaStreamPerThread);
            else activate<<<dim3(n,inner/256),256>>>(out,middle,inner);
            project(b.down,middle,h,inner,probe,b.pair_down);
        }
        if (probe) {
            unsigned mismatch;
            check(cudaMemcpy(&mismatch,changed,sizeof(mismatch),cudaMemcpyDeviceToHost));
            policy=mismatch ? Tail::full : Tail::compact;
        }
        if (compact) finish_ends<<<dim3(h/256,width),256>>>(out,q,x,boundary,total);
#ifdef MUXRT_DENSE_NVFP4
        else if (fused && next)
            grouped_rms<true,true><<<n,512>>>(x,next,scratch,eps,out,(&b+1)->q.fp4.global);
#endif
        else if (next) grouped_rms<true><<<n,512>>>(x,next,norm,eps,out);
        else combine<<<n*h/256,256>>>(out,x,n*h);
        check(cudaGetLastError());
    }
};
} // namespace dense::window
