#pragma once
#include "checkpoint.hpp"
#include <muxrt/generation.hpp>
#include <muxrt/cuda_fixed_pool.hpp>
#include <muxrt/cuda_swappable_arena.hpp>
#include <muxrt/cuda_lookahead.hpp>
#include <muxrt/cuda_device_profile.hpp>
#include <muxrt/paged_turn.cuh>
#include <muxrt/bf16_prefix.cuh>
#include "routed.cuh"
#include "readout.cuh"
#include <muxrt/greedy.cuh>
#include <muxrt/stream_interval.cuh>
#include "decode_graph.cuh"
#include "prefill_tuning.cuh"
#include <chrono>
#include <cstdlib>
#ifdef MUXRT_DENSE_CUBLAS
#include "full_window.cuh"
#endif

namespace dense {
using muxrt::cuda::greedy::Choice;
using muxrt::cuda::greedy::argmax;
using namespace muxrt;
inline Json kv_layout(const Shape& s) {
    return llm::GenerationPlan::layout(s.layers, Shape::page,
        size_t(s.kv_size()) * (s.bf16_kv() ? 4 : 8), s.bf16_kv() ? "bf16" : "f32",
        "dense-paged-v1-" + std::to_string(s.kv) + "x" + std::to_string(s.dim));
}
struct LinearWeight {
    Matrix bf16;
    const signed char* codes = nullptr;
    const float* scales = nullptr;
#ifdef MUXRT_DENSE_NVFP4
    muxrt::cuda::nvfp4::Weight fp4{};
    const unsigned* tiles=nullptr;
#endif
    Projection to(float* output, unsigned channels) const {
        return {bf16,output,channels,codes,scales};
    }
};

struct Block {
    Matrix input, post;
    LinearWeight q, k, v, o;
    Matrix q_norm, k_norm;
    LinearWeight gate, up, down;
    void *keys, *values; // Cache element type is fixed by the loaded plan.
    unsigned *pair_gate=nullptr, *pair_q=nullptr, *pair_o=nullptr, *pair_down=nullptr;
    RoutedWeights routed;
};

class Decoder : public llm::Generation, private llm::PrefixTransfer {
    Buffer allocate_prefix(size_t bytes) override {
        unsigned char* p = nullptr;
        auto status = cudaMallocHost(&p,bytes);
        if (status == cudaErrorMemoryAllocation) {
            cudaGetLastError();
            throw std::bad_alloc();
        }
        check(status);
        return Buffer(p,[](unsigned char* data){ cudaFreeHost(data); });
    }
    void copy_prefix(muxrt::PageView view, unsigned char* host, bool restore) override {
        const size_t stride = size_t(s.page)*s.kv_size()*sizeof(uint16_t);
        // Group adjacent physical pages while preserving logical order.
        for (const auto& layer : layers) {
            for (auto base : {layer.keys,layer.values}) {
                for (uint32_t i=0; i<view.count;) {
                    uint32_t end=i+1;
                    while (end<view.count && view.ids[end]==view.ids[end-1]+1) ++end;
                    auto device = static_cast<unsigned char*>(base)+size_t(view.ids[i])*stride;
                    const size_t bytes = (end-i)*stride;
                    auto rc = restore
                        ? cudaMemcpyAsync(device,host,bytes,cudaMemcpyHostToDevice,cudaStreamPerThread)
                        : cudaMemcpyAsync(host,device,bytes,cudaMemcpyDeviceToHost,cudaStreamPerThread);
                    if (rc != cudaSuccess) {
                        cudaStreamSynchronize(cudaStreamPerThread);
                        check(rc);
                    }
                    host += bytes;
                    i=end;
                }
            }
        }
        check(cudaStreamSynchronize(cudaStreamPerThread));
    }
    std::optional<muxrt::cuda::StreamInterval> interval;
    void begin_interval() override {
        if (!interval) interval.emplace();
        interval->begin();
    }
    std::optional<int64_t> finish_interval_ns() override { return interval->finish_ns(); }
    Shape s;
    std::unique_ptr<muxrt::cuda::SwappableArena> kv_arena;
    muxrt_cuda_device_v1 hardware{};
    bool correct_prefill;
    // A media-conditioned decoder can have different embeddings for the
    // same token IDs. Only the text checkpoint has token-only embeddings.
    bool token_only;
    muxrt::cuda::AttentionPlan attention_plan, projection_plan;
    template<class Cache,class Output=float*>
    void prepare_attention(muxrt::cuda::AttentionPlan& plan) {
        check(s.dim==64 ? plan.prepare<64,Cache,Output>(s.heads,s.kv,s.page,&hardware)
                        : plan.prepare<128,Cache,Output>(s.heads,s.kv,s.page,&hardware));
    }
    template<class Cache,class Output>
    void paged(const Block& b,unsigned n,Output out,const muxrt::cuda::AttentionPlan& plan,bool independent=false,
               muxrt::cuda::BatchPrefix prefix={}) {
        auto attend = s.dim==64 ? muxrt::cuda::planned_attention<64,Cache,Output>
                                : muxrt::cuda::planned_attention<128,Cache,Output>;
        check(attend(positions,pages,s.page,q,k,v,static_cast<Cache*>(b.keys),
                     static_cast<Cache*>(b.values),out,n,s.heads,s.kv,nullptr,plan,independent,prefix));
    }
    PrefillTuning<Shape::batch> tuning;
    std::ifstream yield_hint;
    uint64_t continuation_id = 0;
    // Paused residuals outlive a turn. They never alias live activations.
    float* continuations=nullptr;
    struct Slot { float* data; };
    std::weak_ptr<Slot> leases[Shape::max_width];
    struct Saved : llm::PrefillState {
        std::shared_ptr<Slot> slot;
        std::vector<float> host;
        size_t elements;
        Saved(unsigned layer, size_t count, std::shared_ptr<Slot> device)
            : PrefillState(layer), slot(std::move(device)), host(slot ? 0 : count), elements(count) {}
        void restore(float* x) const {
            if (slot) check(cudaMemcpyAsync(x,slot->data,elements*sizeof(float),cudaMemcpyDeviceToDevice));
            else check(cudaMemcpy(x,host.data(),elements*sizeof(float),cudaMemcpyHostToDevice));
        }
        void save(const float* x) {
            if (slot) check(cudaMemcpyAsync(slot->data,x,elements*sizeof(float),cudaMemcpyDeviceToDevice));
            else check(cudaMemcpy(host.data(),x,elements*sizeof(float),cudaMemcpyDeviceToHost));
        }
    };
    std::shared_ptr<Slot> lease(const llm::Row& row) {
        if (!s.full_window()) return {};
        if (row.resume) return dynamic_cast<const Saved&>(*row.resume).slot;
        for (unsigned i=0;i<s.sessions;++i) {
            if (!leases[i].expired()) continue;
            auto ptr=continuations+size_t(i)*s.window()*s.hidden;
            auto slot=std::make_shared<Slot>(Slot{ptr});
            leases[i]=slot;
            return slot;
        }
        throw std::runtime_error("no free prefill residual slot");
    }
    bool yield_requested() override { return yield_hint.is_open() && requested(); }
    bool requested() {
        yield_hint.clear();
        yield_hint.seekg(0);
        return yield_hint.get() == 1;
    }
    Matrix embedding, final_norm, head;
    unsigned* readout_masks=nullptr;
    std::vector<Block> layers;
    RoutedStep routed;
    float *x, *normalized, *q, *k, *v, *attention, *gate, *up, *scores;
    muxrt::cuda::PagedTurn inputs;
    Choice* winner;
    Weight* scratch;
    DecodeGraph graph[Shape::max_width];
    muxrt::cuda::GraphCheckpoints prefix[Shape::max_width];
    // Widths 2..4 may also contain sequential tokens of one prompt.
    // Such graphs must append the whole turn before attention starts.
    DecodeGraph dependent[Shape::max_width-1];
    muxrt::cuda::Position* positions;
    uint32_t* pages;
    const unsigned batch;
#ifdef MUXRT_DENSE_CUBLAS
    window::Plan full;
    Json timing_hits=Json::object();
#endif
    static_assert(sizeof(Weight) == 2 && sizeof(Choice) == 8 && sizeof(int) == 4 &&
                  sizeof(muxrt::cuda::Position) == 8, "update Shape::workspace_bytes");
public:
    static bool prefix_cost(const Json& plan) {
        if (!plan.contains("options") || !plan.at("options").contains("kv_prefix_policy")) return false;
        const auto& opts = plan.at("options");
        const auto& name = opts.at("kv_prefix_policy");
        require((name=="lru" || name=="cost") && opts.value("kv_prefix_entries",0u)>0,
                "KV prefix policy requires enabled entries and lru or cost");
        return name=="cost";
    }
    static uint32_t prefix_entries(const Shape& shape, const Json& plan) {
        if (!plan.contains("options") || !plan.at("options").contains("kv_prefix_entries")) return 0;
        const auto& n=plan.at("options").at("kv_prefix_entries");
        require(shape.full_window() && !shape.fp4 && !shape.w8 && n.is_number_unsigned() &&
                n.get<uint64_t>()<=64, "KV prefix requires a full-window BF16 plan and at most 64 entries");
        return n.get<uint32_t>();
    }

    template<class Weights>
    Decoder(ProgramMemory& pool, const Weights& cp, const Json& plan, bool correct=true,
            std::unique_ptr<muxrt::cuda::SwappableArena> arena=nullptr)
        : Generation({cp.shape.vocab, cp.shape.context, cp.shape.sessions, Shape::page, cp.shape.window(), unsigned(cp.shape.rows()),
                      2 * scalar_limit + 1, cp.shape.mixed_chunk(),false,1,false,true}, arena.get(),
                      llm::GenerationPlan::bind(plan,kv_layout(cp.shape)),prefix_entries(cp.shape,plan),prefix_cost(plan)),
          s(cp.shape), kv_arena(std::move(arena)), correct_prefill(correct && !s.full_window() && !s.bf16_activations),
          token_only(std::is_same_v<Weights,Checkpoint>), batch(s.rows()) {
        require(plan.at("context") == s.context && plan.at("max_sessions") <= s.sessions &&
                plan.at("chunk") == s.window(), "unsupported deployment profile");
        if (const char* page = std::getenv("MUXRT_WORKER_YIELD_PAGE"))
            yield_hint.open(page, std::ios::binary);
        check(muxrt::cuda::inspect_device(hardware));
        if (!s.full_window()) {
            if (s.paged_bf16) {
                prepare_attention<Weight>(attention_plan);
                if (s.share_attention()) prepare_attention<Weight,AttentionColumns>(projection_plan);
            } else prepare_attention<float>(attention_plan);
        }
        Uploads uploads;
        auto load = [&](const std::string& name, bool reorder=true) -> Weight* {
            const auto& tensor = cp.get(name);
            auto* dst = static_cast<Weight*>(pool.take(tensor.bytes, name));
            uploads.add(tensor,dst,reorder && tensor.shape.size()==2 && packed(tensor.shape[1].template get<unsigned>()));
            return dst;
        };
        auto projection = [&](const std::string& name) -> LinearWeight {
            if constexpr (std::is_same_v<Weights,Checkpoint>) {
                if (s.fp4 || s.projection_bytes) return {};
                if (s.quantized(name)) {
                    const auto& tensor = cp.get(name);
                    const auto& scale = cp.row_scale(name);
                    auto* codes = static_cast<signed char*>(pool.take(tensor.bytes,name));
                    auto* scales = static_cast<float*>(pool.take(tensor.shape[0].template get<size_t>()*sizeof(float),name+"_scale"));
                    const auto columns = tensor.bytes/tensor.shape[0].template get<size_t>();
                    uploads.add(tensor,codes,packed(columns));
                    uploads.add_scale(scale,scales);
                    return {nullptr,codes,scales};
                }
            }
            return {load(name,!s.full_window())};
        };
        auto buffer = [&](size_t n) {
            return static_cast<float*>(pool.take(n*sizeof(float), "decoder buffer"));
        };
        auto* table = s.compact_bytes ? static_cast<Weight*>(pool.take(s.compact_bytes,"compact vocabulary"))
                                      : load("model.embed_tokens");
        auto* vocabulary = s.tied ? table : load("lm_head");
        embedding = table;
        head = vocabulary;
        final_norm = load("model.norm");
        for (unsigned i = 0; i < s.layers; ++i) {
            auto p = "model.layers." + std::to_string(i) + ".";
            auto a = p + "self_attn.";
            const bool sparse=s.routed.count(i);
            layers.push_back({load(p+"input_layernorm"), load(p+"post_attention_layernorm"),
                projection(a+"q_proj"), projection(a+"k_proj"), projection(a+"v_proj"), projection(a+"o_proj"),
                s.qk_norm ? load(a+"q_norm") : nullptr, s.qk_norm ? load(a+"k_norm") : nullptr,
                sparse ? LinearWeight{} : projection(p+"mlp.gate_proj"),
                sparse ? LinearWeight{} : projection(p+"mlp.up_proj"),
                sparse ? LinearWeight{} : projection(p+"mlp.down_proj"),
                kv_arena ? kv_arena->address(2*i*s.cache_bytes()) : pool.take(s.cache_bytes(),"keys"),
                kv_arena ? kv_arena->address((2*i+1)*s.cache_bytes()) : pool.take(s.cache_bytes(),"values")});
            if (sparse) layers.back().routed.load(pool,cp,uploads,p+"mlp.");
#ifdef MUXRT_DENSE_NVFP4
            if constexpr (std::is_same_v<Weights,Checkpoint>) {
                if (s.fp4) {
                    auto& b=layers.back();
                    b.q.fp4=uploads.fp4(cp,pool,{a+"q_proj",a+"k_proj",a+"v_proj"});
                    b.o.fp4=uploads.fp4(cp,pool,{a+"o_proj"});
                    b.gate.fp4=uploads.fp4(cp,pool,{p+"mlp.gate_proj",p+"mlp.up_proj"});
                    b.down.fp4=uploads.fp4(cp,pool,{p+"mlp.down_proj"});
                }
            }
#endif
        }
        uploads.finish();
        if (s.expert_index_bytes) {
            for (auto& layer:layers) {
                auto& w=layer.routed;
                if (w.index) check(muxrt::cuda::bf16_pack_experts(s.expert_shape(1),
                    w.gate,w.up,w.down,w.index,s.expert_index_bytes,cudaStreamPerThread));
            }
            check(cudaStreamSynchronize(cudaStreamPerThread));
        }
#ifdef MUXRT_DENSE_CUBLAS
        if constexpr (std::is_same_v<Weights,Checkpoint>) {
            if (s.projection_bytes) full.upload_projections(cp,layers,pool);
        }
        if (s.full_window()) {
            full.prepare(s,layers,pool,hardware);
        }
        if (s.pair_layers || s.tile_bytes())
            require(hardware.major==12 && hardware.minor==0,"decode cache requires SM120");
#ifdef MUXRT_DENSE_FP4_TILES
        if (s.tile_bytes()) {
            namespace tile=muxrt::cuda::nvfp4::decode;
            auto* dst=static_cast<unsigned*>(pool.take(s.tile_bytes(),"NVFP4 decode tiles"));
            auto cache=[&](LinearWeight& w,unsigned rows,auto columns,auto stripe) {
                constexpr unsigned k=decltype(columns)::value;
                constexpr unsigned group=decltype(stripe)::value;
                require(rows%(16*group)==0,"partial NVFP4 tile stripe");
                w.tiles=dst;
                tile::arrange<k,group><<<rows*(k/64)/64,128>>>(
                    reinterpret_cast<const unsigned*>(w.fp4.codes),
                    reinterpret_cast<const unsigned*>(w.fp4.scales),dst);
                check(cudaGetLastError());
                dst+=tile::bytes(rows,k)/sizeof(unsigned);
            };
            for(auto& b:layers) {
                using Input=std::integral_constant<unsigned,2560>;
                using Linear=std::integral_constant<unsigned,1>;
                using Stripe=std::integral_constant<unsigned,32>;
                cache(b.q,s.q_size()+2*s.kv_size(),Input{},Linear{});
                if (s.gate_tiles()) cache(b.gate,2*s.inner,Input{},Linear{});
                if (s.striped_tiles()) {
                    cache(b.o,s.hidden,std::integral_constant<unsigned,4096>{},Stripe{});
                    cache(b.down,s.hidden,std::integral_constant<unsigned,9728>{},Stripe{});
                }
            }
        }
#endif
        if (s.pair_layers) {
            auto* base=static_cast<unsigned*>(pool.take(s.pair_bytes(),"BF16 projection cache"));
            auto cache=[&](unsigned*& dst, Matrix source, unsigned rows, unsigned cols) {
                unsigned tiles=rows*cols/256;
                dst=base;
                base+=size_t(tiles)*97;
                auto encode=s.row_cache() ? (cols==s.inner ? muxrt::cuda::bf16_rows::encode<32,true>
                                                           : muxrt::cuda::bf16_rows::encode<16,true>)
                            : rows==2*s.inner ? muxrt::cuda::bf16_pair::encode
                            : cols==s.inner ? muxrt::cuda::bf16_rows::encode<32>
                                            : muxrt::cuda::bf16_rows::encode<16>;
                encode<<<tiles/4,128>>>(source,dst,tiles,cols);
                check(cudaGetLastError());
            };
            for (unsigned i=0;i<s.pair_layers;++i) {
                auto& b=layers[i];
                cache(b.pair_gate,b.gate.bf16,2*s.inner,s.hidden);
                if (s.row_cache() || s.cache_projections) {
                    cache(b.pair_q,b.q.bf16,s.q_size()+2*s.kv_size(),s.hidden);
                    cache(b.pair_o,b.o.bf16,s.hidden,s.q_size());
                    cache(b.pair_down,b.down.bf16,s.hidden,s.inner);
                }
            }
        }
#endif
        if (s.readout_bytes()) {
            readout_masks=static_cast<unsigned*>(pool.take(s.readout_bytes(),"vocabulary masks"));
            if (s.compact_bytes) {
                upload_vocab(cp.get("model.embed_tokens"),vocabulary,readout_masks,s.compact_bytes);
            } else readout::encode<<<(s.vocab+3)/4,dim3(32,4)>>>(vocabulary,readout_masks,s.hidden,s.vocab);
            check(cudaGetLastError());
            check(cudaStreamSynchronize(cudaStreamPerThread));
        }
        if (s.full_window()) {
            auto layout=s.window_workspace();
            require(layout.projection>=size_t(s.sessions)*s.vocab,"insufficient readout workspace");
            x = buffer(layout.residual);
            continuations = buffer(layout.saved);
            normalized = buffer(layout.stage);
            attention = normalized+layout.attention_offset;
            q = buffer(layout.terminal);
            k = buffer(layout.kv);
            v = buffer(layout.kv);
            up = buffer(layout.projection);
#ifdef MUXRT_DENSE_CUBLAS
            if constexpr (std::is_same_v<Weights,Checkpoint>) {
                if (s.prefill_probe && s.prefill_bytes())
                    full.place_views(s,layers,hardware,normalized,up,plan,cp);
            }
            if (!s.fp4) timing_hits=full.restore_timings(plan,s,hardware);
#endif
            scores = up;
            gate = nullptr;
            scratch = nullptr;
        } else {
            x = buffer(batch*s.hidden);
            normalized = buffer(batch*s.hidden);
            q = buffer(batch*s.q_size());
            k = buffer(batch*s.kv_size());
            v = buffer(batch*s.kv_size());
            if (!s.share_attention()) attention = buffer(batch*s.q_size());
            if (s.experts) routed.prepare(pool,s,hardware);
            gate = s.dense_width() ? buffer(batch*s.inner) : nullptr;
            up = s.dense_width() ? buffer(batch*s.inner) : nullptr;
            scratch = static_cast<Weight*>(pool.take(s.scratch_elements()*sizeof(Weight), "projection scratch"));
            if (s.share_attention()) {
                require(s.scratch_elements()>=2*batch*s.q_size(),"insufficient attention scratch");
                attention = reinterpret_cast<float*>(scratch);
            }
            if (!s.paged_readout()) scores = buffer(s.vocab);
            else scores = s.query_fits_scores() ? q : reinterpret_cast<float*>(scratch);
        }
        winner = static_cast<Choice*>(pool.take(s.sessions*sizeof(Choice), "greedy tokens"));
        inputs.prepare(pool,batch,s.sessions*s.context/s.page);
        require(token_only || !prefix_entries(s,plan),"shared KV prefixes require token-only embeddings");
        if (plan.contains("options") && plan.at("options").contains("kv_prefix_host_mib")) {
            const auto& mib = plan.at("options").at("kv_prefix_host_mib");
            require(mib.is_number_unsigned() && mib.get<uint64_t>()>0 && mib.get<uint64_t>()<=4096,
                    "host prefix budget must be 1 through 4096 MiB");
            configure_prefix_host(*this,mib.get<size_t>()<<20,
                                  size_t(s.page)*s.kv_size()*s.layers*2*sizeof(uint16_t));
        }
    }

    ResidentPool* resident_pool() override { return kv_arena.get(); }

    Json load_report() const override {
        Json info = Generation::load_report();
        if (info.is_null()) info = Json::object();
        info["cuda_device"] = muxrt::cuda::device_report<Json>(hardware);
        info["layers"] = s.layers;
        if (s.experts) info["routed"]={{"layers",s.routed.size()},{"experts",s.experts},
            {"index_bytes",s.routed.size()*s.expert_index_bytes},{"top_k",s.top_k},{"workspace_bytes",s.expert_bytes()}};
        if (s.paged_bf16 && !s.w8 && !s.fp4) {
            info["paged_activation_dtype"]=s.bf16_activations ? "BF16" : "FP32";
            info["paged_logits_dtype"]=s.bf16_logits ? "BF16" : "FP32";
        }
        info["page_tokens"] = Shape::page;
        info["weights"] = s.fp4 ? "nvfp4-pack-quantized" : s.compressed ? "compressed-tensors-w8-channel" : s.w8 ? "dense-w8-row-v1" : "BF16";
        if (!s.bf16_projections.empty()) info["bf16_projections"] = s.bf16_projections;
        info["kv_dtype"]=s.bf16_kv()?"BF16":"FP32";
        info["kv_bytes"]=s.kv_bytes();
        if (s.full_window()) {
            info["mixed_chunk"]=s.mixed_chunk();
            info["projection_plan"]="full-window";
#ifdef MUXRT_FLASHINFER_ACTIVATION
            if (!s.fp4) info["swiglu_timings_restored"]=timing_hits.value("swiglu",false);
#endif
#ifdef MUXRT_DENSE_CUBLAS
            if (!timing_hits.empty()) info["kernel_timings_restored"]=timing_hits;
#endif
            if (s.projection_bytes) {
                info["bf16_projection_bytes"]=s.projection_bytes;
#ifdef MUXRT_DENSE_CUBLAS
                if (!full.prefill_views().empty()) {
                    info["bf16_prefill_timings_restored"]=full.views_restored;
                    info["bf16_prefill_probe_tokens"]=s.prefill_probe;
                    info["bf16_prefill_grant_bytes"]=s.prefill_bytes();
                    info["bf16_prefill_views"]=full.prefill_views();
                }
#endif
                info["bf16_projection_scratch"]=s.projection_scratch();
            }
            if (s.tile_bytes()) info["fp4_tile_bytes"]=s.tile_bytes();
            if (s.pair_layers) {
                info["bf16_pair_layers"]=s.pair_layers;
                info["bf16_pair_bytes"]=s.pair_bytes();
            }
        }
        const auto& policy=attention_plan;
        if (policy.decode_profile.sms) {
            const auto& decode=policy.decode_profile;
            info["decode_attention"]={{"sms",decode.sms},{"blocks_per_sm",decode.blocks_per_sm},
                {"registers_per_thread",decode.registers_per_thread},{"shared_bytes",decode.shared_bytes}};
        }
        if (policy.group>1) {
            info["attention_plan"]={{"heads_per_block",policy.group},{"unroll",policy.unroll},
                {"min_tokens",policy.min_tokens},{"sms",policy.profile.sms},
                {"blocks_per_sm",policy.profile.blocks_per_sm},
                {"registers_per_thread",policy.profile.registers_per_thread},
                {"shared_bytes",policy.profile.shared_bytes}};
        }
        return info;
    }

    // Optional model-side conditioning. Hook launches may be captured by
    // the decode graph and must use persistent device views.
    virtual void condition(float*, const muxrt::cuda::Position*, unsigned) {}
    virtual void heads(unsigned, float* q, float* k, float*, Matrix q_norm, Matrix k_norm,
                       const muxrt::cuda::Position* pos, unsigned n) {
        prepare_heads<<<dim3(n,s.heads+s.kv),s.dim>>>(q,k,q_norm,k_norm,pos,s.heads,s.eps,s.theta,s.bf16_activations,s.frequencies);
    }

    void block(const Block& b, unsigned n, unsigned boundary=0, bool initialize=false,
               bool need_logits=true, bool wide_decode=false, const unsigned* ends=nullptr,
               bool independent=false, muxrt::cuda::BatchPrefix prefix={}) {
#ifdef MUXRT_DENSE_CUBLAS
        if (s.full_window()) {
            const Matrix next = &b==&layers.back() ? nullptr : (&b+1)->input;
            if (s.mha_window)
                return full.rows<true>(b,&b==layers.data(),next,initialize,boundary,n,s.eps,
                                  positions,pages,x,normalized,q,k,v,attention,up,need_logits,wide_decode,ends,prefix);
            if (s.hidden==1024)
                return full.rows<false>(b,&b==layers.data(),next,initialize,boundary,n,s.eps,
                                  positions,pages,x,normalized,q,k,v,attention,up,need_logits,wide_decode,ends,prefix);
            return full.run(b,&b==layers.data(),next,initialize,boundary,n,s.eps,
                            positions,pages,x,normalized,q,k,v,attention,up,need_logits,wide_decode,ends);
        }
#endif
        unsigned h = s.hidden, qd = s.q_size(), kd = s.kv_size();
        auto prepare = [&](const float* input, Matrix norm, unsigned width, bool correct) {
            auto launch=correct ? normalize_packed<true> : normalize_packed<false>;
            launch(input,norm,scratch,normalized,width,n,s.eps);
        };
        // W8 uses the tuning slots for warp count. Pure BF16 uses them
        // only when 16-row blocks save half a tile in this 32-row bucket.
        using Variant=PrefillVariant;
        auto dispatch=[&](Site site, Projections group, auto launch) {
            const unsigned alignment=group.first.channels | group.second.channels | group.third.channels;
            if (group.first.codes)
                tuning.run(site,n,[&](bool four){ launch(four ? Variant::FourWarps : Variant::Standard); });
            else if (!s.w8 && correct_prefill && half_tile(n) && alignment%128==0)
                tuning.run(site,n,[&](bool standard){ launch(standard ? Variant::Standard : Variant::Wide); });
            else launch(Variant::Standard);
        };
        auto project = [&](Site site, Projections group, const float* input, unsigned in,
                           bool residual, Matrix norm=nullptr) {
            group.bf16_activations=s.bf16_activations;
            if (norm && !residual && normalized_four(group,input,norm,normalized,in,n,s.eps)) return;
            const bool direct=norm && packed(in) && tensor_prefill(group,in,n);
            if (direct) prepare(input,norm,in,group.first.codes || correct_prefill);
            else if (norm) {
                normalize(input,norm,normalized,in,n,s.eps,s.bf16_activations);
                input=normalized;
            }
            auto launch = [&](Variant variant) {
                if (direct) project_packed(group,scratch,in,n,residual,correct_prefill,variant);
                else linear(group,input,in,n,residual,scratch,correct_prefill,variant);
            };
            if (tensor_prefill(group,in,n)) dispatch(site,group,launch);
            else launch(Variant::Standard);
        };
        project(Site::Qkv,{b.q.to(q,qd),b.k.to(k,kd),b.v.to(v,kd)},x,h,false,b.input);
        heads(unsigned(&b-layers.data()),q,k,v,b.q_norm,b.k_norm,positions,n);
        const bool direct=s.share_attention() && tensor_prefill({b.o.to(x,h),{},{}},qd,n);
        if (direct) {
            AttentionColumns columns{scratch,n*qd,((32-n%32)%32)*qd,packed(qd)};
            paged<Weight>(b,n,columns,projection_plan,false,prefix);
        } else if (s.paged_bf16) paged<Weight>(b,n,attention,attention_plan,independent,prefix);
        else paged<float>(b,n,attention,attention_plan,independent);
        // KV is complete. In the final layer only the last hidden row
        // feeds a single sequence's readout. Keep one full tensor tile
        // so trimming cannot move a projection to scalar arithmetic.
        float* hidden=x;
        unsigned skip=0;
        if (!boundary && !ends && &b==&layers.back() && n>32) {
            hidden+=(n-32)*h;
            skip=(n-32)*qd;
            n=32;
        }
        if (direct)
            project_packed({b.o.to(hidden,h),{},{},s.bf16_activations},scratch+skip,qd,n,true,false,Variant::Standard);
        else if (s.paged_bf16 && !b.o.codes)
            linear({b.o.to(hidden,h),{},{},s.bf16_activations},attention+skip,qd,n,true,s.share_attention()?nullptr:scratch,false);
        else
            project(Site::Output,{b.o.to(hidden,h),{},{}},attention+skip,qd,true);
        if (b.routed.router)
            return routed.run(s,b.routed,n,b.post,hidden,normalized,scratch);
        Projections output{b.down.to(hidden,h),{},{},s.bf16_activations};
        if (b.gate.codes && b.down.codes && n>scalar_limit && packed(s.inner) && packed(h)) {
            prepare(hidden,b.post,h,true);
            auto* middle=reinterpret_cast<Weight*>(gate);
            Projections pair{b.gate.to(nullptr,s.inner),b.up.to(nullptr,s.inner),{},s.bf16_activations};
            tuning.run(Site::GateUp,n,[&](bool four) {
                channel::launch<true>(pair,scratch,h,n,false,four,middle);
            });
            tuning.run(Site::Down,n,[&](bool four) {
                channel::launch(output,middle,s.inner,n,true,four);
            });
        } else if (!b.gate.codes && !b.down.codes && n>scalar_limit && packed(s.inner) && packed(h)) {
            Projections pair{b.gate.to(nullptr,s.inner),b.up.to(nullptr,s.inner),{},s.bf16_activations};
            auto* middle=reinterpret_cast<Weight*>(gate);
            prepare(hidden,b.post,h,correct_prefill);
            if (correct_prefill) bf16_mlp<true>(pair,output,scratch,middle,h,s.inner,n,dispatch);
            else bf16_mlp<false>(pair,output,scratch,middle,h,s.inner,n,dispatch);
        } else {
            project(Site::GateUp,{b.gate.to(gate,s.inner),b.up.to(up,s.inner),{}},hidden,h,false,b.post);
            swiglu<<<(n*s.inner+255)/256,256>>>(gate,up,n*s.inner,s.bf16_activations);
            project(Site::Down,output,gate,s.inner,true);
        }
        check(cudaGetLastError());
    }

    // A prompt graph may contain different partitions of the same
    // token count. Select request endpoints only after replay.
    auto paged_logits(unsigned n) const {
        if (s.bf16_logits)
            return n==4 ? readout::logits<true,4> : n==3 ? readout::logits<true,3> :
                   n==2 ? readout::logits<true,2> : readout::logits<true,1>;
        return n==4 ? readout::logits<false,4> : n==3 ? readout::logits<false,3> :
               n==2 ? readout::logits<false,2> : readout::logits<false,1>;
    }

    void project_logits(unsigned n) {
        if (!readout_masks)
            return readout::plain_logits(head,normalized,scores,s.hidden,s.vocab,n,s.bf16_logits);
        auto launch=paged_logits(n);
        launch<<<(s.vocab+3)/4,dim3(32,4)>>>(head,readout_masks,normalized,scores,s.hidden,s.vocab);
    }

    void paged_readout(unsigned n,const unsigned* ends=nullptr) {
        if (!s.bf16_activations && !ends && !readout_masks &&
            normalized_four({{head,scores,s.vocab},{},{}},x,final_norm,normalized,s.hidden,n,s.eps)) {
            if (s.bf16_logits)
                readout::round_logits<<<(n*s.vocab+255)/256,256>>>(scores,n*s.vocab);
        } else {
            if (ends) {
                for (unsigned i=0;i<n;++i)
                    normalize(x+(ends[i]-1)*s.hidden,final_norm,normalized+i*s.hidden,s.hidden,1,s.eps,s.bf16_activations);
            } else normalize(x,final_norm,normalized,s.hidden,n,s.eps,s.bf16_activations);
            project_logits(n);
        }
        check(cudaMemsetAsync(winner,0,n*sizeof(Choice)));
        argmax<<<dim3(128,n),256>>>(scores,s.vocab,winner);
    }

    // Readout runs after the final block. Projection output is large enough
    // for all score rows in the full-window profile. Capture both logits
    // and picks so changing sampling policies never changes graph identity.
    void window_readout(unsigned width, unsigned first_end, unsigned end, bool pick=true, const unsigned* ends=nullptr) {
        auto final=s.hidden==1024 ? short_rms<4,false,true,float> :
                   s.mha_window ? short_rms<8,false,true,float> : short_rms<10,false,true,float>;
        if (width>2) {
            if (ends) {
                for (unsigned i=0;i<width;++i)
                    final<<<1,256>>>(x+(ends[i]-1)*s.hidden,final_norm,normalized+i*s.hidden,s.eps,1);
            } else final<<<width,256>>>(x,final_norm,normalized,s.eps,width);
        } else {
            final<<<1,256>>>(x+(first_end-1)*s.hidden,final_norm,normalized,s.eps,1);
        }
        if (width==2)
            final<<<1,256>>>(x+(end-1)*s.hidden,final_norm,normalized+s.hidden,s.eps,1);
        auto compute=[&](auto compact) {
            constexpr bool mode=decltype(compact)::value;
            if (width==4)
                return readout::four_logits<mode>(head,readout_masks,normalized,scores,s.hidden,s.vocab);
            auto launch=width==3 ? readout::logits<true,3,mode> :
                        width==2 ? readout::logits<true,2,mode> : readout::logits<true,1,mode>;
            launch<<<(s.vocab+3)/4,dim3(32,4)>>>(head,readout_masks,normalized,scores,s.hidden,s.vocab);
        };
        if (s.compact_bytes) compute(std::true_type{});
        else compute(std::false_type{});
        if (!pick) return;
        check(cudaMemsetAsync(winner,0,width*sizeof(Choice)));
        argmax<<<dim3(128,width),256>>>(scores,s.vocab,winner);
    }

    std::vector<std::vector<float>> forward(const std::vector<llm::Row>& rows, double budget) override {
        require(!rows.empty() && rows.size()<=s.sessions,"invalid session width");
        // Recheck total work even when called without the host scheduler.
        // Each attention implementation partitions the causal regions independently.
        static_assert(Shape::first_tensor_row==scalar_limit+1);
        bool shared=rows.size()>Shape::span_width && s.shared_opening() &&
            std::all_of(rows.begin(),rows.end(),[this](const auto& r) {
                return r.cache.pending>=s.opening_min() && r.cache.pending<=s.opening_limit &&
                       !r.cache.committed && !r.resume && r.need_logits;
            });
        unsigned ends[Shape::max_width]={};
        if (shared) {
            unsigned end=0;
            for (size_t i=0;i<rows.size();++i)
                ends[i]=(end+=rows[i].cache.pending);
            shared=end<=s.rows();
        }
        const bool resuming_decode=rows.front().resume && rows.front().decode_pause &&
            std::all_of(rows.begin(),rows.end(),[&](const auto& r) {
                return r.decode_pause && r.resume && r.cache.pending==1 &&
                       r.resume->batch_key==rows.front().resume->batch_key;
            });
        if (!shared && !resuming_decode && rows.size()>Shape::span_width && std::any_of(rows.begin(),rows.end(),
            [](const auto& r){return r.cache.pending!=1 || r.resume || !r.need_logits;})) {
            auto mid=rows.begin()+Shape::span_width;
            auto result=forward({rows.begin(),mid},budget);
            auto tail=forward({mid,rows.end()},budget);
            for (auto& row:tail) result.push_back(std::move(row));
            return result;
        }
        // Preserve the projection arithmetic of each isolated request at
        // the scalar/tensor boundary. Full-window projections use GEMM
        // throughout prefill and accept partial tiles on either side.
        if (rows.size() == 2) {
            unsigned a = rows[0].cache.pending, b = rows[1].cache.pending;
            const auto* left = rows[0].resume;
            const auto* right = rows[1].resume;
            const bool paired = left && right && !left->batch_key.empty() &&
                                left->batch_key == right->batch_key && left->layers == right->layers;
            // A competing deadline can arrive after compatible offers.
            // Keep a timed prefill interruptible when its peer is decoding.
            const bool timed_mixed=rows[0].budget_start &&
                                   bool(rows[0].pause)!=bool(rows[1].pause);
            if (timed_mixed || ((left || right) && !paired) ||
                (!s.full_window() && a+b > scalar_limit && std::min(a,b) <= scalar_limit)) {
                auto result = forward({rows[0]}, budget);
                result.push_back(std::move(forward({rows[1]}, budget).front()));
                return result;
            }
        }
        std::vector<std::vector<float>> logits(rows.size());
        muxrt::cuda::PrefixGroup group{};
        if (shared && token_only && (s.share_attention() || (s.full_window() && s.row_cache())))
            group=muxrt::cuda::prefix_group(rows);
        // Only the uploaded queries shrink. The session reservation and
        // receipt still cover the entire prompt in the original page table.
        std::vector<llm::Row> packed;
        if (group.length) {
            unsigned omitted=0;
            packed=rows;
            for (unsigned i=1;i<packed.size();++i) {
                const auto common=group.skip(i);
                packed[i].tokens+=common;
                packed[i].cache.committed+=common;
                packed[i].cache.pending-=common;
                omitted+=common;
                ends[i]-=omitted;
            }
        }
        const auto copies=group.bind(ends,rows.size());
        const auto view = inputs.upload(group.length ? packed : rows,cudaStreamPerThread);
        const auto n = view.count;
        auto* tokens = view.tokens;
        positions = view.positions;
        pages = view.pages;
        const unsigned outputs=std::count_if(rows.begin(),rows.end(),[](const auto& row) {
            return row.need_logits;
        });
        const bool tune=s.w8 ? n>scalar_limit : correct_prefill && half_tile(n);
        if (tune) tuning.begin();
#ifdef MUXRT_DENSE_CUBLAS
        if (s.full_window()) full.begin_prefill();
#endif
        try {
            auto initialize = [&] {
                if (s.compact_bytes)
                    readout::lookup<true><<<n,256>>>(embedding,readout_masks,tokens,x,s.hidden);
                else if (readout_masks && s.tied)
                    readout::lookup<<<n,256>>>(embedding,readout_masks,tokens,x,s.hidden);
                else embed<<<n,256>>>(embedding,tokens,x,s.hidden);
                condition(x,positions,n);
            };
            // A two-token prompt has a causal dependency absent in two independent decode rows.
            const bool replay=n<=s.sessions && (!s.full_window() || n==rows.size());
            const bool batch_scores=replay && s.paged_readout();
            const bool readback=replay && (s.full_window() || batch_scores) && DecodeGraph::capture_transfers();
            Choice picks[Shape::max_width];
            if (replay) {
                // All graph segments use the same persistent activations. Only
                // a real handoff copies the residual and the next layer's BF16 input.
                const unsigned split=yield_hint.is_open() && s.full_window() && s.row_cache() &&
                    !s.fp4 && s.window()>=2 ? muxrt::cuda::GraphCheckpoints::tail(layers.size()) : 0;
                // Split graph identity only for widths that can inline KV.
                const bool fuse=!s.full_window() && n>1 &&
                    attention_plan.inline_decode(n,s.heads,hardware.sms);
                const bool independent=fuse && n==rows.size();
                auto& replay_graph=fuse && !independent ? dependent[n-2] : graph[n-1];
                auto project_layers = [&](unsigned begin,unsigned end) {
                    for (unsigned i=begin;i<end;++i)
                        block(layers[i],n,rows.size()==2 ? 1 : 0,false,true,rows.size()>2,nullptr,independent);
                };
                const unsigned resume=resuming_decode ? rows.front().resume->layers : 0;
                if (resuming_decode) {
                    for (unsigned i=0;i<n;++i) {
                        const auto& saved=dynamic_cast<const Saved&>(*rows[i].resume);
                        require(split && resume && saved.layers==resume && saved.slot && saved.elements==s.hidden,
                                "invalid decode continuation");
                        saved.restore(x+i*s.hidden);
                        check(cudaMemcpyAsync(reinterpret_cast<Weight*>(normalized)+i*s.hidden,
                            saved.slot->data+s.hidden,s.hidden*sizeof(Weight),cudaMemcpyDeviceToDevice));
                    }
                }
                if (split) {
                    const auto paused=prefix[n-1].advance(layers.size(),resume,
                        [&](unsigned begin,unsigned end) {
                            if (!begin) initialize();
                            project_layers(begin,end);
                        }, [&] {
                            return requested() && std::all_of(rows.begin(),rows.end(),
                                [](const auto& row){ return row.decode_pause!=nullptr; });
                        });
                    if (paused) {
                        const auto key="decode-resume-"+std::to_string(++continuation_id);
                        for (unsigned i=0;i<n;++i) {
                            auto saved=std::make_unique<Saved>(paused,s.hidden,lease(rows[i]));
                            saved->save(x+i*s.hidden);
                            check(cudaMemcpyAsync(saved->slot->data+s.hidden,
                                reinterpret_cast<Weight*>(normalized)+i*s.hidden,
                                s.hidden*sizeof(Weight),cudaMemcpyDeviceToDevice));
                            saved->batch_key=key;
                            *rows[i].decode_pause=std::move(saved);
                        }
                        check(cudaStreamSynchronize(cudaStreamPerThread));
#ifdef MUXRT_DENSE_CUBLAS
                        full.finish_prefill();
#endif
                        return logits;
                    }
                }
                auto launch = [&] {
                    if (!split) initialize();
                    project_layers(split,layers.size());
                    if (s.full_window()) window_readout(n,1,n);
                    else if (batch_scores) paged_readout(n);
                };
                if (readback)
                    replay_graph.run_to_host(launch,winner,picks,n*sizeof(Choice));
                else replay_graph.run(launch);
            } else {
                unsigned layer = 0;
                if (rows.front().resume) {
                    layer = rows.front().resume->layers;
                    size_t offset = 0;
                    for (const auto& row : rows) {
                        const auto& saved = dynamic_cast<const Saved&>(*row.resume);
                        require(layer < layers.size() && saved.layers == layer &&
                                saved.elements == size_t(row.cache.pending)*s.hidden,
                                "invalid prefill state");
                        saved.restore(x+offset);
                        offset += saved.elements;
                    }
                } else initialize();
                const auto start=rows.front().budget_start;
                const bool cooperative = (start || yield_hint.is_open()) && n > scalar_limit &&
                    std::all_of(rows.begin(),rows.end(),[](const auto& r) { return r.pause != nullptr; });
                muxrt::cuda::TurnLookahead lookahead;
                const unsigned initial_layer=layer;
                while (layer < layers.size()) {
                    block(layers[layer],n,rows.size()==2 ? rows[0].cache.pending : 0,
                          layer==initial_layer,outputs!=0,false,shared ? ends : nullptr,false,copies);
                    ++layer;
                    if (!cooperative || layer == layers.size()) continue;
                    // Timed grants need the actual completion time. For hints
                    // alone overlap host submission with the preceding layer.
                    if (start) check(cudaStreamSynchronize(cudaStreamPerThread));
                    else check(lookahead.advance(cudaStreamPerThread));
                    bool stop=false;
                    if (start) {
                        const auto elapsed=std::chrono::steady_clock::now()-*start;
                        const double ms=std::chrono::duration<double,std::milli>(elapsed).count();
                        const double next=ms/(layer-initial_layer);
                        stop=ms+next>=budget;
                    }
                    if (!stop && !(yield_hint.is_open() && requested())) continue;
                    // A new key for each interruption excludes fresh rows and
                    // survivors of a different, partially cancelled pair.
                    const auto key = rows.size()==2 && s.full_window()
                        ? "resume-" + std::to_string(++continuation_id) : std::string{};
                    size_t offset = 0;
                    unsigned index=0;
                    for (const auto& row : rows) {
                        auto saved = std::make_unique<Saved>(layer, size_t(row.cache.pending)*s.hidden, lease(row));
                        // A resumed sibling can run alone after the leader is cancelled.
                        const size_t skip=size_t(group.skip(index++))*s.hidden;
                        const auto* source=x+size_t(copies.source)*s.hidden;
                        if (skip && !saved->slot) {
                            check(cudaMemcpy(saved->host.data(),source,skip*sizeof(float),cudaMemcpyDeviceToHost));
                            check(cudaMemcpy(saved->host.data()+skip,x+offset,
                                (saved->elements-skip)*sizeof(float),cudaMemcpyDeviceToHost));
                        } else if (skip) {
                            check(cudaMemcpyAsync(saved->slot->data,source,skip*sizeof(float),cudaMemcpyDeviceToDevice));
                            check(cudaMemcpyAsync(saved->slot->data+skip,x+offset,
                                (saved->elements-skip)*sizeof(float),cudaMemcpyDeviceToDevice));
                        } else saved->save(x+offset);
                        offset += saved->elements-skip;
                        saved->batch_key = key;
                        *row.pause = std::move(saved);
                    }
                    if (s.full_window()) {
                        check(cudaStreamSynchronize(cudaStreamPerThread));
#ifdef MUXRT_DENSE_CUBLAS
                        full.finish_prefill();
#endif
                    }
                    return logits;
                }
            }
            if (s.full_window()) {
                const bool pick=std::any_of(rows.begin(),rows.end(),[](const auto& r){ return r.greedy_token; });
                // For a mixed turn, the decode can be on either side.
                // Compact its scores into slot zero when its peer still
                // has prompt chunks pending. Replay always emits every row.
                const unsigned first=rows.front().need_logits ? 0 : 1;
                if (!replay && outputs)
                    window_readout(outputs,first ? n : rows.front().cache.pending,n,pick,shared ? ends : nullptr);
                if (!readback && pick) check(cudaMemcpy(picks,winner,outputs*sizeof(Choice),cudaMemcpyDeviceToHost));
                for (size_t i=0;i<rows.size();++i) {
                    if (!rows[i].need_logits) continue;
                    if (rows[i].greedy_token) {
                        *rows[i].greedy_token=int(~unsigned(picks[i-first]));
                    } else {
                        logits[i].resize(s.vocab);
                        check(cudaMemcpy(logits[i].data(),scores+(i-first)*s.vocab,s.vocab*sizeof(float),cudaMemcpyDeviceToHost));
                    }
                }
                if (!readback) check(cudaDeviceSynchronize());
#ifdef MUXRT_DENSE_CUBLAS
                full.finish_prefill();
#endif
                return logits;
            }
            const bool batch_open=shared && s.paged_readout();
            if (batch_open) paged_readout(outputs,ends);
            if ((batch_scores && !readback) || batch_open)
                check(cudaMemcpy(picks,winner,(batch_open ? outputs : n)*sizeof(Choice),cudaMemcpyDeviceToHost));
            size_t end = 0;
            for (size_t i = 0; i < rows.size(); ++i) {
                end += rows[i].cache.pending-group.skip(i);
                if (!rows[i].need_logits) continue;
                if (batch_scores || batch_open) {
                    const size_t slot=batch_open ? i : end-1;
                    if (rows[i].greedy_token) *rows[i].greedy_token=int(~unsigned(picks[slot]));
                    else {
                        logits[i].resize(s.vocab);
                        check(cudaMemcpy(logits[i].data(),scores+slot*s.vocab,
                                         s.vocab*sizeof(float),cudaMemcpyDeviceToHost));
                    }
                    continue;
                }
                normalize(x+(end-1)*s.hidden,final_norm,normalized,s.hidden,1,s.eps,s.bf16_activations);
                project_logits(1);
                if (rows[i].greedy_token) {
                    Choice pick;
                    check(cudaMemsetAsync(winner, 0, sizeof(Choice)));
                    argmax<<<128,256>>>(scores,s.vocab,winner);
                    check(cudaMemcpy(&pick, winner, sizeof(pick), cudaMemcpyDeviceToHost));
                    *rows[i].greedy_token = int(~unsigned(pick));
                    continue;
                }
                logits[i].resize(s.vocab);
                check(cudaMemcpy(logits[i].data(), scores, s.vocab*sizeof(float), cudaMemcpyDeviceToHost));
            }
            check(cudaDeviceSynchronize());
            if (tune) tuning.finish();
        } catch (...) {
            cudaDeviceSynchronize();
            throw;
        }
        return logits;
    }
};
} // namespace dense
