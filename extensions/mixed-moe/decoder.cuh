#pragma once
#include "hybrid.cuh"
#include <muxrt/greedy_partials.cuh>
#include "experts.cuh"
#include <deque>

namespace mixed_moe {
struct TextLayer {
    Mixer attn_mix,mlp_mix;
    std::unique_ptr<Delta> linear;
    std::unique_ptr<Full> full;
    SparseLayer experts;
    TextLayer(Loader loader,ExpertCache& cache,const std::string& p,bool recurrent,bool first_route)
        : attn_mix(loader,p+"attn_hyper_connection."),mlp_mix(loader,p+"mlp_hyper_connection."),
          experts(cache,p+"mlp.",256,8,512,first_route) {
        if (recurrent) linear=std::make_unique<Delta>(loader,p+"linear_attn.");
        else full=std::make_unique<Full>(loader,p+"self_attn.");
    }
};

class TextDecoder {
    const unsigned chunk;
    static unsigned checked_chunk(unsigned rows) {
        if (!rows || rows>512) throw std::invalid_argument("invalid prefill workspace");
        return rows;
    }
    const Layout& layout_;
    const bool fp8_kv_;
    ExpertCache cache_;
    std::vector<uint8_t> staging_;
    Upload resident_;
    RoutedRows routed_{chunk,2048,8,512};
    Buffer<float> updates_{chunk*2048};
    Work work_{routed_.values.data(),updates_.data(),chunk};
    std::deque<TextLayer> layers_;
    std::unique_ptr<PLE> ple_;
    std::unique_ptr<Mixer> final_;
    Projection head_{};
    Buffer<B> residual_{chunk*8192}, inputs_{chunk*2048};
    Buffer<float> gains_{chunk*4}, logits_{248320};
public:
    // KV precision is a session property. Check source scales before opt-in.
    static void validate_kv(const Layout& layout,const Json& config) {
        if (!config.at("quantization_config").at("kv_cache_quant_algo").is_null())
            throw std::invalid_argument("expected unscaled KV checkpoint");
        for (int i=3;i<40;i+=4) {
            const auto p="model.language_model.layers."+std::to_string(i)+".self_attn.";
            if (layout.contains(p+"k_proj.k_scale") || layout.contains(p+"v_proj.v_scale"))
                throw std::invalid_argument("cannot ignore KV scales");
        }
    }
    static void validate(const Json& c) {
        const Json expected={{"hidden_size",2048},{"hc_count",4},{"hc_lowrank",256},
            {"num_hidden_layers",40},{"num_experts",256},{"num_experts_per_tok",8},
            {"moe_intermediate_size",512},{"shared_expert_intermediate_size",512},
            {"vocab_size",248320},{"head_dim",256},{"num_attention_heads",16},
            {"num_key_value_heads",2},{"linear_num_key_heads",16},{"linear_num_value_heads",32},
            {"linear_key_head_dim",128},{"linear_value_head_dim",128},{"linear_conv_kernel_dim",4},
            {"ple_layer_ids",Json::array({2})},{"ple_conv_kernel_size",4},{"ple_embed_dim",2048},
            {"ngram_size",3},{"heads_per_ngram",8},{"indexer_budget",2048},{"indexer_compress_ratio",4},
            {"rms_norm_eps",1e-6},{"hidden_act","silu"},{"output_gate_type","sigmoid"}};
        for (const auto& [key,val] : expected.items())
            if (c.at(key)!=val) throw std::invalid_argument("unsupported text geometry: "+key);
        const auto& rope=c.at("rope_parameters");
        if (rope.at("rope_type")!="default" || rope.at("rope_theta")!=10000000 ||
            rope.at("partial_rotary_factor")!=0.25 || !c.value("norm_topk_prob",true) ||
            c.at("layer_types").size()!=40) throw std::invalid_argument("unsupported attention settings");
        for (int i=0;i<40;++i)
            if (c.at("layer_types")[i]!=(i%4==3 ? "full_attention" : "linear_attention"))
                throw std::invalid_argument("unsupported layer order");
    }
public:
    class Session {
        friend class TextDecoder;
        const TextDecoder& owner_;
        const size_t limit_;
        std::deque<RecurrentState> linear_;
        std::deque<KV> full_;
        Buffer<B> taps_{8192*9};
        Lookup::History history_;
        size_t position_=0;
        bool valid_=false;
    public:
        Session(const TextDecoder& decoder,size_t limit):owner_(decoder),limit_(limit) {
            if (!limit || limit>2048) throw std::length_error("exceeds full causal budget");
            for (int i=0;i<30;i++) linear_.emplace_back();
            for (int i=0;i<10;i++) full_.emplace_back(limit,decoder.fp8_kv_);
            reset();
        }
        void reset() {
            valid_=false;
            for (auto& state : linear_) state.reset();
            checked(cudaMemsetAsync(taps_.data(),0,8192*9*sizeof(B)));
            // KV entries above the current position are never visible.
            position_=0;
            history_=owner_.ple_->table.initial();
            valid_=true;
        }
        size_t position() const { return position_; }
    };

    TextDecoder(const Layout& layout,const Json& text,unsigned slots,unsigned fixed=0,unsigned backing=0,
                bool fp8_kv=false,unsigned rows=32,bool first_route=false,unsigned pin_slots=0,bool preload=false)
        : chunk(checked_chunk(rows)),layout_(layout),fp8_kv_(fp8_kv),
          cache_(layout,2048,512,slots,fixed,backing,pin_slots),resident_(size_t(2560)<<20,staging_) {
        validate(text);
        Loader loader{layout_,resident_};
        const std::string base="model.language_model.";
        const auto& embedding=layout.tensor(base+"embed_tokens.weight");
        if (embedding.shape!=std::vector<size_t>{248320,2048} || embedding.dtype!="BF16")
            throw std::invalid_argument("invalid embedding table");
        for (int i=0;i<40;++i)
            layers_.emplace_back(loader,cache_,base+"layers."+std::to_string(i)+".",i%4!=3,first_route);
        ple_=std::make_unique<PLE>(loader,base+"layers.1.ple.",text);
        final_=std::make_unique<Mixer>(loader,base+"hyper_connection_mixer.",false);
        head_=loader.mx("lm_head",248320,2048);
        routed_.borrow_readout(logits_.data(),head_.rows);
        if (preload) {
            if (!first_route || !backing) throw std::invalid_argument("missing first-route backing");
            for (auto& layer:layers_) layer.experts.stage();
#ifdef MUXRT_RETAIN_EXPERTS
            cache_.finish_staging(layers_.size(),256);
#endif
        }
        std::vector<uint8_t>().swap(staging_);
    }
    const ExpertCache& cache() const { return cache_; }
    // A failed launch invalidates only this sequence. Reset before reuse.
    std::vector<float> forward(Session& s,const uint32_t* ids,size_t n,bool a4_prefill=false,
                               bool need_logits=true,int32_t* token=nullptr,float* logprob=nullptr) {
        if (&s.owner_!=this || !s.valid_ || !ids || !n || n>s.limit_-s.position_)
            throw std::invalid_argument("invalid sequence or context overflow");
        for (size_t i=0;i<n;++i) if (ids[i]>=248320) throw std::out_of_range("invalid token");
        s.valid_=false;
        while (n) {
            size_t rows=std::min<size_t>(chunk,n);
            step(s,ids,rows,a4_prefill,need_logits && n==rows);
            ids+=rows;
            n-=rows;
        }
        if (!need_logits) {
            checked(cudaGetLastError());
            s.valid_=true;
            return {};
        }
        if (token) {
            // The final projection has consumed the routed scratch. It is
            // stream ordered and large enough for all partial records.
            namespace pick=muxrt::cuda::greedy;
            auto* records=reinterpret_cast<pick::Partial*>(routed_.rounded.data());
            pick::Partials host;
            if (logprob) pick::partials<true><<<pick::partitions,256>>>(logits_.data(),head_.rows,records);
            else pick::partials<false><<<pick::partitions,256>>>(logits_.data(),head_.rows,records);
            checked(cudaGetLastError());
            checked(cudaMemcpy(host.data(),records,sizeof(host),cudaMemcpyDeviceToHost));
            if (pick::finish(host,head_.rows,*token,logprob)) {
                s.valid_=true;
                return {};
            }
        }
        std::vector<float> scores(head_.rows);
        checked(cudaMemcpy(scores.data(),logits_.data(),scores.size()*sizeof(float),cudaMemcpyDeviceToHost));
        for (auto& score:scores) {
            if (!std::isfinite(score)) throw std::runtime_error("nonfinite score");
        }
        s.valid_=true;
        return scores;
    }
private:
    void step(Session& s,const uint32_t* ids,size_t rows,bool a4_prefill,bool readout) {
        // Only the second layer consumes sparse inputs. Start one read for
        // the current grant while the worker prepares the first layer.
        Lookup::Batch lookup;
        std::future<Lookup::Batch> pending;
        auto& table=layout_.tensor("model.language_model.embed_tokens.weight");
        if (!table.cached && rows>=tile_rows) pending=ple_->table.prepare(s.history_,ids,rows);
        else lookup=ple_->table.gather(s.history_,ids,rows);
        auto& w=work_;
        std::vector<B> embeddings(rows*8192);
        constexpr size_t window=32;
        for (size_t r=0;r<rows;r++) {
            if (!table.cached && rows>=tile_rows && r%window==0)
                for (size_t j=r;j<std::min(rows,r+window);++j) table.prefetch_row(ids[j]);
            B* x=embeddings.data()+r*8192;
            table.row(ids[r],x,4096);
            for(int j=1;j<4;j++) std::copy_n(x,2048,x+j*2048);
        }
        checked(cudaMemcpy(residual_.data(),embeddings.data(),embeddings.size()*sizeof(B),cudaMemcpyHostToDevice));
        unsigned linear=0,full=0;
        for (size_t i=0;i<layers_.size();++i) {
            auto& layer=layers_[i];
            if (i==1 && pending.valid()) lookup=pending.get();
            const bool last=i+1==layers_.size();
            for (unsigned r=0,n=0;r<rows;r+=n) {
                n=projection_span(rows-r,w.capacity);
                B* x=residual_.data()+r*8192;
                int pos=int(s.position_+r);
                if (i==1) ple_->apply(w,x,s.taps_.data(),pos,lookup,r,n);
                layer.attn_mix.prefill(w,x,n,r,rows);
                if (layer.linear) layer.linear->apply(w,s.linear_[linear],pos,n);
                else {
                    unsigned queries=last ? unsigned(readout && r+n==rows) : n;
                    layer.full->apply(w,s.full_[full],pos,n,queries);
                }
                // Attention has committed these rows to the sequence state.
                // No later layer consumes unrequested final residuals.
                if (last && (!readout || r+n<rows)) continue;
                unsigned skip=last ? n-1 : 0;
                inject<<<dim3(32,n-skip),256>>>(x+skip*8192,w.result+skip*2048,w.gains+skip*4,2048,4);
                layer.mlp_mix.prefill(w,x+skip*8192,n-skip,r+skip,rows,inputs_.data()+(r+skip)*2048,gains_.data()+(r+skip)*4);
            }
            if (layer.linear) ++linear; else ++full;
            if (last && !readout) break;
            size_t start=last ? rows-1 : 0;
            layer.experts.prefill(inputs_.data()+start*2048,updates_.data()+start*2048,
                                  rows-start,routed_,a4_prefill && !last);
            inject<<<dim3(32,rows-start),256>>>(residual_.data()+8192*start,updates_.data()+2048*start,
                                              gains_.data()+4*start,2048,4);
            checked(cudaGetLastError());
        }
        if (readout) {
            final_->apply(w,residual_.data()+(rows-1)*8192);
            project(head_,w.mixed,logits_.data(),w.scratch);
        }
        s.position_+=rows;
        s.history_=std::move(lookup.next);
    }
};
} // namespace mixed_moe
