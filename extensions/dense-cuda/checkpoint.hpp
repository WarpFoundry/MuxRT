// The plugin reads tensor metadata without allocating GPU storage. Validate
// every required shape before any device launch, even for cached packages.
#pragma once
#include <nlohmann/json.hpp>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <cmath>
#include "compact_vocab.hpp"
#include <muxrt/bf16_row_layout.hpp>
#include <muxrt/expert_shape.hpp>
#ifdef MUXRT_DENSE_CUBLAS
#include <muxrt/bf16_gemm.cuh>
#include <muxrt/bf16_pair.cuh>
#if CUBLAS_VER_MAJOR >= 13 && CUDART_VERSION >= 13000
#define MUXRT_DENSE_NVFP4
#include <muxrt/nvfp4.cuh>
#ifdef MUXRT_SM120_FP4
#include <muxrt/nvfp4_decode.cuh>
#define MUXRT_DENSE_FP4_TILES
#endif
#endif
#endif

namespace dense {
using Json = nlohmann::json;
namespace fs = std::filesystem;

inline void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

inline Json read_json(const fs::path& path) {
    require(fs::file_size(path) <= 16 * 1024 * 1024, "metadata too large");
    return Json::parse(std::ifstream(path));
}

inline unsigned dimension(const Json& value, unsigned max = 65536) {
    require(value.is_number_unsigned() && value > 0 && value <= max, "invalid model dimension");
    return value.get<unsigned>();
}

// Only static symmetric W8 with one scale per output channel is executable.
// Keep unsupported activation, grouping and zero-point policies out of the loader.
inline bool channel_pack(Json q) {
    if (!q.is_object() || !q.contains("config_groups")) return false;
    const auto groups = q.at("config_groups");
    if (!groups.is_object() || groups.size()!=1) return false;
    q.erase("config_groups");
    if (!q.contains("ignore") || !q.at("ignore").is_array()) return false;
    q.erase("ignore");
    for (auto key : {"kv_cache_scheme","moe_sparsity_config","global_compression_ratio"})
        if (q.contains(key) && q.at(key).is_null()) q.erase(key);
    if (q != Json{{"quant_method","compressed-tensors"},{"format","pack-quantized"},
                  {"quantization_status","compressed"}}) return false;
    auto group = groups.begin().value();
    if (!group.is_object()) return false;
    if (!group.contains("weights") || !group.at("weights").is_object()) return false;
    auto& weights = group.at("weights");
    if (weights.contains("group_size") && weights.at("group_size").is_null()) weights.erase("group_size");
    for (auto key : {"input_activations","output_activations","format"})
        if (group.contains(key) && group.at(key).is_null()) group.erase(key);
    return group == Json{{"targets",Json::array({"Linear"})},
                         {"weights",{{"num_bits",8},{"type","int"},{"strategy","channel"},
                                     {"symmetric",true},{"dynamic",false}}}};
}

inline bool nvfp4_pack(const Json& q) {
    constexpr auto format="nvfp4-pack-quantized";
    if (!q.is_object() || q.value("format","")!=format) return false;
    auto groups=q.at("config_groups");
    if (!groups.is_object() || groups.size()!=1) return false;
    auto& group=groups.begin().value();
    auto valid=[](const Json& t,Json dynamic) {
        return t.at("num_bits")==4 && t.at("type")=="float" && t.at("dynamic")==dynamic &&
               t.at("group_size")==16 && t.at("strategy")=="tensor_group" && t.at("symmetric")==true &&
               (!t.contains("actorder") || t.at("actorder").is_null()) &&
               (!t.contains("block_structure") || t.at("block_structure").is_null());
    };
    return q.at("quant_method")=="compressed-tensors" && q.at("quantization_status")=="compressed" &&
           q.at("ignore")==Json::array({"lm_head"}) && q.at("kv_cache_scheme").is_null() &&
           q.at("sparsity_config").empty() && q.at("transform_config").empty() &&
           group.at("targets")==Json::array({"Linear"}) && group.at("format")==format &&
           group.at("output_activations").is_null() && valid(group.at("weights"),false) &&
           valid(group.at("input_activations"),"local");
}

inline float rotary_theta(const Json& config) {
    if (config.contains("rope_parameters") && !config.at("rope_parameters").is_null()) {
        const auto& rope=config.at("rope_parameters");
        require(rope.at("rope_type")=="default" &&
                (!config.contains("rope_theta") || rope.at("rope_theta")==config.at("rope_theta")),
                "expected standard rotary parameters");
        return rope.at("rope_theta");
    }
    return config.at("rope_theta");
}

struct Shape {
    unsigned hidden, inner, layers, vocab, heads, kv, dim;
    float eps, theta;
    unsigned experts=0, top_k=0, expert_width=0;
    bool normalize_routes=false;
    size_t expert_index_bytes=0;
    std::set<unsigned> routed;
    muxrt::cuda::ExpertShape expert_shape(unsigned n) const {
        return {n,top_k,experts,hidden,expert_width,0};
    }
    size_t expert_bytes() const {
        if (!experts) return 0;
        const auto shape=expert_shape(rows());
        return 2*rows()*top_k*sizeof(unsigned)+shape.scratch_bytes();
    }
    size_t compact_bytes=0,projection_bytes=0;
    unsigned prefill_layers=0,prefill_probe=0;
    size_t measured_bytes=0;
    size_t prefill_bytes() const {
        if (measured_bytes) return measured_bytes;
        // Fused QKV and output matrices, in the checkpoint BF16 layout.
        return size_t(prefill_layers)*hidden*(2*q_size()+2*kv_size())*sizeof(uint16_t);
    }
    size_t projection_scratch() const {
        return projection_bytes ? size_t(2)*inner*hidden*sizeof(uint16_t)+sizeof(unsigned) : 0;
    }
    bool qk_norm, tied, fp4, w8, compressed;
    bool full_reduction=false, striped_post=false;
    const char* post_norm() const {
        if (!full_reduction || hidden!=2560) return nullptr;
        return striped_post ? "striped" : "grouped";
    }
    bool mha_window=false, paged_bf16=false, bf16_logits=false, bf16_activations=false;
    bool row_cache() const { return hidden==1024 || mha_window; }
    enum class Tiles { none, qkv, striped, gate, all };
    Tiles tiles=Tiles::none;
    bool gate_tiles() const { return tiles==Tiles::gate || tiles==Tiles::all; }
    bool striped_tiles() const { return tiles==Tiles::striped || tiles==Tiles::all; }
    size_t tile_bytes() const {
#ifdef MUXRT_DENSE_FP4_TILES
        if (tiles!=Tiles::none) {
            unsigned rows=q_size()+2*kv_size()+(gate_tiles() ? 2*inner : 0);
            if (striped_tiles()) rows+=q_size()+inner;
            return layers*muxrt::cuda::nvfp4::decode::bytes(rows,hidden);
        }
#endif
        return 0;
    }
    unsigned pair_layers=0;
    bool cache_projections=false;
    size_t pair_bytes() const {
#ifdef MUXRT_DENSE_CUBLAS
        unsigned rows=2*inner;
        if (row_cache() || cache_projections) rows+=2*q_size()+2*kv_size()+inner;
        return pair_layers*muxrt::cuda::bf16_pair::bytes(rows,hidden);
#else
        return 0;
#endif
    }
    // Only the loader needs the names. Kernels dispatch on the loaded weights.
    std::set<std::string> bf16_projections;
    bool quantized(const std::string& name) const {
        return w8 && !bf16_projections.count(name);
    }
    static constexpr unsigned span = 1024, span_width = 2, max_width = 4, chunk = 256, page = 16;
    unsigned context = span, sessions = span_width;
    unsigned q_size() const { return heads * dim; }
    unsigned kv_size() const { return kv * dim; }
    size_t cache_elements() const { return size_t(context) * sessions * kv_size(); }

    static constexpr size_t batch = size_t(chunk) * span_width;
    // The vocabulary readout can describe up to 32 groups per row.
    size_t readout_bytes() const {
        if (compact_bytes) return size_t(vocab)*(hidden/256)*sizeof(unsigned);
        return hidden%256==0 && hidden<=8192 ? size_t(vocab)*sizeof(unsigned) : 0;
    }
    static constexpr unsigned first_tensor_row=17;
    unsigned opening_min() const { return paged_bf16 ? first_tensor_row : 2; }
    unsigned opening_limit=128;
    bool packed_opening=false;
    bool shared_opening() const {
        return (full_reduction && full_window() && !fp4) || paged_bf16;
    }
    // Only the optional full-window worker consumes original-order BF16
    // projection weights. The packed plan selects KV precision separately.
    bool full_window() const {
        if (experts) return false;
#ifdef MUXRT_DENSE_CUBLAS
        if (fp4 || mha_window) return true;
        const bool supported=(hidden==2560 && inner==9728 && layers==36 && heads==32) ||
                             (hidden==1024 && inner==3072 && layers==28 && heads==16);
        return !w8 && qk_norm && tied && supported && kv==8 && dim==128 &&
               muxrt::cuda::Bf16Gemm::available();
#else
        return false;
#endif
    }
    // The full gate cache is an SM120-only layout. On this profile four
    // 240-row turns amortize the layer launches for a 960-token prompt.
    // A request can still lower the cap to prioritize decode cadence.
    unsigned mixed_chunk() const {
        if (!full_window()) return 0;
        if (fp4) return 320;
        return pair_layers == layers ? 256 : 128;
    }
    unsigned window() const { return full_window() ? span : chunk; }
    // A fresh BF16 opening shares dense projections across all sessions.
    // Causal attention still runs in pairs. Reserve the larger of these
    // layouts before advertising the opening to the host.
    size_t rows() const {
        const size_t pair=size_t(window())*span_width;
        return packed_opening ? pair : std::max(pair,size_t(opening_limit)*sessions);
    }
    size_t rotary_bytes() const { return size_t(context)*128*sizeof(float); }

    // Capacities in float words, shared by inspection and the actual pool.
    // Only full-window shapes use this layout. Span Q and attention are
    // simultaneous BF16 views. The BF16 MLP later takes the whole stage.
    struct WindowWorkspace {
        size_t residual, saved, stage, attention_offset, terminal, kv, projection;
        size_t words() const { return residual + saved + stage + terminal + 2*kv + projection; }
    };
    WindowWorkspace window_workspace() const {
        const size_t n=rows(), half=n*q_size()/2;
        const size_t middle=fp4 ? 0 : n*inner/2;
        // One terminal row may hold a BF16 gate/up pair during the
        // compact-GEMM probe, a float decode query, or a saved last row.
        return {n*hidden,size_t(window())*sessions*hidden,std::max(2*half,middle),half,
                sessions*size_t(std::max({inner,q_size(),hidden})),
                sessions*size_t(kv_size()),n*inner};
    }
    bool bf16_kv() const { return full_window() || paged_bf16; }
    size_t cache_bytes() const { return cache_elements() * (bf16_kv() ? 2 : 4); }
    size_t kv_bytes() const { return cache_bytes()*2*layers; }
    // Final normalization still needs x and normalized. Query rows and
    // projection scratch are dead by then, even for unencoded vocabularies.
    bool query_fits_scores() const {
        return rows()*q_size()>=size_t(sessions)*vocab;
    }
    bool paged_readout() const {
        return paged_bf16 && (query_fits_scores() ||
            scratch_elements()/2>=size_t(sessions)*vocab);
    }
    unsigned dense_width() const { return routed.size()==layers ? 0 : inner; }
    // With BF16 pages the projection consumes the attention output in
    // place. Scalar projections read FP32 rows and never split them.
    bool share_attention() const { return paged_bf16 && !w8 && !fp4; }
    size_t scratch_elements() const {
        if (full_window()) return 0; // Packed inputs use the shared stage.
        return 2 * batch * std::max({hidden, q_size(), dense_width()});
    }

    // The decoder allocates every turn buffer at load, including both prefill rows.
    bool scratchless_bf16() const { return full_reduction && row_cache(); }
    size_t workspace_bytes() const {
        const auto batch = rows();
        const auto activations = full_window() ? window_workspace().words()
            : batch * (2*(hidden + kv_size() + dense_width()) + q_size()*(share_attention()?1:2));
        const auto pages = sessions * context / page;
        // Each token has a token ID and a pair of page-table coordinates.
        size_t gemm=0;
#ifdef MUXRT_DENSE_CUBLAS
#ifdef MUXRT_DENSE_NVFP4
        if (fp4) gemm=muxrt::cuda::nvfp4::Gemm::workspace_bytes;
        else
#endif
        if (full_window() && !scratchless_bf16()) gemm=muxrt::cuda::Bf16Gemm::workspace_bytes;
#endif
        // Full-window readout reuses projection output after the last MLP.
        const size_t scores = full_window() || paged_readout() ? 0 : vocab;
        return expert_bytes() + projection_scratch() + prefill_bytes() + gemm + (full_window() ? rotary_bytes() : 0) + tile_bytes() + pair_bytes()
            + (activations + scores) * sizeof(float) + scratch_elements() * sizeof(uint16_t)
            + (3 * batch + pages) * sizeof(uint32_t) + sessions*sizeof(uint64_t) + readout_bytes();
    }

    Shape(const Json& config, const Json& plugin)
        : hidden(dimension(config.at("hidden_size"))),
          inner(dimension(config.at("intermediate_size"))),
          layers(dimension(config.at("num_hidden_layers"), 256)),
          vocab(dimension(config.at("vocab_size"), 524288)),
          heads(dimension(config.at("num_attention_heads"), 256)),
          kv(dimension(config.at("num_key_value_heads"), heads)),
          dim(config.contains("head_dim") ? dimension(config.at("head_dim"), 128) : hidden / heads),
          eps(config.at("rms_norm_eps")), theta(rotary_theta(config)),
          qk_norm(plugin.at("qk_norm")), tied(config.at("tie_word_embeddings")),
          fp4(config.contains("quantization_config") && nvfp4_pack(config.at("quantization_config"))),
          w8(!fp4 && config.contains("quantization_config")),
          compressed(w8 && channel_pack(config.at("quantization_config"))) {
        if (plugin.value("routed_softmax",false)) {
            experts=dimension(config.at(config.contains("num_experts") ?
                "num_experts" : "num_local_experts"),256);
            require(!config.contains("num_local_experts") || config.at("num_local_experts")==experts,
                    "conflicting expert counts");
            top_k=dimension(config.at("num_experts_per_tok"),experts);
            expert_width=dimension(config.at("moe_intermediate_size"));
            normalize_routes=config.at("norm_topk_prob");
            const unsigned step=dimension(config.at("decoder_sparse_step"),layers);
            const auto& dense=config.at("mlp_only_layers");
            require(!fp4 && !w8 && dense.is_array() && expert_shape(batch).scratch_bytes(),
                    "expected BF16 routed projections with widths divisible by eight");
            for (unsigned i=step-1;i<layers;i+=step) routed.insert(i);
            for (const auto& i:dense) {
                require(i.is_number_unsigned() && i<layers,"invalid dense layer index");
                routed.erase(i.get<unsigned>());
            }
            require(!routed.empty(),"missing routed layer");
            if (plugin.value("bf16_pack_experts",false))
                expert_index_bytes=expert_shape(1).packed_index_bytes();
        }
#ifdef MUXRT_DENSE_CUBLAS
        // Split-half RoPE without Q/K normalization, one KV head per query.
        mha_window=plugin.contains("bf16_reduction") && !qk_norm && !fp4 && !w8 && tied &&
            hidden==2048 && inner==8192 && heads==32 && kv==heads && dim==64 &&
            muxrt::cuda::Bf16Gemm::available() && muxrt::cuda::Bf16Gemm::supports_full_reduction();
#endif
        if (plugin.contains("max_sessions")) {
            sessions=dimension(plugin.at("max_sessions"),max_width);
            require(sessions==span_width || sessions==max_width, "max_sessions must be 2 or 4");
        }
        if (plugin.contains("kv_dtype")) {
            const auto& dtype=plugin.at("kv_dtype");
            require(dtype=="BF16" || (dtype=="FP32" && !full_window()),
                    "invalid KV dtype for this execution plan");
            paged_bf16=!full_window() && dtype=="BF16";
        } else if (sessions==max_width && !w8 && !fp4 && !experts &&
                   plugin.contains("bf16_reduction") && plugin.at("bf16_reduction")=="auto") {
            // Four sessions need BF16 pages. An automatic dense profile
            // can satisfy that contract even without a full-window kernel.
            paged_bf16=!full_window();
        }
        require(sessions!=max_width || bf16_kv(),
                "four sessions require the BF16 KV plan");
        if (plugin.contains("paged_activation_dtype")) {
            const auto& dtype=plugin.at("paged_activation_dtype");
            require(paged_bf16 && !w8 && !fp4 && (dtype=="BF16" || dtype=="FP32"),
                    "invalid activation dtype for this execution plan");
            bf16_activations=dtype=="BF16";
        }
        if (plugin.contains("paged_logits_dtype")) {
            const auto& dtype=plugin.at("paged_logits_dtype");
            require(paged_bf16 && !w8 && !fp4 && (dtype=="BF16" || dtype=="FP32"),
                    "invalid logits dtype for this execution plan");
            bf16_logits=dtype=="BF16";
        }
        if (plugin.contains("bf16_reduction")) {
            const auto& policy=plugin.at("bf16_reduction");
            require(policy=="auto" || policy=="full","expected bf16_reduction auto or full");
            // Only a BF16 full-window plan owns a cuBLAS reduction policy.
            const bool eligible=!fp4 && full_window();
            if (policy=="full")
                require(eligible,"full reduction requires full-window BF16 weights");
#ifdef MUXRT_DENSE_CUBLAS
            full_reduction=eligible && muxrt::cuda::Bf16Gemm::supports_full_reduction();
            if (policy=="full") require(full_reduction,"missing cublasSetMathMode in libcublas.so.13");
#endif
        }
        if (!fp4 && full_window() && plugin.contains("bf16_pair_layers") && plugin.at("bf16_pair_layers")!="off")
            pair_layers=dimension(plugin.at("bf16_pair_layers"),layers);
        if (fp4) {
#ifdef MUXRT_DENSE_NVFP4
            require(plugin.at("model_type")=="qwen3" && qk_norm && hidden==2560 && inner==9728 &&
                    layers==36 && heads==32 && kv==8 && dim==128, "unsupported NVFP4 shape");
            require(muxrt::cuda::nvfp4::Gemm::available(),"NVFP4 requires libcublasLt.so.13. Install cuBLAS 13 or set MUXRT_CUBLAS_ROOT to its absolute prefix");
#else
            throw std::runtime_error("NVFP4 requires a CUDA 13 worker with cuBLASLt");
#endif
        }
        require(!w8 || (plugin.at("model_type") == "qwen3" &&
                (compressed || config.at("quantization_config") == Json{{"quant_method","dense-w8-row-v1"}})),
                "unsupported dense quantization layout");
        if (compressed) {
            for (const auto& entry : config.at("quantization_config").at("ignore")) {
                require(entry.is_string() && bf16_projections.insert(entry.get<std::string>()).second,
                        "expected unique ignored module names");
            }
            require(bf16_projections.erase("lm_head")==1, "expected BF16 lm_head");
            // A shared projection launch has one operand type. Validate each
            // fused group before reading weights or allocating GPU storage.
            size_t matched = 0;
            for (unsigned i=0; i<layers; ++i) {
                const auto p = "model.layers."+std::to_string(i)+".";
                const auto a = p+"self_attn.", m = p+"mlp.";
                const bool q = quantized(a+"q_proj"), gate = quantized(m+"gate_proj");
                require(q == quantized(a+"k_proj") && q == quantized(a+"v_proj") &&
                        gate == quantized(m+"up_proj"), "inconsistent fused projection precision");
                matched += 3*!q + 2*!gate + !quantized(a+"o_proj") + !quantized(m+"down_proj");
            }
            require(matched == bf16_projections.size() && matched < 7*layers,
                    "expected exact projection names and at least one W8 projection");
        }
        // Fix the post-attention reduction order at import. All cache
        // tiers and request widths must use the same numerical policy.
        if (plugin.contains("bf16_post_norm")) {
            const auto& norm=plugin.at("bf16_post_norm");
            require(norm=="striped" || norm=="grouped","expected bf16_post_norm striped or grouped");
            require(post_norm()!=nullptr,"post norm requires full 2560-channel BF16");
            striped_post=norm=="striped";
        }
        // Restoring single-copy weights once per opening is expensive.
        // Pack uneven lengths into the existing two-span workspace.
        // An explicit per-row limit keeps its original reservation.
        if (sessions==max_width && plugin.value("bf16_single_copy",false) &&
            shared_opening() && !plugin.contains("bf16_opening_limit")) {
            packed_opening=true;
            opening_limit=span;
        }
        if (plugin.contains("bf16_opening_limit")) {
            require(sessions==max_width && shared_opening(),
                    "opening limit requires four sessions and full BF16");
            // Only the row-cache implementation bypasses its pair-sized
            // terminal lookup for a shared opening.
            const auto upper=paged_bf16 ? batch/max_width : (row_cache() ? span : 256);
            opening_limit=dimension(plugin.at("bf16_opening_limit"),upper);
            require(opening_limit>=opening_min(),"opening limit below minimum batched prompt length");
        }
        if (plugin.contains("context_tokens")) {
            context=dimension(plugin.at("context_tokens"),4096);
            require(context==span || ((context==2048 || context==4096) && full_window()),
                    "extended context requires the BF16 KV plan and 2048 or 4096 tokens");
        }
        require(config.at("architectures") == Json::array({plugin.at("architecture")}) &&
                config.at("model_type") == plugin.at("model_type"), "incompatible architecture");
        require(config.at("hidden_act") == "silu" &&
                !config.value("attention_bias", false) && !config.value("mlp_bias", false) &&
                !config.value("rope_interleaved", false) && !config.value("use_sliding_window", false) &&
                (!config.contains("rope_scaling") || config.at("rope_scaling").is_null()) &&
                dimension(config.at("max_position_embeddings"), 1u << 30) >= context &&
                (dim == 64 || dim == 128) && heads % kv == 0 &&
                (config.contains("head_dim") || hidden % heads == 0) &&
                eps > 0 && std::isfinite(eps) && theta > 0 && std::isfinite(theta),
                "unsupported decoder configuration (requires standard RoPE, head size 64 or 128)");
    }
};

struct Tensor {
    fs::path file;
    size_t offset, bytes;
    Json shape;
    std::string dtype = "BF16";
};

inline size_t projection_storage(const Tensor& t,unsigned lanes) {
    muxrt::cuda::bf16_rows::RowLayout layout(t.shape.at(1),lanes);
    const size_t group=layout.group_bytes();
    require(t.bytes%group==0,"invalid BF16 projection tiles");
    const size_t chunk=std::max(size_t(1),(4u<<20)/group)*group;
    std::vector<uint16_t> data(chunk/sizeof(uint16_t));
    std::ifstream file(t.file,std::ios::binary);
    file.seekg(t.offset);
    size_t packed=0;
    for (size_t pos=0;pos<t.bytes;pos+=chunk) {
        const size_t size=std::min(chunk,t.bytes-pos);
        require(bool(file.read(reinterpret_cast<char*>(data.data()),size)),"short projection read");
        packed+=layout.packed_bytes(data.data(),size);
    }
    return packed;
}

static bool automatic_storage(const Json& plugin) {
    return !plugin.contains("bf16_single_copy") && !plugin.contains("bf16_pair_layers") &&
           !plugin.contains("bf16_gate_cache_layers");
}

class Checkpoint {
    std::map<std::string, Tensor> tensors;
    // Expose stacked gate/up and down tensors as file slices. This only
    // changes metadata after validating the original shard index and ranges.
    void split_experts(const std::string& prefix) {
        auto gate=tensors.find(prefix+"gate_up_proj");
        if (gate==tensors.end()) return;
        auto down=tensors.find(prefix+"down_proj");
        const unsigned e=shape.experts,h=shape.hidden,m=shape.expert_width;
        require(gate->second.shape==Json::array({e,2*m,h}) &&
                down!=tensors.end() && down->second.shape==Json::array({e,h,m}),
                "invalid stacked expert projections");
        const size_t bytes=size_t(h)*m*2;
        for (unsigned i=0;i<e;++i) {
            const auto base=prefix+std::to_string(i)+".";
            auto slice=[&](const Tensor& t,const char* name,unsigned index,Json dims) {
                require(tensors.emplace(base+name+".weight",
                    Tensor{t.file,t.offset+index*bytes,bytes,dims}).second,
                    "duplicate expert projection");
            };
            slice(gate->second,"gate_proj",2*i,{m,h});
            slice(gate->second,"up_proj",2*i+1,{m,h});
            slice(down->second,"down_proj",i,{h,m});
        }
        tensors.erase(gate);
        tensors.erase(down);
    }

    void shard(const fs::path& file, const Json& index) {
        const auto bytes = fs::file_size(file);
        std::ifstream input(file, std::ios::binary);
        uint64_t header = 0;
        input.read(reinterpret_cast<char*>(&header), sizeof(header));
        require(input && header && header <= 32*1024*1024 && header + 8 <= bytes, "invalid SafeTensors header");
        std::string raw(header, ' ');
        require(bool(input.read(raw.data(), header)), "truncated header");
        auto meta = Json::parse(raw);
        std::map<size_t, size_t> spans;
        for (const auto& [key, entry] : meta.items()) {
            if (key == "__metadata__") continue;
            require(index.is_null() || index.at(key) == file.filename().string(), "wrong shard for " + key);
            const auto& range = entry.at("data_offsets");
            const auto& dims = entry.at("shape");
            const std::string dtype = entry.at("dtype");
            require((dtype == "BF16" || (shape.fp4 && (dtype=="U8" || dtype=="F8_E4M3" || dtype=="F32")) ||
                     (shape.w8 && (shape.compressed
                        ? (dtype == "I32" || dtype == "I64") : (dtype == "I8" || dtype == "F32")))) &&
                    range.is_array() && range.size() == 2 &&
                    range[0].is_number_unsigned() && range[1].is_number_unsigned() &&
                    dims.is_array() && (dims.size() == 1 || dims.size() == 2 || (shape.experts && dims.size()==3)), "invalid dense tensor " + key);
            size_t start = range[0], end = range[1], size = (dtype == "I8" || dtype=="U8" || dtype=="F8_E4M3") ? 1 : dtype == "BF16" ? 2 : dtype == "I64" ? 8 : 4;
            for (const auto& d : dims) size *= dimension(d, 524288);
            require(end <= bytes - header - 8 && end > start && end - start == size &&
                    spans.emplace(start, end).second, "invalid tensor range " + key);
            require(tensors.emplace(key, Tensor{file, 8 + header + start, size, dims, dtype}).second,
                    "duplicate tensor " + key);
        }
        size_t cursor = 0;
        for (const auto& [start, end] : spans) {
            require(cursor == start, "overlapping or incomplete tensor data");
            cursor = end;
        }
        require(cursor == bytes - header - 8, "unexpected trailing tensor data");
        weight_bytes += cursor;
    }
public:
    using Globals=std::pair<float,float>;
    std::map<std::string,Globals> globals;
    Shape shape;
    std::set<std::string> files{"config.json"};
    size_t weight_bytes = 0;
    Checkpoint(const fs::path& root, const Json& plugin)
        : shape(read_json(root / "config.json"), plugin) {
        const std::string name = "model.safetensors.index.json";
        if (fs::exists(root / name)) {
            const Json index = read_json(root / name).at("weight_map");
            require(index.is_object(), "invalid weight map");
            std::set<std::string> parts;
            for (const auto& entry : index) {
                std::string part = entry.get<std::string>();
                require(fs::path(part).filename() == part && fs::path(part).extension() == ".safetensors" &&
                        part.find('\0') == std::string::npos, "invalid shard path");
                parts.insert(part);
            }
            files.insert(name);
            for (const auto& part : parts) {
                shard(root / part, index);
                files.insert(part);
            }
            require(index.size() == tensors.size(), "missing indexed tensor");
        } else {
            files.insert("model.safetensors");
            shard(root / "model.safetensors", nullptr);
        }
        const auto& s = shape;
        get("model.embed_tokens", {s.vocab, s.hidden});
        get("model.norm", {s.hidden});
        if (!s.tied || tensors.count("lm_head.weight")) get("lm_head", {s.vocab, s.hidden});
        const bool standalone=plugin.value("bf16_single_copy",false);
        const bool views=plugin.value("bf16_prefill_cache",false);
        if (plugin.contains("bf16_prefill_probe_tokens")) {
            shape.prefill_probe=dimension(plugin.at("bf16_prefill_probe_tokens"),512);
            require(views && shape.prefill_probe>=32,
                    "BF16 prefill probe requires cache and at least 32 tokens");
        }
        if (plugin.contains("bf16_prefill_max_mib")) {
            require(shape.prefill_probe,"prefill view limit requires a measured probe");
            dimension(plugin.at("bf16_prefill_max_mib"),65536);
        }
        require(!views || standalone || automatic_storage(plugin),
                "BF16 prefill cache requires single-copy projections");
        if (standalone || views)
            require(s.full_window() && s.row_cache() && s.full_reduction && !s.w8 && !s.fp4 &&
                    !plugin.contains("bf16_pair_layers") && !plugin.contains("bf16_gate_cache_layers"),
                    "single-copy projections require full BF16 row profiles without pinned caches");
        auto projection = [&](const std::string& name, Json dims) {
            if (standalone) {
                const auto& t=get(name,dims);
                const size_t packed=projection_storage(t,dims.at(1)==s.inner ? 32 : 16);
                shape.projection_bytes+=packed;
                weight_bytes=weight_bytes-t.bytes+packed;
                return;
            }
            if (s.fp4) {
                const unsigned rows=dims.at(0),cols=dims.at(1);
                const auto& t=get(name);
                const auto& scale=row_scale(name);
                require(t.dtype=="U8" && t.shape==Json::array({rows,cols/2}) &&
                        scale.dtype=="F8_E4M3" && scale.shape==Json::array({rows,cols/16}),
                        "invalid NVFP4 projection "+name);
                auto scalar=[&](const char* suffix) {
                    const auto& v=tensors.at(name+suffix);
                    std::ifstream input(v.file,std::ios::binary);
                    float value;
                    input.seekg(v.offset);
                    require(v.dtype=="F32" && v.shape==Json::array({1}) &&
                            input.read(reinterpret_cast<char*>(&value),sizeof(value)) &&
                            value>0 && std::isfinite(value),"invalid NVFP4 global scale "+name);
                    return value;
                };
                globals.emplace(name,Globals{scalar(".input_global_scale"),scalar(".weight_global_scale")});
                weight_bytes-=2*sizeof(float);
                return;
            }
            if (!s.quantized(name)) { get(name,dims); return; }
            const auto& scale = row_scale(name);
            if (s.compressed) {
                const auto& t = tensors.at(name+".weight_packed");
                const auto& shape_tensor = tensors.at(name+".weight_shape");
                const unsigned rows = dims.at(0), cols = dims.at(1);
                require(t.dtype == "I32" && cols%4 == 0 && t.shape == Json::array({rows,cols/4}) &&
                        scale.dtype == "BF16" && scale.shape == Json::array({rows,1}) &&
                        shape_tensor.dtype == "I64" && shape_tensor.shape == Json::array({2}),
                        "invalid compressed W8 projection " + name);
                std::ifstream input(shape_tensor.file,std::ios::binary);
                int64_t original[2];
                input.seekg(shape_tensor.offset);
                require(input.read(reinterpret_cast<char*>(original),sizeof(original)) &&
                        original[0] == rows && original[1] == cols, "invalid original shape " + name);
                // Only codes and expanded FP32 scales reside on device.
                weight_bytes = weight_bytes - shape_tensor.bytes - scale.bytes + rows*sizeof(float);
                return;
            }
            const auto& t = get(name);
            require(t.dtype == "I8" && t.shape == dims && scale.dtype == "F32" &&
                    scale.shape == Json::array({dims.at(0),1}), "invalid W8 projection " + name);
        };
        for (unsigned i = 0; i < s.layers; ++i) {
            auto p = "model.layers." + std::to_string(i) + ".";
            get(p+"input_layernorm", {s.hidden});
            get(p+"post_attention_layernorm", {s.hidden});
            for (auto name : {"k_proj","v_proj"}) projection(p+"self_attn."+name, {s.kv_size(), s.hidden});
            projection(p+"self_attn.q_proj", {s.q_size(), s.hidden});
            projection(p+"self_attn.o_proj", {s.hidden, s.q_size()});
            if (s.qk_norm) {
                get(p+"self_attn.q_norm", {s.dim});
                get(p+"self_attn.k_norm", {s.dim});
            }
            if (s.routed.count(i)) {
                split_experts(p+"mlp.experts.");
                get(p+"mlp.gate",{s.experts,s.hidden});
                for (unsigned j=0;j<s.experts;++j) {
                    auto e=p+"mlp.experts."+std::to_string(j)+".";
                    get(e+"gate_proj",{s.expert_width,s.hidden});
                    get(e+"up_proj",{s.expert_width,s.hidden});
                    get(e+"down_proj",{s.hidden,s.expert_width});
                }
                continue;
            }
            projection(p+"mlp.up_proj", {s.inner,s.hidden});
            projection(p+"mlp.gate_proj", {s.inner,s.hidden});
            projection(p+"mlp.down_proj", {s.hidden,s.inner});
            if (s.fp4) {
                auto a=p+"self_attn.",m=p+"mlp.";
                require(globals.at(a+"q_proj")==globals.at(a+"k_proj") &&
                        globals.at(a+"q_proj")==globals.at(a+"v_proj") &&
                        globals.at(m+"gate_proj")==globals.at(m+"up_proj"),
                        "inconsistent NVFP4 fused scales");
            }
        }
        if (plugin.value("bf16_compact_vocab",false)) {
            require(s.full_window() && s.full_reduction && s.tied && !s.fp4 && !s.w8 && s.readout_bytes(),
                    "compact vocabulary requires tied full-reduction BF16");
            const auto& table=get("model.embed_tokens");
            shape.compact_bytes=compact_vocab::visit(table);
            require(shape.compact_bytes+shape.readout_bytes()<table.bytes,"vocabulary does not compress");
        }
        require(tensors.size() == 2 + tensors.count("lm_head.weight") + s.layers * (9 + 2*s.qk_norm)
                + (s.experts ? s.routed.size()*(3*s.experts-2) : 0)
                + (7*s.layers - s.bf16_projections.size()) * (s.w8 + s.compressed + 3*s.fp4),
                "unsupported extra tensors");
    }
    const Tensor& row_scale(const std::string& name) const {
        return tensors.at(name+".weight_scale");
    }
    const Tensor& get(const std::string& name, Json expected = nullptr) const {
        auto it = tensors.find(name + ".weight");
        if (it == tensors.end() && (shape.compressed || shape.fp4) && expected.is_null())
            it = tensors.find(name + ".weight_packed");
        require(it != tensors.end() && (expected.is_null() || (it->second.dtype == "BF16" && it->second.shape == expected)),
                "missing or incompatible tensor " + name);
        return it->second;
    }
    template<class Capacity> Json describe(Capacity capacity) const {
        const auto kv = shape.kv_bytes();
        // Some tied checkpoints also serialize the output head. Decoder
        // aliases the embedding in that case and never allocates the copy.
        const auto duplicate = shape.tied && tensors.count("lm_head.weight") ? get("lm_head").bytes : 0;
        const auto saved=shape.compact_bytes ? get("model.embed_tokens").bytes-shape.compact_bytes : 0;
        const auto mib = capacity(weight_bytes - duplicate - saved + kv + shape.workspace_bytes()
                                  + shape.routed.size()*shape.expert_index_bytes);
        Json description={{"files", files}, {"target", {
            {"max_sessions", shape.sessions}, {"context", shape.context}, {"chunk", shape.window()},
            {"step_batch", {{"generate", shape.sessions}}},
            {"resident_mib", {{"$device",mib},{"cpu:0",384}}},
            {"work_mib", {{"$device",16}}}, {"session_mib",Json::object()}
        }}};
        if (shape.paged_bf16) {
            auto& options=description["target"]["worker_options"];
            options["paged_kv_dtype"]="BF16";
            options["paged_kv_bytes"]=kv;
            if (!shape.w8 && !shape.fp4) {
                options["paged_accumulation"]="FP32";
                if (shape.bf16_activations) options["paged_activation_dtype"]="BF16";
                options["paged_logits_dtype"]=shape.bf16_logits ? "BF16" : "FP32";
            }
        }
        if (shape.projection_bytes) description["target"]["worker_options"]["bf16_projection_bytes"]=shape.projection_bytes;
        if (shape.compact_bytes) description["target"]["worker_options"]["bf16_vocab_bytes"]=shape.compact_bytes;
        if (auto norm=shape.post_norm()) description["target"]["worker_options"]["bf16_post_norm"]=norm;
        if (shape.full_reduction) description["target"]["worker_options"]["bf16_reduction"]="full";
        if (shape.bf16_kv()) {
            description["target"]["open_batch"]={"generate"};
            // Larger prompts still publish each pair as soon as it completes.
            if (shape.sessions > Shape::span_width) {
                description["target"]["open_batch_limit"]={{"generate",Shape::span_width}};
                if (shape.shared_opening())
                    description["target"]["open_batch_expand"]["generate"]={
                        {"pointer","/input_ids"},{"min_items",shape.opening_min()},{"max_items",shape.opening_limit}};
                if (shape.packed_opening)
                    description["target"]["open_batch_work"]["generate"]={
                        {"pointer","/input_ids"},{"limit",shape.rows()},{"padded",false}};
            }
        }
        return description;
    }
};
} // namespace dense
