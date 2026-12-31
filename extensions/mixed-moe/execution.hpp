#pragma once
#include <muxrt/cuda_fixed_pool.hpp>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <stdexcept>
#include <string>

namespace mixed_moe {
struct Execution {
    unsigned context,chunk,slots;
    unsigned fixed_per_layer=0,host_slots=0,pin_slots=0;
    bool fp8_kv=false, a4_prefill=false, first_route=false, preload_experts=false;
    uint64_t input_cache_bytes=0;
    uint64_t host_mib() const {
        return 768+((host_slots*slot_bytes+(1u<<20)-1)>>20)+((input_cache_bytes+(1u<<20)-1)>>20);
    }
    static constexpr uint64_t slot_bytes=2048ull*512*3/16*9;
    // BF16 residual and inputs, FP32 gains and updates, top-8 routed outputs.
    static constexpr uint64_t row_bytes=2*(8192+2048)+4*(4+2048+8*2048);
    uint64_t resident_bytes() const {
        const uint64_t extra=chunk>32 ? (chunk-32)*row_bytes : 0;
        return ((2944ull+((extra+(1u<<20)-1)>>20))<<20)+slots*slot_bytes;
    }
};

inline Execution execution(const nlohmann::json& options) {
    using Json=nlohmann::json;
    // A worker compiled with a different arithmetic policy cannot safely
    // consume this descriptor, even when the source and plan match.
#if defined(MUXRT_UNIFORM_MATRIX)
    if (options.value("compute_mode",Json{})!="uniform-matrix")
#elif defined(MUXRT_EXPERIMENTAL_MATRIX)
    if (options.value("compute_mode",Json{})!="experimental-matrix")
#elif defined(MUXRT_EXPERIMENTAL_GATE_REPLAY)
    if (options.value("compute_mode",Json{})!="experimental-gate-replay")
#else
    if (options.contains("compute_mode"))
#endif
        throw std::invalid_argument("worker compute mode mismatch");
    auto n=options.value("context_tokens",Json(2048u));
    if (!n.is_number_unsigned() || n<1 || n>2048 || options.value("max_sessions",Json(1))!=1)
        throw std::invalid_argument("expected a single session and context 1..2048");
    Execution profile{n.get<unsigned>(),32,2048};
    if (options.contains("execution")) {
        const auto& plan=options.at("execution");
        const auto& sources=options.at("source_sha256");
        const auto& state=plan.at("state");
        Json routing={{"experts",256},{"top_k",8}};
        profile.first_route=plan.at("routing").value("fixed_order",Json{})=="first-route";
        if (profile.first_route) routing["fixed_order"]="first-route";
        if (plan.at("routing").contains("preload_experts")) {
            if (!profile.first_route || plan.at("routing").at("preload_experts")!=Json(true))
                throw std::invalid_argument("expert preloading requires first-route placement");
            routing["preload_experts"]=true;
            profile.preload_experts=true;
        }
        auto calibrated=routing;
        calibrated["prefill_activation"]="nvfp4_except_last_layer";
        profile.a4_prefill=plan.at("routing")==calibrated;
#ifdef MUXRT_EXPERIMENTAL_MATRIX
        if (profile.a4_prefill) throw std::invalid_argument("matrix mode requires BF16 expert activations");
#endif
        profile.fp8_kv=state==Json{{"linear_attention","fp32"},{"full_attention","float8_e4m3fn"},{"kv_scale",1}};
        Json graph=Json::array();
        for (unsigned i=0;i<40;++i) {
            if (i==1) graph.push_back({i,"ngram_lookup"});
            graph.push_back({i,i%4==3 ? "full_attention" : "linear_attention"});
            graph.push_back({i,"routed_shared_mlp"});
        }
        if (plan.at("format")!="axonmill.mixed-text.v1" || plan.at("context")!=2048 ||
            plan.at("graph")!=graph || (!profile.a4_prefill && plan.at("routing")!=routing) ||
            (!profile.fp8_kv && state!=Json{{"linear_attention","fp32"},{"full_attention","bf16"}}) ||
            !sources.is_object() || !sources.contains("tokenizer-compat/tokenizer.json") ||
            !sources.contains("tokenizer-compat/chat_template.jinja"))
            throw std::invalid_argument("unsupported mixed text plan");
        const auto& a=plan.at("allocation");
        if (a.contains("input_cache_bytes")) {
            const auto& bytes=a.at("input_cache_bytes");
            if (!bytes.is_number_unsigned() || !bytes.get<uint64_t>() ||
                bytes.get<uint64_t>()>UINT64_MAX-((1u<<20)-1))
                throw std::invalid_argument("invalid mixed allocation for input cache");
            profile.input_cache_bytes=bytes.get<uint64_t>();
        }
        const auto& chunk=a.at("chunk");
        const auto& slots=a.at("expert_slots");
        if (!chunk.is_number_unsigned() || chunk<1 || chunk>512 || !slots.is_number_unsigned() ||
            slots<8 || slots>10240 || !a.at("slot_bytes").is_number_unsigned() || a.at("slot_bytes")!=Execution::slot_bytes)
            throw std::invalid_argument("invalid mixed allocation");
        profile.chunk=chunk.get<unsigned>();
        profile.slots=slots.get<unsigned>();
        if (a.contains("fixed_per_layer") || a.contains("host_expert_slots")) {
            const auto fixed=a.value("fixed_per_layer",Json{});
            const auto backing=a.value("host_expert_slots",Json{});
            if (!fixed.is_number_unsigned() || fixed>=256 ||
                !backing.is_number_unsigned() || backing>10240 ||
                fixed.get<unsigned>()*40+backing.get<unsigned>()!=10240 ||
                fixed.get<unsigned>()*40+8>profile.slots)
                throw std::invalid_argument("invalid mixed allocation");
            profile.fixed_per_layer=fixed.get<unsigned>();
            profile.host_slots=backing.get<unsigned>();
        }
        if (a.contains("pinned_expert_slots")) {
            const auto& pinned=a.at("pinned_expert_slots");
            if (!pinned.is_number_unsigned() || pinned>profile.host_slots)
                throw std::invalid_argument("invalid mixed allocation for pinned experts");
            profile.pin_slots=pinned.get<unsigned>();
        }
        if (profile.first_route && !profile.fixed_per_layer)
            throw std::invalid_argument("invalid mixed allocation for first-route");
        if (!a.at("host_mib").is_number_unsigned() || a.at("host_mib")!=profile.host_mib() ||
            a.at("device_mib")!=muxrt::CudaFixedPool::resident_mib(profile.resident_bytes())+16+128)
            throw std::invalid_argument("inconsistent mixed memory budget");
    }
    profile.chunk=std::min(profile.context,profile.chunk);
    return profile;
}
} // namespace mixed_moe
