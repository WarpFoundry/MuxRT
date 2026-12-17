// Specialize execution_plan v1 once at load. Sequence owns the paged state.
// Its committed length encodes the phase, including across layer yields.
#pragma once
#include <muxrt/model_worker.hpp>

namespace muxrt::llm {
struct GenerationPlan {
    bool budgeted = false;
    Json receipt = nullptr;

    static Json layout(unsigned layers, unsigned page, size_t bytes, std::string dtype,
                       std::string format) {
        Json group = {{"kind","paged_kv"}, {"layers",layers}, {"page_tokens",page},
                      {"bytes_per_token",bytes}, {"bytes_per_seq",0},
                      {"dtype",std::move(dtype)}, {"format",std::move(format)}};
        return {{"groups",Json::array({group})}};
    }

    static Json program(bool automatic) {
        auto phase = [](const char* op, Json edges) -> Json {
            Json node = {{"id","turn"}, {"op",op}, {"inputs",Json::array()},
                         {"reads",{"kv"}}, {"write","kv"}};
            return {{"nodes",Json::array({node})}, {"next",edges}, {"terminal",true}};
        };
        Json phases = {
            {"prefill",phase("paged.prefill.balanced", {"prefill","decode"})},
            {"decode",phase(automatic ? "paged.decode.budgeted" : "paged.decode.single", {"decode"})}
        };
        Json flow = {{"entry","prefill"}, {"phases",phases}};
        return {{"version",1}, {"states",{{"kv",{{"group",0},{"recovery","replay"}}}}},
                {"tasks",{{"generate",flow}}}};
    }

    // Accept only the two graphs lowered by this runner. In particular, never
    // acknowledge an extra op, changed recovery promise or different KV layout.
    static GenerationPlan bind(const Json& plan, const Json& physical) {
        if (!plan.contains("execution_plan")) return {};
        const auto& ir = plan.at("execution_plan");
        const bool automatic = ir == program(true);
        if ((!automatic && ir != program(false)) || plan.at("state_spec") != physical ||
            plan.contains("stage_bindings"))
            throw std::invalid_argument("unsupported paged generation plan or KV layout");
        return {automatic, {{"execution_plan",{{"ir",ir},{"state_spec",physical}}}}};
    }
};
} // namespace muxrt::llm
