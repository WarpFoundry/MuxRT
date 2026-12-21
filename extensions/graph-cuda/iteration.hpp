// Explicit feedback from the sole graph result to the next turn's input.
// State is owned by the executor's per-session transaction, never by a library.
#pragma once
namespace graph {
struct Iteration {
    uint32_t limit=0;
    uint64_t bytes=0;

    explicit Iteration(const Json& graph) {
        if (!graph.contains("max_iterations")) return;
        const auto& bound=graph.at("max_iterations");
        const auto& nodes=graph.at("nodes");
        require(bound.is_number_unsigned() && bound>=2 && bound<=UINT32_MAX &&
                !graph.contains("prefix") && !graph.contains("generation") &&
                nodes.size()>1 && nodes.front().at("op")=="input" &&
                nodes.front().at("shape")==nodes.back().at("shape"),
                "iteration requires matching input and output matrices");
        const auto shape=matrix(nodes.front().at("shape"));
        limit=bound.get<uint32_t>();
        bytes=shape[0]*shape[1]*sizeof(B);
    }

    uint32_t count(const Json& request) const {
        if (!limit) {
            require(!request.contains("iterations"),"iterations require an iterative graph");
            return 1;
        }
        require(request.contains("iterations"),"missing iteration count");
        const auto& n=request.at("iterations");
        require(n.is_number_unsigned() && n>0 && n<=limit,"iteration count outside deployment bounds");
        return n.get<uint32_t>();
    }

    void bind(Json& nodes,TensorRegistry& registry,Json& states,Json& groups,
              std::map<string,uint64_t>& scratch,uint64_t& workspace,bool measure) const {
        if (!limit) return;
        nodes.front()["reads"]={"carry"};
        nodes.back()["write"]="carry";
        scratch.erase(nodes.back().at("id").get<string>());
        states["carry"]={{"group",0},{"recovery","replay"}};
        groups.push_back({{"kind","recurrent"},{"layers",1},{"dtype","bf16"},
                          {"bytes_per_token",0},{"bytes_per_seq",bytes},{"format","bf16-matrix-v1"}});
        // The prior and pending outputs coexist until the turn commits.
        workspace+=2*BufferArena::charge(bytes);
        registry.bind_state_input(nodes.front().at("op").get<string>(),"",
            [measure](const TensorModel::Frame& frame,const TensorSpec& spec) {
                if (measure) frame.record_work({{"node",0},{"rows",spec.shape()[0]},
                    {"columns",spec.shape()[1]},{"storage_bytes",spec.bytes()},{"borrowed_state","carry"}});
            });
    }
};
}
