// Offline control for co-resident graphs. Keep the same native command loop,
// graph loader and fixed allocator for the one- and two-process trials.
#define main graph_worker_main
#include "../../../extensions/graph-cuda/worker.cu"
#undef main

#include <muxrt/serial_models.hpp>

int main() {
    auto pool=std::make_shared<muxrt::CudaFixedPool>();
    graph::GraphFence fence;
    return muxrt::serve_model([&](const auto&,const muxrt::Json& request) {
        const auto& plans=request.at("options").at("children");
        graph::require(plans.is_object() && !plans.empty() && plans.size()<=2,"invalid graph set");
        auto group=std::make_unique<muxrt::SerialModels>();
        for (const auto& [name,plan] : plans.items()) {
            graph::require((name=="a" || name=="b") && plan.at("max_sessions")==1 &&
                           plan.at("compute")==plans.begin().value().at("compute"),"incompatible graph");
            std::filesystem::path entry(plan.at("options").at("entry").get<std::string>());
            group->bind(name,graph::load(pool,entry.parent_path(),plan,"weights.bin",&fence),"forward");
        }
        return group;
    },pool.get(),true,&fence);
}
