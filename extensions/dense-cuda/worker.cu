#include "decoder.cuh"

namespace dense {
// Inspection has no CUDA context. Advertise only equivalent optional
// layouts, with the same rounding as the fixed-pool admission budget.
static constexpr unsigned levels[]={18,36};
static std::string layout(unsigned n) {
    return "gate-cache-"+std::to_string(n);
}

static bool automatic(const Shape& shape,const Json& plugin) {
    return !plugin.contains("bf16_pair_layers") && !shape.fp4 && shape.full_window();
}

static Json inspect(const fs::path& root,const Json& plugin) {
    Checkpoint cp(root,plugin);
    auto result=cp.describe(muxrt::CudaFixedPool::resident_mib);
    if (automatic(cp.shape,plugin)) {
        auto& target=result["target"];
        auto base=target.at("resident_mib").at("$device").get<uint64_t>();
        for(unsigned n:levels) {
            cp.shape.pair_layers=n;
            auto cached=cp.describe(muxrt::CudaFixedPool::resident_mib);
            auto total=cached.at("target").at("resident_mib").at("$device").get<uint64_t>();
            target["worker_options"]["muxrt_resident_layouts"].push_back({
                {"id",layout(n)},{"extra_mib",total-base},{"requires",{"sm_120"}}});
        }
    }
    return result;
}

static void select_layout(Shape& shape,const Json& plugin,const Json& options) {
    if (!options.contains("muxrt_resident_layout")) return;
    require(automatic(shape,plugin),"unexpected resident layout for this checkpoint");
    for(unsigned n:levels) {
        if (options.at("muxrt_resident_layout")==layout(n)) {
            shape.pair_layers=n;
            return;
        }
    }
    throw std::runtime_error("unknown resident layout");
}
} // namespace dense

int main(int argc, char** argv) try {
    using namespace dense;
    if (argc == 4 && std::string(argv[1]) == "--inspect") {
        std::cout << inspect(argv[2],read_json(argv[3])) << '\n';
        return 0;
    }
    require(argc == 1, "expected --inspect CHECKPOINT DESCRIPTOR");
    muxrt::CudaFixedPool pool;
    return muxrt::serve_model([&](const fs::path& root, const Json& plan) {
        auto plugin=read_json(root/"plugin.json");
        Checkpoint cp(root,plugin);
        select_layout(cp.shape,plugin,plan.at("options"));
        return std::make_unique<Decoder>(pool,cp,plan);
    }, &pool);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
