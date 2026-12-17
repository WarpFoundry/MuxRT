#include "decoder.cuh"
#include <muxrt/view_budget.hpp>

namespace dense {
// Inspection has no CUDA context. Advertise only equivalent optional
// layouts, with the same rounding as the fixed-pool admission budget.
struct Layout {
    std::string id;
    unsigned pair_layers;
    Shape::Tiles tiles;
    bool cache_projections=false;
    bool intermediate=false;
    unsigned prefill_layers=0;
    size_t measured_bytes=0;
    bool calibration_only=false;
    void apply(Shape& s) const {
        if (calibration_only) s.prefill_probe=Shape::chunk;
        s.prefill_layers=prefill_layers;
        s.measured_bytes=measured_bytes;
        s.pair_layers=pair_layers;
        s.tiles=tiles;
        s.cache_projections=cache_projections;
    }
};

static std::vector<Layout> layouts(const Shape& shape,const Json& plugin) {
    using Tiles=Shape::Tiles;
    if (!shape.full_window()) return {};
    if (shape.projection_bytes) {
        std::vector<Layout> views;
        // Use a full chunk for the synthetic probe. The host times each
        // candidate on the supplied workload before it may be deployed.
        const bool automatic=automatic_storage(plugin) && !plugin.contains("bf16_prefill_cache");
        if (automatic || plugin.value("bf16_prefill_cache",false)) {
            const unsigned probe=automatic ? Shape::chunk : shape.prefill_probe;
            const std::string prefix=probe ?
                "prefill-measured-"+std::to_string(probe)+"-" : "prefill-attention-";
            const size_t mib=1u<<20;
            const size_t limit=automatic ? SIZE_MAX : size_t(plugin.value("bf16_prefill_max_mib",0u))*mib;
            auto tier=shape;
            for (unsigned depth=1;depth<=shape.layers;++depth) {
                tier.prefill_layers=depth;
                if (limit && tier.prefill_bytes()>limit) break;
                views.push_back({prefix+std::to_string(depth),0,Tiles::none,
                                 false,depth<shape.layers,depth,0,automatic});
            }
            if (limit>tier.prefill_bytes()) {
                const size_t unit=shape.hidden*sizeof(uint16_t);
                auto grants=muxrt::cuda::extra_view_grants({
                    {unit*(shape.q_size()+2*shape.kv_size()),shape.layers},
                    {unit*shape.q_size(),shape.layers},
                    {unit*2*shape.inner,shape.layers},
                    {unit*shape.inner,shape.layers}
                },tier.prefill_bytes(),limit);
                for (auto bytes:grants)
                    views.push_back({prefix+std::to_string(bytes/mib)+"mib",0,Tiles::none,
                                     false,true,0,bytes,automatic});
            }
        }
        return views;
    }
    if (shape.fp4) {
#ifdef MUXRT_DENSE_FP4_TILES
        // Output and down together cost less than the gate/up view.
        return {{"fp4-qkv",0,Tiles::qkv},{"fp4-qkv-striped",0,Tiles::striped},
                {"fp4-qkv-gate",0,Tiles::gate},
                {"fp4-all",0,Tiles::all}};
#else
        return {};
#endif
    }
    if (plugin.contains("bf16_pair_layers")) {
        require(!plugin.contains("bf16_gate_cache_layers"),
                "cannot combine pinned and automatic BF16 cache settings");
        return {};
    }
    if (shape.row_cache()) {
        // Preserve the full layout's priority. Smaller row caches only
        // spend spare capacity after all regular offers have been tried.
        std::vector<Layout> rows;
        const unsigned first=shape.full_reduction ? (shape.layers+1)/2 : shape.layers;
        for (unsigned depth=first; depth<=shape.layers; ++depth)
            rows.push_back({"row-cache-"+std::to_string(depth),depth,Tiles::none,
                            false,depth<shape.layers});
        return rows;
    }
    // Only gate-cache profiles can vary the gate depth independently.
    // Custom profiles specify the complete list of preferred depths.
    std::vector<Layout> result;
    auto add=[&](unsigned layers) {
        require(result.empty() || layers>result.back().pair_layers,
                "expected increasing bf16_gate_cache_layers");
        result.push_back({"gate-cache-"+std::to_string(layers),layers,Tiles::none});
    };
    if (plugin.contains("bf16_gate_cache_layers")) {
        const auto& depths=plugin.at("bf16_gate_cache_layers");
        require(depths.is_array() && !depths.empty() && depths.size()<=shape.layers,
                "expected nonempty bf16_gate_cache_layers array within model depth");
        for (const auto& depth:depths) add(dimension(depth,shape.layers));
    } else if (shape.full_reduction) {
        // Offer exact rounded grants between the regular half/full tiers.
        // No interpolation of allocator costs or IDs in the host.
        for (unsigned depth=1; depth<=shape.layers; ++depth) {
            add(depth);
            result.back().intermediate=depth!=shape.layers/2 && depth!=shape.layers;
        }
    } else {
        add(shape.layers/2);
        add(shape.layers);
    }
    if (shape.full_reduction && result.back().pair_layers==shape.layers)
        result.push_back({"projection-cache-"+std::to_string(shape.layers),
                          shape.layers,Tiles::none,true});
    return result;
}

// Each storage profile owns an independent ladder of incremental costs.
static void offer_layouts(Checkpoint& cp,const Json& plugin,Json& target) {
    for (auto layout:layouts(cp.shape,plugin)) {
        auto base=target.at("resident_mib").at("$device").get<uint64_t>();
        layout.apply(cp.shape);
        auto cached=cp.describe(muxrt::CudaFixedPool::resident_mib);
        auto total=cached.at("target").at("resident_mib").at("$device").get<uint64_t>();
        Json offer={{"id",layout.id},{"extra_mib",total-base},{"requires",{"sm_120"}}};
        if (layout.intermediate) offer["intermediate"]=true;
        if (layout.calibration_only) offer["calibration_only"]=true;
        target["worker_options"]["muxrt_resident_layouts"].push_back(std::move(offer));
    }
}

static void describe_generation(const Shape& shape, Json& target) {
    target["state_spec"]=kv_layout(shape);
    target["execution_plan"]=muxrt::llm::GenerationPlan::program(true);
}

static Json inspect(const fs::path& root,const Json& plugin) {
    Checkpoint cp(root,plugin);
    auto result=cp.describe(muxrt::CudaFixedPool::resident_mib);
    // Keep the usual cache ladder on the resident profile. The smaller
    // profile competes at placement time, before optional cache grants.
    if (automatic_storage(plugin) && cp.shape.full_reduction && cp.shape.row_cache()) {
        auto compact=plugin;
        compact["bf16_single_copy"]=true;
        Checkpoint single(root,compact);
        auto alternative=single.describe(muxrt::CudaFixedPool::resident_mib).at("target");
        auto& target=result["target"];
        if (alternative.at("resident_mib").at("$device")<target.at("resident_mib").at("$device")) {
            target["profile"]="resident";
            target["worker_options"]["muxrt_smaller_profile"]="single-copy";
            alternative["profile"]="single-copy";
            alternative["requires"]={"sm_120"};
            describe_generation(single.shape,alternative);
            offer_layouts(single,plugin,alternative);
            result["alternative_targets"].push_back(std::move(alternative));
        }
    }
    describe_generation(cp.shape,result["target"]);
    offer_layouts(cp,plugin,result["target"]);
    return result;
}

static void select_layout(Shape& shape,const Json& plugin,const Json& options) {
    if (!options.contains("muxrt_resident_layout")) return;
    for(auto layout:layouts(shape,plugin)) {
        if (options.at("muxrt_resident_layout")==layout.id) {
            layout.apply(shape);
            return;
        }
    }
    throw std::runtime_error("unknown resident layout");
}
} // namespace dense

int main(int argc, char** argv) try {
    using namespace dense;
    // Available on GPU-free release builders. Runtime compatibility is
    // still checked against the driver, libraries and checkpoint at import.
    if (argc == 2 && std::string(argv[1]) == "--build-capabilities") {
        Json capabilities={{"bf16_gemm",false},{"nvfp4",false},{"sm120_tiles",false}};
#ifdef MUXRT_DENSE_CUBLAS
        capabilities["bf16_gemm"]=true;
#endif
#ifdef MUXRT_DENSE_NVFP4
        capabilities["nvfp4"]=true;
#endif
#ifdef MUXRT_DENSE_FP4_TILES
        capabilities["sm120_tiles"]=true;
#endif
        std::cout<<capabilities<<'\n';
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--check-libraries") {
        Json libraries={{"bf16_gemm",false},{"bf16_full_reduction",false},{"nvfp4_gemm",false}};
#ifdef MUXRT_DENSE_CUBLAS
        libraries["bf16_gemm"]=muxrt::cuda::Bf16Gemm::available();
        libraries["bf16_full_reduction"]=muxrt::cuda::Bf16Gemm::supports_full_reduction();
#endif
#ifdef MUXRT_DENSE_NVFP4
        libraries["nvfp4_gemm"]=muxrt::cuda::nvfp4::Gemm::available();
#endif
        std::cout<<libraries<<'\n';
        return 0;
    }
    if (argc == 4 && std::string(argv[1]) == "--inspect") {
        std::cout << inspect(argv[2],read_json(argv[3])) << '\n';
        return 0;
    }
    require(argc == 1, "expected --inspect CHECKPOINT DESCRIPTOR");
    muxrt::CudaFixedPool pool;
    return muxrt::serve_model([&](const fs::path& root, const Json& plan) {
        const auto descriptor=read_json(root/"plugin.json");
        auto plugin=descriptor;
        const auto& options=plan.at("options");
        if (automatic_storage(plugin) && plan.value("profile","")=="single-copy")
            plugin["bf16_single_copy"]=true;
        Checkpoint cp(root,plugin);
        require(options.value("paged_kv_dtype","FP32")==std::string(cp.shape.paged_bf16?"BF16":"FP32") &&
                options.value("paged_kv_bytes",size_t(0))==(cp.shape.paged_bf16?cp.shape.kv_bytes():0),
                "paged KV layout differs from package");
        require(options.value("paged_accumulation","")==std::string(
                cp.shape.paged_bf16 && !cp.shape.w8 && !cp.shape.fp4 ? "FP32" : ""),
                "paged accumulation differs from package");
        require(options.value("paged_activation_dtype","FP32")==std::string(
                cp.shape.bf16_activations ? "BF16" : "FP32"),
                "paged activation dtype differs from package");
        require(options.value("paged_logits_dtype","FP32")==std::string(
                cp.shape.bf16_logits ? "BF16" : "FP32"),
                "paged logits dtype differs from package");
        require(cp.shape.full_reduction==options.contains("bf16_reduction") &&
                (!cp.shape.full_reduction || options.at("bf16_reduction")=="full"),
                "BF16 reduction policy differs from package");
        require(options.value("bf16_projection_bytes",size_t(0))==cp.shape.projection_bytes,
                "BF16 projection layout differs from package");
        require(options.value("bf16_vocab_bytes",size_t(0))==cp.shape.compact_bytes,
                "BF16 vocabulary layout differs from package");
        const auto norm=cp.shape.post_norm();
        require((norm!=nullptr)==options.contains("bf16_post_norm") &&
                (!norm || options.at("bf16_post_norm")==norm),
                "BF16 post normalization differs from package");
        select_layout(cp.shape,descriptor,options);
        std::unique_ptr<muxrt::cuda::SwappableArena> arena;
        const auto scope=options.value("kv_swap_scope",std::string("instance"));
        require(scope=="instance" || (scope=="session" && options.contains("kv_swap_mib")),
                "invalid KV swap scope");
        if (options.contains("kv_swap_mib")) {
            const auto& swap=options.at("kv_swap_mib");
            require(!plan.contains("fixed_memory") && swap.is_number_unsigned(),
                    "KV swap requires an elastic plan");
            const auto domain=plan.at("compute").at(0).get<std::string>();
            const auto& resident=plan.at("resident_mib");
            const auto grant=resident.at(domain).get<uint64_t>();
            const auto bytes=cp.shape.kv_bytes();
            const auto host=swap.get<uint64_t>();
            require(host && host<=bytes/(1<<20) && resident.at("cpu:0").get<uint64_t>()>=384+host &&
                    grant>bytes/(1<<20), "missing CPU or GPU reservation for KV swap");
            // Keep weights and workspace permanently backed, outside the elastic arena.
            pool.prepare({{"domain",domain},{"peak_mib",grant-bytes/(1<<20)},{"outside_pool_mib",192}});
            if (scope=="session") {
                require(cp.shape.context % Shape::page == 0, "session KV requires page-aligned context");
                arena=std::make_unique<muxrt::cuda::SwappableArena>(
                    domain,bytes,host,cp.shape.sessions,cp.shape.cache_bytes()/cp.shape.sessions);
            } else {
                arena=std::make_unique<muxrt::cuda::SwappableArena>(domain,bytes,host);
            }
        }
        return std::make_unique<Decoder>(pool,cp,plan,true,std::move(arena));
    }, &pool);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
