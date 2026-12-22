// Isolate cached TensorOp::prepare on the CPU, without GPU launches or SDK transport.
// Each line reports the number of committed states and nanoseconds per cache hit.
#include <muxrt/tensor_planner.hpp>
#include <muxrt/step_program.hpp>
#include <chrono>
#include <iostream>
using namespace muxrt::execution;
using muxrt::Json;
struct Node {
    TensorOp run;
    std::optional<size_t> write, cache;
    std::vector<size_t> inputs, reads;
    detail::ReleaseRange release;
    size_t output=0;
};
struct Stage {
    detail::Releases<detail::ReleaseState> releases;
    std::vector<Node> nodes{1};
    size_t slots=1;
    mutable TensorOp::PhasePlans plans;

    Stage() {
        auto& op=nodes[0].run;
        op.profiles=std::make_shared<TensorProfiles>(4,[](auto&,auto){return Shape{1};});
        op.infer=[](auto& ctx){return TensorSpec(DType::BF16,ctx.domain,{1,256});};
        op.variants.push_back({"v",[](auto&,auto&){return true;},{}});
    }
};
int main(int argc, char** argv) {
    bool reverse = argc == 2 && std::string(argv[1]) == "--reverse";
    if (argc != 1 && !reverse) return 3;
    auto pool=std::make_shared<muxrt::HostFixedArena>();
    pool->prepare({{"domain","cpu:0"},{"peak_mib",4},{"outside_pool_mib",0}});
    Json plan={{"session_mib",{{"cpu:0",1}}}};
    BufferArena arena(SessionMemory(plan,"cpu:0",pool,1<<20));
    // A repeated lease fits with a transient output. A distinct second lease
    // leaves no space, even on a cache hit with identical tensor descriptors.
    {
        Stage stage;
        TensorSpec spec(DType::BF16,"cpu:0",{1,262144});
        Tensor a(spec,arena.allocate(spec.bytes(),[]{}));
        std::vector<std::optional<Tensor>> bank{a,{},a};
        TensorOp::prepare(stage,{},1,bank,{},arena);
        // A disposable cached lease also fills the arena. Its bytes do not
        // belong to the committed bank and must not cause a false rejection.
        std::vector<std::optional<Tensor>> cache{Tensor(spec,arena.allocate(spec.bytes(),[]{}))};
        TensorOp::prepare(stage,{},1,bank,cache,arena);
        bank.back()=std::move(cache.back());
        cache.clear();
        try { TensorOp::prepare(stage,{},1,bank,{},arena); return 2; }
        catch(const std::length_error&) {}
    }
    // Equivalent layouts on different buffers must hit. Missing slots, strides
    // and dtype changes must miss, including after eviction of the oldest key.
    {
        Stage stage;
        auto& stats=stage.nodes[0].run.profiles->stats;
        auto tensor=[&](DType type, Shape strides) {
            return Tensor(TensorSpec(type,"cpu:0",{2,2},strides),arena.allocate(512,[]{}));
        };
        std::vector<std::optional<Tensor>> bank(2);
        auto run=[&]{TensorOp::prepare(stage,{},1,bank,{},arena);};
        bank[1]=tensor(DType::BF16,{2,1});
        run();
        bank[1]=tensor(DType::BF16,{2,1});
        run();
        bank[1]=tensor(DType::BF16,{1,2});
        run();
        bank[1]=tensor(DType::F16,{1,2});
        run();
        std::swap(bank[0],bank[1]);
        run();
        bank.clear();
        run();
        bank.resize(2);
        bank[1]=tensor(DType::BF16,{2,1});
        run();
        if (stats.hits!=1 || stats.misses!=6 || stats.evictions!=2) return 4;
    }
    for (unsigned n:{0u,1u,61u,129u}) {
        Stage stage;
        std::vector<std::optional<Tensor>> bank;
        for (unsigned i=0;i<n;i++)
            bank.emplace_back(Tensor(TensorSpec(DType::BF16,"cpu:0",{1,256}),arena.allocate(512,[]{})));
        if (reverse) std::reverse(bank.begin(),bank.end());
        Json request;
        auto run=[&]{TensorOp::prepare(stage,request,1,bank,{},arena);};
        run();
        auto begin=std::chrono::steady_clock::now();
        for (int i=0;i<20000;i++) run();
        auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-begin).count();
        if (stage.nodes[0].run.profiles->stats.hits!=20000) return 1;
        std::cout<<n<<" "<<ns/20000.0<<"\n";
    }
}
