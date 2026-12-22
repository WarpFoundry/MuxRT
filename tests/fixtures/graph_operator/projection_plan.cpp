// CPU-only layout and phase checks, independent of CUDA and the model worker.
#include "projection_plan.hpp"
#include <cassert>

using Plan=graph::ProjectionPlan;
using Json=nlohmann::json;
struct Matrix {
    std::array<uint64_t,2> shape;
    uintptr_t weight=16;
};
struct Grid {
    bool eight_outputs(int,int) const { return true; }
};

int main() {
    const std::map<std::string,Matrix> matrices{
        {"a",{{64,32}}},{"b",{{16,4096}}},{"c",{{64,32}}},{"d",{{16,16}}}
    };
    Json g=Json::parse(R"({
       "nodes":[{"op":"linear","args":["x","a"]},{"op":"linear","args":["x","a"]},
                {"op":"linear","args":["x","b"]},{"op":"linear","args":["x","c"]},
                {"op":"embedding","args":["c"]},{"op":"linear","args":["x","d"]},
                {"op":"add","args":["x","d"]}],
       "prefix":{"linear_providers":{
          "a":{"prefill":"cublas","decode":"native","decode_layout":"packed"},
          "b":{"prefill":"cublas","decode":"native","decode_layout":"packed",
               "prefill_storage":"shared","min_rows":32}
       }}
    })");
    auto plan=[&](bool replay=true){return Plan(g,{},matrices,Grid{},1,128,false,replay);};
    auto p=plan();
    assert(p.providers==2 && p.copy_bytes==64*32*2);
    assert(p.shared_bytes==16*4096*2 && p.staging==p.shared_bytes);
    assert(p.weights.at("a").storage==Plan::Storage::Copy && p.weights.at("a").eight);
    assert(p.weights.at("b").min_rows==32 && p.weights.at("b").native_phase=="decode");
    assert(p.weights.at("c").packed && !p.weights.at("c").eight);
    assert(p.describe()["d"]["reason"]=="canonical_reader");
    auto& entries=g["prefix"]["linear_providers"];
    auto reject=[&] {
        try { plan(); } catch (const std::runtime_error&) { return; }
        throw std::runtime_error("accepted invalid projection plan");
    };
    entries["b"]["min_rows"]=129u;
    reject();
    entries["b"]["min_rows"]=32u;
    entries["missing"]=entries.at("a");
    reject();
    entries.erase("missing");
    entries["d"]=entries.at("a");
    reject();
    entries.erase("d");
    entries["b"]={{"prefill","native"},{"decode","cublas"}};
    reject();
    auto inverse=plan(false);
    assert(inverse.weights.at("b").native_phase=="prefill" && !inverse.weights.at("b").packed);
    assert(!inverse.shared_bytes && !inverse.staging);
    entries["b"]="cublas";
    assert(plan(false).weights.at("b").native_phase.empty());
}
