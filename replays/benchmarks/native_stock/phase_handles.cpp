// Time host bookkeeping only. Kernels return pre-existing immutable handles.
#include <muxrt/execution_plan.hpp>
#include <chrono>
#include <iostream>

using muxrt::Json;
using namespace muxrt::execution;
using Value = std::shared_ptr<const uint64_t>;
using Engine = PlanModel<Value>;

static void replay(unsigned groups, unsigned turns) {
    Json states = Json::object(), nodes = Json::array(), spec = Json::array();
    for (unsigned i = 0; i < groups; ++i) {
        auto id = std::to_string(i);
        states[id] = {{"group", i}, {"recovery", "exact"}};
        spec.push_back({{"kind", "scalar"}});
        nodes.push_back({{"id", id}, {"op", "read"}, {"reads", {id}}, {"write", id}});
    }
    for (unsigned i = 0; i < groups; ++i) {
        auto id = std::to_string(i);
        nodes.push_back({{"id", "x"+id}, {"op", "use"}, {"inputs", {id}}});
    }
    auto phase = Json{{"terminal", true}, {"next", {"step"}}, {"nodes", nodes}};
    auto flow = Json{{"entry", "step"}, {"phases", {{"step", phase}}}};
    Json plan = {{"state_spec", {{"groups", spec}}}, {"execution_plan",
                 {{"version", 1}, {"states", states}, {"tasks", {{"run", flow}}}}}};
    uint64_t checksum = 0;
    Engine model(plan, [index=0u](const std::string& op, const std::string&) mutable -> Engine::Kernel {
        if (op == "read")
            return [seed=std::make_shared<const uint64_t>(++index)](const Engine::Frame& f) {
                const auto& prior = f.state(0);
                return prior ? *prior : seed;
            };
        return [](const Engine::Frame& f){ return f.input(0); };
    }, [&](auto&, auto&, auto&, uint64_t, const Value& value) -> Decision {
        checksum += *value;
        return {"step"};
    });
    auto cursor = model.start("run", Json::object());
    for (unsigned i = 0; i < 256; ++i) cursor->step();
    auto start = std::chrono::steady_clock::now();
    for (unsigned i = 0; i < turns; ++i) cursor->step();
    auto elapsed = std::chrono::steady_clock::now() - start;
    if (checksum != uint64_t(groups)*(turns+256)) throw std::logic_error("changed phase output");
    std::cout << groups << ' ' << std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count()/turns << '\n';
}

int main() {
    for (unsigned groups : {1, 64, 256}) replay(groups, 20000);
}
