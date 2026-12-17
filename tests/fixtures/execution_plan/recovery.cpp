#include <muxrt/execution_plan.hpp>
#include <cassert>

using muxrt::Json;
using muxrt::execution::Decision;
using Engine = muxrt::execution::PlanModel<int>;

int main(int argc, char** argv) {
    assert(argc == 2);
    Json ir;
    std::ifstream(argv[1]) >> ir;
    ir["tasks"].erase("iterate");
    Json plan = {{"execution_plan", ir}, {"stage_bindings", {{"scan", {{"combine", "sum"}}}}},
                 {"state_spec", {{"groups", Json::array({{{"kind", "recurrent"}}})}}}};
    bool fail = false;
    auto bind = [&](const std::string& op, const std::string&) -> Engine::Kernel {
        if (op == "read") return [](const Engine::Frame& f) {
            assert(f.phase_budget_ms == 2);
            return f.request.at(f.position).get<int>();
        };
        return [&](const Engine::Frame& f) {
            if (fail) throw std::runtime_error("operator failed");
            return f.input(0) + f.state(0).value_or(0);
        };
    };
    bool bad_edge = false;
    auto finish = [&](const std::string&, const std::string&, const Json& input,
                      uint64_t pos, int value) -> Decision {
        if (bad_edge) return {"illegal"};
        if (pos + 1 == input.size()) return {"", value};
        return {"scan"};
    };
    Engine engine(plan, bind, finish);
    auto a = engine.start("sum", {2, 5, 9});
    a->step_with_budget(2);
    for (int error : {0, 1}) {
        fail = error == 0;
        bad_edge = error == 1;
        try {
            a->step_with_budget(2);
            assert(false);
        } catch (const std::runtime_error&) {}
    }
    bad_edge = false;
    a->step_with_budget(2);
    auto checkpoint = a->checkpoint();
    auto b = engine.start("sum", {2, 5, 10});
    assert(!b->restore_verified(checkpoint, 1, "scan"));
    assert(!b->restore_verified(checkpoint, 2, "wrong"));
    assert(b->restore_verified(checkpoint, 2, "scan"));
    assert(!b->restore_verified(checkpoint, 2, "scan"));
    assert(b->step_with_budget(2).at("output") == 17);
    assert(a->step_with_budget(2).at("output") == 16);

    auto& rule = plan["execution_plan"]["states"]["carry"]["recovery"];
    rule = "replay";
    Engine replay(plan, bind, finish);
    auto c = replay.start("sum", {1, 2});
    c->step_with_budget(2);
    assert(!replay.start("sum", {1, 3})->restore_verified(c->checkpoint(), 1, "scan"));

    rule = "truncate";
    try {
        Engine unsafe(plan, bind, finish);
        assert(false);
    } catch (const std::runtime_error&) {}
    // The integer represents a view length for a history of unit values.
    plan["state_spec"]["groups"][0]["kind"] = "paged_kv";
    Engine paged(plan, bind, finish);
    auto d = paged.start("sum", {1, 1, 1});
    d->step_with_budget(2);
    d->step_with_budget(2);
    auto e = paged.start("sum", {1, 4});
    assert(!e->restore_verified(checkpoint, 2, "scan"));
    assert(!e->restore_verified(d->checkpoint(), 1, "scan"));
    assert(e->restore_verified(d->checkpoint(), 1, "scan", [](size_t i, int old, uint64_t n) {
        assert(i == 0 && old == 2 && n == 1);
        return int(n);
    }));
    assert(e->step_with_budget(2).at("output") == 5);

    // A later exact-only group vetoes truncation before the first group is sliced.
    auto& graph = plan["execution_plan"];
    graph["states"]["fixed"] = {{"group", 1}, {"recovery", "exact"}};
    graph["tasks"]["sum"]["phases"]["scan"]["nodes"][0]["write"] = "fixed";
    plan["state_spec"]["groups"].push_back(Json{{"kind", "recurrent"}});
    Engine mixed(plan, bind, finish);
    auto source = mixed.start("sum", {1, 1, 1});
    source->step_with_budget(2);
    source->step_with_budget(2);
    auto target = mixed.start("sum", {1, 1, 2});
    assert(!target->restore_verified(source->checkpoint(), 1, "scan",
        [](size_t, int, uint64_t) -> int { throw std::runtime_error("premature slice"); }));
    assert(target->restore_verified(source->checkpoint(), 2, "scan"));
    assert(target->step_with_budget(2).at("output") == 4);
}
