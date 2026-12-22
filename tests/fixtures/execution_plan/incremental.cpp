// Compare the same bound graph with and without reuse at every yield.
#include <muxrt/execution_plan.hpp>
#include <cassert>

using muxrt::Json;
using muxrt::execution::Decision;
using Engine = muxrt::execution::PlanModel<int>;

static Json plan() {
    return Json::parse(R"({
      "state_spec":{"groups":[{"kind":"recurrent","layers":1,"bytes_per_seq":4,"dtype":"i32","format":"scalar"}]},
      "execution_plan":{"version":1,"states":{"s":{"group":0,"recovery":"exact"}},
        "tasks":{"run":{"entry":"compute","phases":{
          "compute":{"next":["compute","update"],"terminal":true,"nodes":[
            {"id":"a","op":"constant","reuse":"dependencies"},
            {"id":"b","op":"state","reads":["s"],"reuse":"dependencies"},
            {"id":"c","op":"pair","inputs":["a","b"],"reuse":"dependencies"},
            {"id":"d","op":"pair","inputs":["c","c"]},
            {"id":"e","op":"pair","inputs":["d","a"]},
            {"id":"f","op":"emit","inputs":["e"]}]},
          "update":{"next":["compute"],"terminal":false,"nodes":[
            {"id":"x","op":"advance","reads":["s"],"write":"s"}]}
        }}}
      }
    })");
}

struct Run {
    std::map<std::string, int> calls;
    std::vector<int> outputs;
    bool reject = false;
    Engine engine;
    Run(bool reuse, bool deny_state = false) : engine(plan(),
        [this](std::string op, const std::string&) -> Engine::Kernel {
            return [this, op](const Engine::Frame& f) {
                ++calls[op];
                if (op == "constant") return f.request.at("base").get<int>();
                if (op == "state") return f.state(0).value_or(0);
                if (op == "advance") return f.state(0).value_or(0) + 1;
                if (op == "pair") return f.input(0) + f.input(1);
                return f.input(0) + int(f.position);
            };
        },
        [this](const std::string&, const std::string& phase, const Json& req,
               uint64_t pos, int value) -> Decision {
            if (reject) return {"bad"};
            outputs.push_back(value);
            if (phase == "update") return {"compute"};
            if (pos + 1 == req.at("length")) return {"", value};
            return {pos % 3 == 1 ? "update" : "compute"};
        },
        [=](const std::string& op, const std::string&) {
            return reuse && !(deny_state && op == "state");
        }) {}
};

// Old state stays readable until commit. Only untouched handles should need
// an extra reference in the staged bank, including on a rejected transition.
static void sparse_writes() {
    using V = std::shared_ptr<int>;
    using Model = muxrt::execution::PlanModel<V>;
    Json config = plan();
    auto& ir = config["execution_plan"];
    ir["states"] = Json::object();
    auto group = config["state_spec"]["groups"][0];
    auto& phases = ir["tasks"]["run"]["phases"];
    phases["compute"]["nodes"] = Json::array();
    phases["update"]["nodes"] = Json::array();
    for (int i : {4, 3, 2, 1, 0}) {
        auto key = std::to_string(i);
        config["state_spec"]["groups"][i] = group;
        ir["states"][key] = {{"group", i}, {"recovery", "exact"}};
        Json node = {{"id", key}, {"op", key}, {"write", key}, {"reads", {key}}};
        phases["compute"]["nodes"].push_back(node);
        if (i % 2) phases["update"]["nodes"].push_back(node);
    }
    bool reject = true;
    Model model(config, [](const std::string& op, const std::string&) -> Model::Kernel {
        return [i=std::stoi(op)](const Model::Frame& f) {
            const auto& old = f.state(0);
            if (!f.position) assert(!old);
            else {
                assert(old && old->use_count() == 1);
                assert(**old == i + (f.position == 2 && i % 2 ? 10 : 0));
            }
            return std::make_shared<int>(i + 10 * int(f.position));
        };
    }, [&](auto&, auto&, auto&, uint64_t pos, const V&) -> Decision {
        if (pos == 1 && reject) return {"bad"};
        if (pos == 2) return {"", 1};
        return {pos == 0 ? "update" : "compute"};
    });
    auto cursor = model.start("run", nullptr);
    cursor->step();
    try { cursor->step(); assert(false); } catch (const std::runtime_error&) {}
    reject = false;
    cursor->step();
    assert(cursor->step()["output"] == 1);
}

// A writer stays in its temporary slot through its last consumer.
// A later failure must drop the staged handle even when slots are recycled.
static void last_use_transfer() {
    using V = std::shared_ptr<int>;
    using Model = muxrt::execution::PlanModel<V>;
    Json config = plan();
    auto& phase = config["execution_plan"]["tasks"]["run"]["phases"]["compute"];
    phase["nodes"] = Json::parse(R"([
        {"id":"x","op":"write","reads":["s"],"write":"s"},
        {"id":"y","op":"first","inputs":["x"]},
        {"id":"z","op":"last","inputs":["x","y"]},
        {"id":"out","op":"check","inputs":["z"],"reads":["s"]}
    ])");
    bool reject = true;
    std::weak_ptr<int> staged;
    Model model(config, [&](const std::string& op, const std::string&) -> Model::Kernel {
        return [&, op](const Model::Frame& f) {
            if (op == "write") {
                auto v = std::make_shared<int>(f.state(0) ? **f.state(0)+1 : 1);
                staged = v;
                return v;
            }
            if (op == "check") {
                assert(staged.use_count() == 1);
                assert((f.state(0) ? **f.state(0) : 0) == int(f.position));
                if (reject && f.position == 1) throw std::runtime_error("reject after last use");
                return f.input(0);
            }
            assert(f.input(0).use_count() == 1);
            return std::make_shared<int>(*f.input(0) + (op == "last" ? *f.input(1) : 0));
        };
    }, [](auto&, auto&, auto&, uint64_t pos, const V& v) -> Decision {
        assert(*v == 2*int(pos+1));
        return pos == 2 ? Decision{"", *v} : Decision{"compute"};
    });
    auto cursor = model.start("run", nullptr);
    cursor->step();
    auto first = staged;
    {
        auto snapshot = cursor->checkpoint();
        try { cursor->step(); assert(false); } catch (const std::runtime_error&) {}
        assert(staged.expired() && first.use_count() == 2);
        reject = false;
        cursor->step();
        assert(first.use_count() == 1);
    }
    assert(first.expired());
    assert(cursor->step()["output"] == 6);
}

// The writer binds before the reader. Its two last-use transfers share a
// consumer, and both groups invalidate the same downstream cache entry.
static void cross_phase_reuse() {
    auto config = plan();
    auto& ir = config["execution_plan"];
    ir["states"]["t"] = {{"group",1},{"recovery","exact"}};
    auto group = config["state_spec"]["groups"][0];
    config["state_spec"]["groups"].push_back(group);
    ir["tasks"]["run"]["phases"] = Json::parse(R"({
        "advance":{"next":["compute"],"terminal":false,"nodes":[
            {"id":"x","op":"one","write":"s"},
            {"id":"y","op":"two","write":"t"},
            {"id":"z","op":"add","inputs":["x","y"]}]},
        "compute":{"next":["compute","advance"],"terminal":true,"nodes":[
            {"id":"a","op":"read","reads":["s"],"reuse":"dependencies"},
            {"id":"b","op":"read","reads":["t"],"reuse":"dependencies"},
            {"id":"c","op":"add","inputs":["a","b"],"reuse":"dependencies"}]}
    })");
    int reads = 0, sums = 0;
    Engine model(config, [&](const std::string& op, const std::string&) -> Engine::Kernel {
        if (op == "one") return [](auto&) { return 1; };
        if (op == "two") return [](auto&) { return 2; };
        if (op == "read") return [&](const Engine::Frame& f) {
            ++reads;
            return f.state(0).value_or(0);
        };
        return [&](const Engine::Frame& f) {
            ++sums;
            return f.input(0) + f.input(1);
        };
    }, [](auto&, auto&, auto&, uint64_t pos, int result) -> Decision {
        assert(result == (pos < 2 ? 0 : 3));
        if (pos == 4) return {"", result};
        return {pos == 1 ? "advance" : "compute"};
    }, [](auto&, auto&) { return true; });
    auto cursor = model.start("run", nullptr);
    for (int i = 0; i < 4; ++i) cursor->step();
    assert(cursor->step().at("output") == 3);
    assert(reads == 4 && sums == 3);
}

int main() {
    cross_phase_reuse();
    sparse_writes();
    last_use_transfer();
    for (int length : {1, 2, 7, 8, 64, 257}) {
        Json input = {{"base", 3}, {"length", length}};
        Run full(false), cached(true), partial(true, true);
        auto a = full.engine.start("run", input);
        auto b = cached.engine.start("run", input);
        auto c = partial.engine.start("run", input);
        assert(b->temporary_slots() == 3);
        for (int i = 0; i < length; ++i) {
            auto ref = a->step();
            assert(b->step() == ref && c->step() == ref);
            int expected = i % 3 == 2 ? i / 3 + 1 : 9 + 2 * (i / 3) + i;
            assert(full.outputs.back() == expected);
        }
        assert(cached.outputs == full.outputs && partial.outputs == full.outputs);
        int steps = length - length / 3;
        int revisions = length / 3 + 1;
        assert(full.calls["constant"] == steps && cached.calls["constant"] == 1);
        assert(cached.calls["state"] == revisions);
        assert(cached.calls["pair"] == steps * 2 + revisions);
        assert(partial.calls["pair"] == steps * 3);
    }
    Run r(true);
    Json input = {{"base", 3}, {"length", 8}};
    auto first = r.engine.start("run", input);
    r.reject = true;
    try { first->step(); assert(false); } catch (const std::runtime_error&) {}
    r.reject = false;
    first->step();
    assert(r.calls["constant"] == 2);
    first->discard_reuse();
    first->step();
    assert(r.calls["constant"] == 3);
    first->step();
    auto second = r.engine.start("run", input);
    assert(second->restore_verified(first->checkpoint(), 3, "compute"));
    first->step();
    second->step();
    assert(r.calls["constant"] == 4);
    assert(r.outputs.back() == 14);

    // Independent varying-width buffers. A seven-node chain needs two slots.
    using V = std::shared_ptr<std::vector<int>>;
    using Tensor = muxrt::execution::PlanModel<V>;
    auto config = plan();
    auto& nodes = config["execution_plan"]["tasks"]["run"]["phases"]["compute"]["nodes"];
    nodes = Json::array({{{"id","0"},{"op","seed"}}});
    for (int i = 1; i <= 6; ++i)
        nodes.push_back({{"id",std::to_string(i)},{"op","inc"},{"inputs",{std::to_string(i-1)}}});
    std::weak_ptr<std::vector<int>> initial;
    Tensor tensors(config, [&](const std::string& op, const std::string&) -> Tensor::Kernel {
        if (op == "seed") return [&](const Tensor::Frame& f) {
            auto v = std::make_shared<std::vector<int>>(f.position + 1, 0);
            initial = v;
            return v;
        };
        return [&](const Tensor::Frame& f) {
            if (f.input(0)->front() > 0) assert(initial.expired());
            auto v = std::make_shared<std::vector<int>>(*f.input(0));
            for (int& x : *v) ++x;
            return v;
        };
    }, [](auto&, auto&, auto&, uint64_t pos, const V& v) -> Decision {
        assert(*v == std::vector<int>(pos + 1, 6));
        return pos == 31 ? Decision{"", 6} : Decision{"compute"};
    });
    auto t = tensors.start("run", nullptr);
    assert(t->temporary_slots() == 2);
    for (int i = 0; i < 32; ++i) t->step();
}
