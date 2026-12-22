// A one-MiB session fits the committed value and its successor, never a third copy.
#include <muxrt/tensor_planner.hpp>
#include <muxrt/step_program.hpp>
#include <cassert>

using namespace muxrt::execution;
using muxrt::Json;
using Frame = TensorModel::Frame;

int main() {
    auto pool = std::make_shared<muxrt::HostFixedArena>();
    pool->prepare({{"domain","cpu:0"},{"peak_mib",4},{"outside_pool_mib",0}});
    Json plan = Json::parse(R"({
        "session_mib":{"cpu:0":1},
        "state_spec":{"groups":[{"kind":"recurrent","layers":1,"bytes_per_seq":524288,
                                 "dtype":"f32","format":"vector"}]},
        "execution_plan":{"version":1,"states":{"s":{"group":0,"recovery":"exact"}},
        "tasks":{"run":{"entry":"loop","phases":{"loop":{"next":["loop"],"terminal":true,
            "nodes":[{"id":"x","op":"source","reads":["s"]},
                     {"id":"y","op":"next","inputs":["x"],"reads":["s"],"write":"s"}]}}}}}})");
    auto profiles = std::make_shared<TensorProfiles>(4,
        [](const Json& req, uint64_t) -> std::optional<Shape> { return Shape{req.at("width").get<uint64_t>()}; });
    TensorRegistry ops(profiles);
    unsigned initialized = 0, borrowed = 0;
    auto supported = [](auto&,auto&) { return true; };
    ops.add("source","",[](const ShapeContext& c) {
        return TensorSpec(DType::F32,c.domain,{c.request.at("width").get<uint64_t>()});
    }, {{"init",supported,[&](const Frame& f,const TensorSpec&,void* out) {
        assert(!f.state(0));
        ++initialized;
        *static_cast<float*>(out) = f.request.at("seed").get<float>();
    }}});
    ops.bind_state_input("source","",[&](const Frame&,const TensorSpec&) { ++borrowed; });
    try { ops.bind_state_input("source",""); assert(false); }
    catch (const std::invalid_argument&) {}
    bool fail = true;
    ops.add("next","",[](const ShapeContext& c) { return c.input(0); },
        {{"update",supported,[&](const Frame& f,const TensorSpec&,void* out) {
            auto input = static_cast<const float*>(f.input(0).data());
            assert(input != out && *input == f.request.at("seed").get<float>() + f.position);
            if (f.position) assert(input == f.state(0).value().data());
            *static_cast<float*>(out) = *input + 1;
            if (f.position && fail) {
                fail = false;
                throw std::runtime_error("retry");
            }
        }}});
    auto finish = [](auto&,auto&,auto&,uint64_t pos,const Tensor& t) -> Decision {
        if (pos == 2) return {"",*static_cast<const float*>(t.data())};
        return {"loop"};
    };
    TensorModel model(plan,ops,finish,{},SessionMemory(plan,"cpu:0",pool,1<<20));
    Json request = {{"seed",3},{"width",131072}};
    auto a = model.start("run",request);
    auto b = model.start("run",{{"seed",40},{"width",131072}});
    a->step();
    b->step();
    {
        auto snapshot = a->checkpoint();
        auto wrong = model.start("run",{{"seed",3},{"width",1}});
        assert(wrong->restore_verified(snapshot,1,"loop"));
        try { wrong->step(); assert(false); }
        catch (const std::invalid_argument&) {}
        wrong.reset();
        auto restored = model.start("run",request);
        assert(restored->restore_verified(snapshot,1,"loop"));
        try { a->step(); assert(false); }
        catch (const std::runtime_error& e) { assert(std::string(e.what()) == "retry"); }
        a->step();
        b->step();
        restored->step();
        assert(restored->step().at("output") == 6);
    }
    assert(a->step().at("output") == 6);
    assert(b->step().at("output") == 43);
    assert(initialized == 2 && borrowed == 7 && profiles->stats.hits >= 5);
    // Use two fixed slots for the staged and committed values, plus a
    // separate temporary for the first turn. A failed launch must retry
    // without publishing or leaking its pending slot.
    pool = std::make_shared<muxrt::HostFixedArena>();
    pool->prepare({{"domain","cpu:0"},{"peak_mib",1},{"outside_pool_mib",0}});
    a.reset();
    b.reset();
    fail = true;
    try { ops.bind_recurrent_pair("source","",0); assert(false); }
    catch (const std::invalid_argument&) {}
    ops.bind_recurrent_pair("next","",0);
    try { ops.bind_state_input("next",""); assert(false); }
    catch (const std::invalid_argument&) {}
    TensorModel fixed(plan,ops,finish,{},SessionMemory(plan,"cpu:0",pool,1<<20,{262144,262144}));
    auto cursor = fixed.start("run",{{"seed",6},{"width",65536}});
    cursor->step();
    try { cursor->step(); assert(false); }
    catch (const std::runtime_error& e) { assert(std::string(e.what()) == "retry"); }
    cursor->step();
    assert(cursor->step().at("output") == 9);
}
