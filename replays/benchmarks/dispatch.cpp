// Linux host-only dispatch probe. Link with -Wl,--wrap=_Znwm to count scalar new.
#include <muxrt/tensor_batch.hpp>
#include <muxrt/step_program.hpp>
#include <iostream>

using namespace muxrt::execution;
using muxrt::Json;
using Clock = std::chrono::steady_clock;

static size_t allocations;
extern "C" void* __real__Znwm(size_t);
extern "C" void* __wrap__Znwm(size_t bytes) {
    ++allocations;
    return __real__Znwm(bytes);
}

static void increment(const TensorModel::Frame& f, void* out) {
    auto value = f.input_count() ? *static_cast<const int*>(f.input(0).data()) : 0;
    *static_cast<int*>(out) = value + 1;
}

int main() {
    constexpr int depth = 256, ticks = 500;
    auto plan = Json::parse(R"({"session_mib":{"host":1},"step_batch":{"run":8},
        "execution_plan":{"version":1,"states":{},"tasks":{"run":{"entry":"loop",
        "phases":{"loop":{"next":["loop"],"terminal":true,"nodes":[]}}}}}})");
    auto& nodes = plan["execution_plan"]["tasks"]["run"]["phases"]["loop"]["nodes"];
    for (int i=0; i<depth; ++i) {
        nodes.push_back({{"id",std::to_string(i)},{"op",std::to_string(i%2)}});
        if (i) nodes.back()["inputs"] = Json::array({std::to_string(i-1)});
    }
    TensorRegistry registry(std::make_shared<TensorProfiles>(1,[](auto&,auto){return Shape{1};}));
    for (int i : {0,1}) {
        auto name = std::to_string(i);
        registry.add(name,"",[](const ShapeContext& c){return TensorSpec(DType::I32,c.domain,{1});},
            {{"host",[](auto&,auto&){return true;},[](auto& f,auto&,void* dst){increment(f,dst);}}});
        registry.bind_scratch(name,"",i);
        registry.add_batch(name,"",{8,[](auto&,auto&){return Shape{};},[](const auto& rows){
            for (const auto& row : rows) increment(row.frame,row.destination);
        }});
    }
    auto pool = std::make_shared<muxrt::HostFixedArena>();
    pool->prepare({{"domain","host"},{"peak_mib",1},{"outside_pool_mib",0}});
    BatchedTensorModel model(plan,registry,[](auto&,auto&,auto&,auto,const Tensor& t)->Decision {
        if (*static_cast<const int*>(t.data()) != depth) throw std::logic_error("incorrect result");
        return {"loop"};
    },{},SessionMemory(plan,"host",pool,512,{256,256}));
    for (int width : {1,4,8}) {
        std::vector<std::unique_ptr<muxrt::Session>> owners;
        std::vector<muxrt::Session*> sessions;
        for (int i=0;i<width;++i) {
            owners.push_back(model.open("run",nullptr));
            sessions.push_back(owners.back().get());
        }
        auto run = [&] {
            for (const auto& result : model.step_batch(sessions))
                if (auto* error = std::get_if<std::string>(&result)) throw std::runtime_error(*error);
        };
        for (int i=0;i<10;++i) run();
        auto start = Clock::now();
        allocations = 0;
        for (int i=0;i<ticks;++i) run();
        auto count = allocations;
        auto elapsed = std::chrono::duration<double,std::micro>(Clock::now()-start).count();
        std::cout << Json{{"width",width},{"nodes",depth},{"ticks",ticks},
            {"new_calls",count},{"us_per_tick",elapsed/ticks}}.dump() << '\n';
    }
}
