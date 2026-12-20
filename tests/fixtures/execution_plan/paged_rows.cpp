// Fail both inside a page and while crossing a boundary. The next attempt
// must see exactly the committed prefix, even when the physical row was written.
#include <muxrt/tensor_planner.hpp>
#include <muxrt/step_program.hpp>
#include <cassert>
using namespace muxrt::execution;
using muxrt::Json;

int main() {
    auto pool=std::make_shared<muxrt::HostFixedArena>();
    pool->prepare({{"domain","cpu:0"},{"peak_mib",1},{"outside_pool_mib",0}});
    auto profiles=std::make_shared<TensorProfiles>(3,[](auto&,auto){return Shape{1};});
    TensorRegistry ops(profiles);
    bool fail_map=false, fail_finish=false;
    unsigned maps=0;
    ops.add("emit","",[](const ShapeContext& c){return TensorSpec(DType::I32,c.domain,{1});},
        {{"host",[](auto&,auto&){return true;},
          [](const TensorModel::Frame& f,const TensorSpec&,void* dst){
              const auto& before=f.state(0);
              assert(bool(before)==bool(f.position));
              if (before) {
                  assert(before->history()->size()==f.position);
                  assert(*static_cast<const unsigned*>(before->data())==f.position);
              }
              *static_cast<unsigned*>(dst)=f.position+1;
          }}});
    ops.append_rows("emit","",{5,2,[&](void* dir,uint32_t id,const void* data){
        ++maps;
        static_cast<const void**>(dir)[id]=data;
        if (fail_map) throw std::runtime_error("map");
    }});
    auto finish=[&](auto&,auto&,auto&,uint64_t pos,const Tensor& t)->Decision {
        auto* rows=t.history();
        assert(rows->size()==pos+1 && rows->count()==1+pos/2);
        auto dir=static_cast<const void* const*>(rows->directory());
        for (unsigned i=0;i<=pos;++i) {
            assert(dir[i/2]==rows->page(i/2));
            assert(static_cast<const unsigned*>(dir[i/2])[i%2]==i+1);
        }
        if (fail_finish) throw std::runtime_error("finish");
        return {"loop"};
    };
    auto plan=Json::parse(R"({"session_mib":{"cpu:0":1},"state_spec":{"groups":[{"kind":"recurrent"}]},
        "execution_plan":{"version":1,"states":{"h":{"group":0,"recovery":"replay"}},"tasks":{
        "run":{"entry":"loop","phases":{"loop":{"next":["loop"],"terminal":true,
        "nodes":[{"id":"x","op":"emit","reads":["h"],"write":"h"}]}}}}}})");
    for (unsigned budget:{1024,768}) {
        TensorModel model(plan,ops,finish,{},SessionMemory(plan,"cpu:0",pool,budget));
        auto c=model.start("run",{});
        auto live=[&]{return dynamic_cast<TensorModel::Cursor&>(*c).buffer_stats().live;};
        auto fail=[&](bool& flag,const char* expected){
            flag=true;
            try { c->step(); assert(false); }
            catch (const std::runtime_error& e) { assert(std::string(e.what())==expected); }
            flag=false;
            assert(live()==512);
        };
        maps=0;
        c->step();
        fail(fail_finish,"finish");
        c->step();
        assert(maps==1);
        fail(fail_map,"map");
        fail(fail_finish,"finish");
        c->step();
        c->step();
        assert(maps==4 && live()==768);
        if (budget==1024) c->step();
        try { c->step(); assert(false); } catch (const std::length_error&) {}
        assert(live()==budget);
    }
}
