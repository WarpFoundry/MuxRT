// Fail both inside a page and while crossing a boundary. The next attempt
// must see exactly the committed prefix, even when the physical row was written.
#include <muxrt/tensor_planner.hpp>
#include <muxrt/step_program.hpp>
#include <cassert>
using namespace muxrt::execution;
using muxrt::Json;

int main() {
    RowLayout layout{5,2,[](void*,uint32_t,const void*,uint32_t,uint64_t){}};
    uint64_t budget=37;
    assert(layout.reserve(4,budget)==3*8+3*sizeof(uint64_t));
    assert(budget==37+layout.growth(0,4,2)+layout.growth(2,4,2)+layout.growth(4,4,1));
    for (auto row:{UINT64_MAX,UINT64_MAX/4,uint64_t(4)}) {
        uint64_t full=UINT64_MAX-1;
        try { layout.reserve(row,full); assert(false); }
        catch (const std::length_error&) { assert(row!=4); }
        catch (const std::overflow_error&) { assert(row==4); }
        assert(full==UINT64_MAX-1);
    }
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
    ops.append_rows("emit","",{5,2,[&](void* dir,uint32_t id,const void* data,uint32_t pages,uint64_t){
        assert(pages==1);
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
    // A fixed reservation has one stable base, including after a failed
    // extension. Logical views can only read their own committed pages.
    {
        BufferArena arena(SessionMemory(plan,"cpu:0",pool,256));
        unsigned allocations=0;
        auto allocate=[&](uint64_t bytes){++allocations;return arena.allocate(bytes,[]{});};
        auto pages=std::make_shared<RowLayout>();
        pages->capacity=13;
        pages->width=4;
        pages->contiguous=true;
        pages->map=[](auto...){assert(false);};
        try { pages->growth(0,4,1); assert(false); }
        catch (const std::invalid_argument&) {}
        pages->map_split=[](auto...){assert(false);};
        pages->window=4;
        try { pages->growth(0,4,1); assert(false); }
        catch (const std::invalid_argument&) {}
        pages->window=0;
        uint64_t direct_budget=0;
        assert(pages->directory_bytes()==0);
        assert(pages->reserve(4,direct_budget)==13*4);
        assert(direct_budget==256 && pages->growth(0,4,1)==direct_budget);
        try { pages->reserve(UINT64_MAX/13+1,direct_budget); assert(false); }
        catch (const std::length_error&) {}
        assert(direct_budget==256);
        auto stage=[&](const PagedRow* prev,unsigned n){
            return PagedRow::stage(pages,prev,arena,prev ? prev->size() : 0,4,n,allocate);
        };
        pages->leading_rows=true;
        assert(pages->rows(3,{9,1})==9 && !pages->growth(3,4,9));
        TensorOp::Plan cached;
        cached.record_write(*pages,9);
        cached.validate_position(3);
        try { cached.validate_position(5); assert(false); }
        catch (const std::length_error&) {}
        // A mixed phase must retain the stricter writer's constraint.
        RowLayout split=*pages;
        split.contiguous=false;
        cached.record_write(split,9);
        try { cached.validate_position(3); assert(false); }
        catch (const std::length_error&) {}
        try { split.growth(3,4,9); assert(false); }
        catch (const std::length_error&) {}
        auto initial=stage(nullptr,3);
        initial->commit();
        auto base=static_cast<const unsigned*>(initial->contiguous_data());
        assert(base && !initial->directory() && initial->charge_in(arena)==pages->growth(0,4,4));
        assert(!pages->growth(4,4,8));
        auto abandoned=stage(initial.get(),9);
        auto* idle=abandoned.get();
        auto alias=abandoned;
        assert(!alias.unique());
        abandoned.reset();
        assert(alias.unique());
        try { stage(initial.get(),1); assert(false); }
        catch (const std::logic_error&) {}
        alias.reset();
        auto next=stage(initial.get(),9);
        assert(next.get()==idle && next.unique());
        assert(next->writable()==base+3 && next->page(2)==base+8);
        next->commit();
        auto snapshot=next;
        auto tail=stage(next.get(),1);
        assert(tail.get()!=snapshot.get() && !snapshot.unique());
        next=std::move(tail);
        assert(!tail && snapshot.unique() && snapshot->size()==12);
        tail=std::move(next);
        assert(tail->writable()==base+12 && !tail->directory() && allocations==1);
        tail->commit();
        try { initial->page(1); assert(false); }
        catch (const std::out_of_range&) {}
        assert(tail->charge_in(arena)==initial->charge_in(arena));
    }
    // A six-row initial run spans two pages. The first extension must
    // reconstruct both addresses, including after a partially failed map.
    {
        BufferArena arena(SessionMemory(plan,"cpu:0",pool,1536));
        auto allocate=[&](uint64_t bytes){return arena.allocate(bytes,[]{});};
        unsigned splits=0, extensions=0;
        auto pages=std::make_shared<RowLayout>();
        pages->capacity=20;
        pages->width=4;
        auto fill=[](void* dir,unsigned first,const void* data,unsigned n,uint64_t stride) {
            for (unsigned i=0;i<n;++i)
                static_cast<const void**>(dir)[first+i]=static_cast<const unsigned char*>(data)+stride*i;
        };
        pages->map=[&](auto dir,auto first,auto data,auto n,auto stride) {
            assert(first==4 && n==1);
            ++extensions;
            fill(dir,first,data,n,stride);
        };
        pages->map_split=[&](auto dir,auto prefix,auto first,auto data,auto n,auto stride) {
            assert(first==2 && n==2 && stride==16);
            fill(dir,0,prefix,first,stride);
            if (++splits==1) throw std::runtime_error("split");
            fill(dir,first,data,n,stride);
        };
        auto stage=[&](const PagedRow* prev,unsigned n){
            return PagedRow::stage(pages,prev,arena,prev ? prev->size() : 0,4,n,allocate);
        };
        auto initial=stage(nullptr,6);
        initial->commit();
        auto tail=stage(initial.get(),2);
        // A failed second writer must leave the first reservation intact.
        try { stage(initial.get(),1); assert(false); }
        catch (const std::logic_error&) {}
        assert(tail->valid_advance(2) && !tail->valid_advance(1));
        try { initial->writable(); assert(false); }
        catch (const std::logic_error&) {}
        initial->commit();
        assert(tail->writable());
        tail->commit();
        try { stage(initial.get(),1); assert(false); }
        catch (const std::invalid_argument&) {}
        assert(!initial->directory() && !tail->directory());
        assert(initial->contiguous_data()==tail->contiguous_data());
        assert(static_cast<const unsigned*>(tail->contiguous_data())+6==tail->data());
        assert(splits==0 && extensions==0);
        try { stage(tail.get(),8); assert(false); }
        catch (const std::runtime_error& e) { assert(std::string(e.what())=="split"); }
        assert(arena.stats().live==768 && !tail->directory());
        {
            auto discarded=stage(tail.get(),8);
            assert(discarded->directory());
            try { stage(tail.get(),4); assert(false); }
            catch (const std::logic_error&) {}
            assert(discarded->writable());
        }
        assert(arena.stats().live==768 && !tail->directory());
        auto split=stage(tail.get(),8);
        split->commit();
        auto last=stage(split.get(),1);
        last->commit();
        assert(splits==3 && extensions==1 && !last->contiguous_data());
        auto directory=static_cast<const void* const*>(last->directory());
        for (unsigned i=0;i<5;++i) assert(directory[i]==last->page(i));
        assert(initial->page(0)==initial->contiguous_data() && !initial->directory());
    }
    // Bounded views pin the first readable page. A snapshot may outlive
    // many turns. A failed turn must not advance the release frontier.
    {
        BufferArena arena(SessionMemory(plan,"cpu:0",pool,1536));
        auto allocate=[&](uint64_t n){ return arena.allocate(n,[]{}); };
        auto pages=std::make_shared<RowLayout>();
        pages->capacity=80;
        pages->width=4;
        pages->window=3;
        pages->map=[](void* dir,unsigned first,const void* data,unsigned count,uint64_t stride) {
            for (unsigned i=0;i<count;++i)
                static_cast<const void**>(dir)[first+i]=static_cast<const unsigned char*>(data)+i*stride;
        };
        auto stage=[&](const PagedRow* prev,unsigned n) {
            return PagedRow::stage(pages,prev,arena,prev ? prev->size() : 0,4,n,allocate);
        };
        auto current=stage(nullptr,8);
        *static_cast<unsigned*>(current->writable())=42;
        current->commit();
        auto snapshot=current;
        auto advance=[&] {
            auto next=stage(current.get(),4);
            next->commit();
            current=std::move(next);
        };
        advance();
        assert(current->first_page()==1 && arena.stats().live==1024);
        advance();
        assert(current->first_page()==2 && arena.stats().live==1280);
        assert(*static_cast<const unsigned*>(snapshot->page(0))==42);
        snapshot.reset();
        assert(arena.stats().live==768 && current->charge_in(arena)==768);
        try { current->page(1); assert(false); } catch (const std::out_of_range&) {}
        { auto abandoned=stage(current.get(),4); assert(abandoned->first_page()==3); }
        assert(arena.stats().live==768 && current->size()==16 && current->page(2));
        while (current->size()<80) {
            advance();
            assert(arena.stats().live==768 && current->count()-current->first_page()==2);
            auto dir=static_cast<const void* const*>(current->directory());
            for (auto i=current->first_page();i<current->count();++i) assert(current->page(i)==dir[i]);
        }
        current.reset();
        assert(arena.stats().live==0);
    }
    // Release a snapshot while a new page is pending. Compaction changes
    // host offsets, but the rollback checkpoint and device IDs stay absolute.
    {
        BufferArena arena(SessionMemory(plan,"cpu:0",pool,65536));
        auto pages=std::make_shared<RowLayout>();
        pages->capacity=16384;
        pages->width=4;
        pages->window=5;
        bool fail=false;
        pages->map=[&](void* dir,unsigned first,const void* data,unsigned count,uint64_t) {
            assert(count==1);
            static_cast<const void**>(dir)[first]=data;
            if (fail) throw std::runtime_error("mapping failed");
        };
        PagedRow::Handle current, snapshot;
        auto stage=[&] {
            return PagedRow::stage(pages,current.get(),arena,current ? current->size() : 0,4,4,
                                   [&](auto n){return arena.allocate(n,[]{});});
        };
        for (unsigned id=0;id<pages->count();++id) {
            if (id==12) {
                auto abandoned=stage();
                assert(snapshot->page(0));
                snapshot.reset();
                assert(abandoned->page(id) && current->page(id-1));
            }
            if (id && id%31==0) {
                fail=true;
                auto live=arena.stats().live;
                try { stage(); assert(false); } catch (const std::runtime_error&) {}
                fail=false;
                assert(current->count()==id && current->page(id-1) && arena.stats().live==live);
            }
            auto next=stage();
            *static_cast<unsigned*>(next->writable())=id;
            next->commit();
            current=std::move(next);
            if (!id) snapshot=current;
            auto dir=static_cast<const unsigned* const*>(current->directory());
            for (auto i=current->first_page();i<=id;++i)
                assert(dir[i]==current->page(i) && *dir[i]==i);
            assert(current->host_page_slots()<=32);
        }
        current.reset();
        assert(!arena.stats().live);
    }
    // The ring has exactly the inspected budget. Exercise non-page-sized
    // chunks, tail completion, wrap padding and discarded writes.
    for (unsigned block : {1u,4u,5u,8u,11u,16u}) for (unsigned window : {1u,3u,5u,12u,19u}) {
        auto pages=std::make_shared<RowLayout>();
        pages->capacity=513;
        pages->width=4;
        pages->window=window;
        pages->ring_block=block;
        pages->map=[](void* dir,unsigned first,const void* data,unsigned count,uint64_t stride) {
            for (unsigned i=0;i<count;++i)
                static_cast<const void**>(dir)[first+i]=static_cast<const unsigned char*>(data)+i*stride;
        };
        uint64_t bytes=0;
        pages->reserve(4,bytes);
        assert(bytes==BufferArena::charge(pages->directory_bytes())+256*pages->physical_pages());
        BufferArena arena(SessionMemory(plan,"cpu:0",pool,bytes));
        auto allocate=[&](uint64_t n){return arena.allocate(n,[]{});};
        PagedRow::Handle current, pin;
        bool blocked=false;
        for (unsigned pos=0;pos<pages->capacity;) {
            auto n=std::min(block,pages->capacity-pos);
            if (pos%4) n=std::min(n,4-pos%4);
            else if (pos%12==4) n=std::min(n,3u);
            auto stage=[&] {return PagedRow::stage(pages,current.get(),arena,pos,4,n,allocate);};
            auto verify=[](const PagedRow& view) {
                auto dir=static_cast<const unsigned* const*>(view.directory());
                for (unsigned i=view.first_page()*4;i<view.size();++i) {
                    assert(view.page(i/4)==dir[i/4]);
                    assert(dir[i/4][i%4]==i+1);
                }
            };
            try {
                auto failed=stage();
                std::fill_n(static_cast<unsigned*>(failed->writable()),n,0u);
            } catch (const std::length_error&) {
                assert(pin && !blocked);
                verify(*pin);
                pin.reset();
                blocked=true;
            }
            if (current) verify(*current);
            auto next=stage();
            for (unsigned i=0;i<n;++i) static_cast<unsigned*>(next->writable())[i]=pos+i+1;
            next->commit();
            current=std::move(next);
            verify(*current);
            if (!pos) pin=current;
            pos+=n;
            assert(arena.stats().live==bytes && current->charge_in(arena)==bytes);
        }
        // One directory and ring each for the abandoned first turn and its retry.
        assert(blocked && arena.stats().allocations==4);
        assert(current->host_page_slots()<=3*pages->physical_pages());
        current.reset();
        assert(!arena.stats().live);
    }
    // Widths 2, 3, 2 give five profiles at positions 0..6. Positions
    // 4 and 5 reuse the boundary and interior profiles from 2 and 1.
    {
        auto mixed=plan;
        auto& ir=mixed["execution_plan"];
        auto& nodes=ir["tasks"]["run"]["phases"]["loop"]["nodes"];
        auto keys=std::make_shared<TensorProfiles>(5,[](auto&,auto){return Shape{1};});
        TensorRegistry registry(keys);
        nodes.clear();
        ir["states"]=Json::object();
        mixed["state_spec"]["groups"]=Json::array();
        for (unsigned i=0;i<3;++i) {
            auto id="p"+std::to_string(i);
            mixed["state_spec"]["groups"].push_back({{"kind","recurrent"}});
            ir["states"][id]={{"group",i},{"recovery","replay"}};
            nodes.push_back({{"id",id},{"op",id},{"reads",Json::array({id})},{"write",id}});
            registry.add(id,"",[](const ShapeContext& c){return TensorSpec(DType::I32,c.domain,{1});},
                {{"host",[](auto&,auto&){return true;},[](auto&,auto&,void*){}}});
            registry.append_rows(id,"",{7,i==1 ? 3u : 2u,layout.map});
        }
        TensorModel model(mixed,registry,[](auto&,auto&,auto&,auto,auto&)->Decision{return {"loop"};},
                          {},SessionMemory(mixed,"cpu:0",pool,4096));
        auto cursor=model.start("run",{});
        for (int i=0;i<7;++i) cursor->step();
        assert(keys->stats.misses==5 && keys->stats.hits==2);
    }
    // Interior offsets share one profile, but a block may no longer fit.
    // Reject it before launching even the first unrelated operation.
    {
        auto bounded=plan;
        auto& nodes=bounded["execution_plan"]["tasks"]["run"]["phases"]["loop"]["nodes"];
        nodes.insert(nodes.begin(),Json{{"id","head"},{"op","head"}});
        unsigned n=1, launches=0;
        auto keys=std::make_shared<TensorProfiles>(8,[&](auto&,auto){return Shape{n};});
        TensorRegistry registry(keys);
        registry.add("head","",[](const ShapeContext& c){return TensorSpec(DType::I32,c.domain,{1});},
            {{"host",[](auto&,auto&){return true;},[&](auto&,auto&,void*){++launches;}}});
        registry.add("emit","",[&](const ShapeContext& c){return TensorSpec(DType::I32,c.domain,{n});},
            {{"host",[](auto&,auto&){return true;},[](auto&,auto&,void*){}}});
        registry.append_rows("emit","",{7,4,layout.map,true});
        TensorModel model(bounded,registry,[&](auto&,auto&,auto&,auto,auto&)->Decision {
            return {"loop",nullptr,n,"rows"};
        },{},SessionMemory(bounded,"cpu:0",pool,2048));
        auto train=model.start("run",{});
        train->step();
        n=2;
        train->step();
        auto test=model.start("run",{});
        n=1;
        test->step();
        test->step();
        test->step();
        auto reject=[&] {
            auto before=launches;
            auto live=test->buffer_stats().live;
            n=2;
            try { test->step(); assert(false); } catch (const std::length_error&) {}
            assert(launches==before && test->buffer_stats().live==live);
            n=1;
        };
        reject(); // position 3 crosses the four-row page
        test->step();
        test->step();
        test->step();
        reject(); // position 6 fits the page but exceeds capacity 7
        test->step();
        reject();
        assert(keys->stats.hits>=3);
    }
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

    // The same committed page must survive a boundary and a rejected chunk.
    const void* first=nullptr;
    auto pause=[&](auto&,auto&,const Json& input,uint64_t pos,const Tensor& t)->Decision {
        if (!pos) {
            first=t.history()->page(0);
            return {"loop",nullptr,1,"rows",{{"ready",1}}};
        }
        assert(t.history()->page(0)==first && maps==1);
        assert(input.at("limit")==2 && pos==1);
        return {"",42};
    };
    auto resume=[](const Json& input,uint64_t pos,const Json& chunk) {
        assert(input.at("limit")==1 && pos==1);
        if (chunk!=2) throw std::invalid_argument("limit");
        return Json{{"limit",chunk}};
    };
    maps=0;
    TensorModel interactive(plan,ops,pause,{},SessionMemory(plan,"cpu:0",pool,512),resume);
    auto c=interactive.start("run",{{"limit",1}});
    try { c->append(2); assert(false); } catch (const std::logic_error&) {}
    assert(c->step().at("input_boundary").at("update").at("ready")==1);
    try { c->step(); assert(false); } catch (const std::logic_error&) {}
    try { c->append(3); assert(false); } catch (const std::invalid_argument&) {}
    assert(c->buffer_stats().live==512);
    c->append(2);
    assert(c->step().at("output")==42);

    c.reset();
    unsigned count=3, advance=2;
    TensorRegistry blocks;
    blocks.add("emit","",[&](const ShapeContext& ctx){
        return TensorSpec(DType::I32,ctx.domain,{count,1});
    },{{"fill",[](auto&,auto&){return true;},
        [](const TensorModel::Frame& f,const TensorSpec& spec,void* dst){
            for (unsigned i=0;i<spec.elements();++i)
                static_cast<unsigned*>(dst)[i]=f.position+i+1;
        }}});
    blocks.append_rows("emit","",{7,4,[](void*,uint32_t,const void*,uint32_t,uint64_t){},true});
    auto publish=[&](auto&,auto&,auto&,uint64_t pos,const Tensor& t)->Decision {
        auto* rows=t.history();
        assert(rows->size()==pos+count);
        for (unsigned i=0;i<rows->size();++i)
            assert(static_cast<const unsigned*>(rows->page(i/4))[i%4]==i+1);
        return {"loop",nullptr,advance,"rows"};
    };
    TensorModel chunked(plan,blocks,publish,{},SessionMemory(plan,"cpu:0",pool,768));
    auto cursor=chunked.start("run",{});
    try { cursor->step(); assert(false); } catch (const std::invalid_argument&) {}
    assert(!cursor->buffer_stats().live);
    advance=3;
    cursor->step();
    count=advance=2; // Only one row remains in the first page.
    try { cursor->step(); assert(false); } catch (const std::length_error&) {}
    assert(cursor->buffer_stats().live==512);
    count=advance=1;
    cursor->step();
    count=advance=4; // Last page is partial.
    try { cursor->step(); assert(false); } catch (const std::length_error&) {}
    count=advance=3;
    cursor->step();
    assert(cursor->buffer_stats().live==768);

    cursor.reset();
    // One page already committed. A three-page run must either become
    // visible in full or release its entire reservation on failure.
    unsigned fail_id=99;
    TensorRegistry runs(std::make_shared<TensorProfiles>(8,[&](auto&,auto){return Shape{count};}));
    runs.add("emit","",[&](const ShapeContext& ctx){
        return TensorSpec(DType::I32,ctx.domain,{count,1});
    },{{"fill",[](auto&,auto&){return true;},
        [](const TensorModel::Frame& f,const TensorSpec& spec,void* dst){
            for (unsigned i=0;i<spec.elements();++i)
                static_cast<unsigned*>(dst)[i]=f.position+i+1;
        }}});
    runs.append_rows("emit","",{16,4,[&](void* dir,uint32_t first,const void* ptr,
                                         uint32_t pages,uint64_t stride){
        ++maps;
        assert(stride==16 && ((first==0 && pages==1) || (first==1 && pages==3)));
        for (unsigned i=0;i<pages;++i) {
            static_cast<const void**>(dir)[first+i]=static_cast<const unsigned char*>(ptr)+stride*i;
            if (first+i==fail_id) throw std::runtime_error("rejected page");
        }
    },true});
    for (unsigned budget:{1024,1280}) {
        maps=0;
        TensorModel model(plan,runs,publish,{},SessionMemory(plan,"cpu:0",pool,budget));
        auto session=model.start("run",{});
        count=advance=4;
        session->step();
        count=advance=10;
        if (budget==1024) {
            try { session->step(); assert(false); } catch (const std::length_error&) {}
            assert(maps==1 && session->buffer_stats().live==512);
            continue;
        }
        fail_id=2;
        try { session->step(); assert(false); } catch (const std::runtime_error& e) {
            assert(std::string(e.what())=="rejected page");
        }
        assert(maps==2 && session->buffer_stats().live==512);
        fail_id=99;
        advance=9;
        try { session->step(); assert(false); } catch (const std::invalid_argument&) {}
        assert(maps==3 && session->buffer_stats().live==512);
        advance=10;
        session->step();
        assert(maps==4 && session->buffer_stats().live==1280);
        count=advance=2;
        session->step();
        assert(maps==4 && session->buffer_stats().live==1280);
    }
}
