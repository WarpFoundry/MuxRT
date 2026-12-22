// Count host allocations for a private tensor history. Link with -Wl,--wrap=_Znwm.
#include <muxrt/tensor_pages.hpp>
#include <muxrt/step_program.hpp>
#include <chrono>
#include <iostream>
using namespace muxrt::execution;
using muxrt::Json;

static size_t calls, requested, largest;
extern "C" void* __real__Znwm(size_t);
extern "C" void* __wrap__Znwm(size_t bytes) {
    ++calls;
    requested+=bytes;
    largest=std::max(largest,bytes);
    return __real__Znwm(bytes);
}

static void window_probe(BufferArena& arena) {
    for (bool ring : {false,true}) {
        auto layout=std::make_shared<RowLayout>();
        layout->capacity=131072;
        layout->width=16;
        layout->window=129;
        layout->ring_block=ring ? 1 : 0;
        layout->map=[](void* dir,uint32_t id,const void* ptr,uint32_t,uint64_t) {
            static_cast<const void**>(dir)[id]=ptr;
        };
        auto allocate=[&](uint64_t bytes){return arena.allocate(bytes,[]{});};
        PagedRow::Handle current;
        for (unsigned end : {1024u,16384u,131072u}) {
            auto begin=current ? current->size() : 0;
            calls=requested=largest=0;
            for (unsigned pos=begin;pos<end;++pos) {
                auto next=PagedRow::stage(layout,current.get(),arena,pos,4,1,allocate);
                *static_cast<unsigned*>(next->writable())=pos;
                next->commit();
                current=std::move(next);
            }
            auto count=calls, bytes=requested, peak=largest;
            auto dir=static_cast<const unsigned* const*>(current->directory());
            for (auto i=current->first_page()*layout->width;i<end;++i)
                if (current->page(i/16)!=dir[i/16] || dir[i/16][i%16]!=i)
                    throw std::logic_error("window changed");
            std::cout<<Json{{"ring",ring},{"begin",begin},{"end",end},{"new_calls",count},
                {"requested_bytes",bytes},{"largest_request_bytes",peak},
                {"arena_live_bytes",arena.stats().live}}.dump()<<'\n';
        }
        current.reset();
        if (arena.stats().live) throw std::logic_error("leaked history");
    }
}

int main(int argc, char** argv) {
    using Clock=std::chrono::steady_clock;
    const Json plan={{"session_mib",{{"host",1}}}};
    auto pool=std::make_shared<muxrt::HostFixedArena>();
    pool->prepare({{"domain","host"},{"peak_mib",1},{"outside_pool_mib",0}});
    BufferArena arena(SessionMemory(plan,"host",pool,1<<20));
    if (argc==2 && std::string(argv[1])=="--window") {
        window_probe(arena);
        return 0;
    }
    bool direct=argc==2 && std::string(argv[1])=="--contiguous";
    if (argc!=1 && !direct) return 2;
    for (unsigned capacity : {640u, 131072u}) {
        auto layout=std::make_shared<RowLayout>();
        layout->capacity=capacity;
        layout->width=16;
        layout->map=[](void*,uint32_t,const void*,uint32_t,uint64_t){};
        if (direct) {
            layout->contiguous=true;
            layout->map_split=[](auto...){throw std::logic_error("unexpected directory");};
        }
        auto allocate=[&](uint64_t n){return arena.allocate(n,[]{});};
        for (unsigned rows : {1u,512u}) {
            auto run=[&]{
                PagedRow::Handle head;
                for (unsigned i=0;i<rows;++i) {
                    auto next=PagedRow::stage(layout,head.get(),arena,i,4,1,allocate);
                    *static_cast<unsigned*>(next->writable())=i;
                    next->commit();
                    head=std::move(next);
                }
                for (unsigned i=0;i<rows;++i)
                    if (static_cast<const unsigned*>(head->page(i/16))[i%16]!=i)
                        throw std::logic_error("history changed");
            };
            run();
            unsigned iterations=rows==1 ? 2000 : 100;
            calls=requested=0;
            auto start=Clock::now();
            for (unsigned i=0;i<iterations;++i) run();
            double ns=std::chrono::duration<double,std::nano>(Clock::now()-start).count();
            auto count=calls, bytes=requested;
            if (arena.stats().live) throw std::logic_error("leaked history");
            std::cout<<Json{{"contiguous",direct},{"capacity",capacity},{"rows",rows},{"iterations",iterations},
                {"new_calls",count},{"requested_bytes",bytes},{"ns_per_history",ns/iterations}}.dump()<<'\n';
        }
    }
}
