// Count host allocations for a private tensor history. Link with -Wl,--wrap=_Znwm.
#include <muxrt/tensor_pages.hpp>
#include <muxrt/step_program.hpp>
#include <chrono>
#include <iostream>
using namespace muxrt::execution;
using muxrt::Json;

static size_t calls, requested;
extern "C" void* __real__Znwm(size_t);
extern "C" void* __wrap__Znwm(size_t bytes) {
    ++calls;
    requested+=bytes;
    return __real__Znwm(bytes);
}

int main() {
    using Clock=std::chrono::steady_clock;
    const Json plan={{"session_mib",{{"host",1}}}};
    auto pool=std::make_shared<muxrt::HostFixedArena>();
    pool->prepare({{"domain","host"},{"peak_mib",1},{"outside_pool_mib",0}});
    BufferArena arena(SessionMemory(plan,"host",pool,1<<20));
    for (unsigned capacity : {640u, 131072u}) {
        auto layout=std::make_shared<RowLayout>();
        layout->capacity=capacity;
        layout->width=16;
        layout->map=[](void*,uint32_t,const void*,uint32_t,uint64_t){};
        auto allocate=[&](uint64_t n){return arena.allocate(n,[]{});};
        for (unsigned rows : {1u,512u}) {
            auto run=[&]{
                std::shared_ptr<PagedRow> head;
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
            std::cout<<Json{{"capacity",capacity},{"rows",rows},{"iterations",iterations},
                {"new_calls",count},{"requested_bytes",bytes},{"ns_per_history",ns/iterations}}.dump()<<'\n';
        }
    }
}
