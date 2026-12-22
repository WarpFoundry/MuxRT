// Private single-session diagnostic. Resolve events only after the normal
// completion fence. Measurements overlap and must never be summed as latency.
#include <chrono>
namespace graph {
struct SubmitProbe {
    using Clock=std::chrono::steady_clock;
    struct Pair { cudaEvent_t start{},end{}; };
    std::array<Pair,16> events{};
    const char* file=std::getenv("MUXRT_SUBMIT_LOG");
    bool timing=std::getenv("MUXRT_SUBMIT_EVENTS")!=nullptr;
    size_t captures=0,updates=0,builds=0,launches=0,stops=0;
    Clock::time_point mark;
    double capture=0,update=0,build=0,launch=0,stop=0,read=0;
    ~SubmitProbe() {
        for (auto& p:events) {
            if (p.start) cudaEventDestroy(p.start);
            if (p.end) cudaEventDestroy(p.end);
        }
    }
    void start() { if (timing) mark=Clock::now(); }
    void add(double& total) {
        if (timing) total+=std::chrono::duration<double,std::micro>(Clock::now()-mark).count();
    }
    void begin() {
        require(++captures<=events.size(),"probe command too long");
        if (timing && !events.back().end) for (auto& p:events) {
            check(cudaEventCreate(&p.start));
            check(cudaEventCreate(&p.end));
        }
        start();
    }
    void before() {
        if (timing) check(cudaEventRecord(events.at(launches).start,cudaStreamPerThread));
        start();
    }
    void after() {
        add(launch);
        if (timing) check(cudaEventRecord(events.at(launches).end,cudaStreamPerThread));
        ++launches;
    }
    void finish() {
        if (!captures) return;
        require(file,"expected MUXRT_SUBMIT_LOG");
        double gpu=0,gap=0;
        if (timing) for (size_t i=0;i<launches;++i) {
            float ms;
            check(cudaEventElapsedTime(&ms,events[i].start,events[i].end));
            gpu+=ms*1000.;
            if (i) {
                check(cudaEventElapsedTime(&ms,events[i-1].end,events[i].start));
                gap+=ms*1000.;
            }
        }
        Json row={{"captures",captures},{"updates",updates},{"builds",builds},
                  {"launches",launches},{"stops",stops}};
        if (timing) row["us"]={{"capture",capture},{"update",update},{"build",build},
            {"launch",launch},{"stop",stop},{"read",read},{"gpu",gpu},{"gap",gap}};
        std::ofstream out(file,std::ios::app);
        out<<row.dump()<<std::endl;
        require(bool(out),"probe log write failed");
        captures=updates=builds=launches=stops=0;
        capture=update=build=launch=stop=read=0;
    }
};
static thread_local SubmitProbe probe;
}
