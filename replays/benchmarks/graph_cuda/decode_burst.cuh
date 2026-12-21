// Benchmark only. One single-session continuation owns all live addresses
// until its final prediction. Never carry an executable to another request.
#include "decode_branches.cuh"
namespace graph {
struct DecodeBurst {
    cudaEvent_t before{}, after{};
    bool capture=false;
    size_t count=0;
    void begin() {
        require(!count,"nested decode probe");
        if (!before) {
            check(cudaEventCreate(&before));
            check(cudaEventCreate(&after));
        }
        capture=std::getenv("MUXRT_PROBE_CAPTURE")!=nullptr;
        branches=BranchProbe{};
        streams.active=!capture && std::getenv("MUXRT_PROBE_STREAMS");
        streams.overlaps=0;
        branches.active=capture && std::getenv("MUXRT_PROBE_BRANCHES");
        if (capture) check(cudaStreamBeginCapture(cudaStreamPerThread,cudaStreamCaptureModeThreadLocal));
        else check(cudaEventRecord(before,cudaStreamPerThread));
    }
    float elapsed() {
        check(cudaEventRecord(after,cudaStreamPerThread));
        check(cudaEventSynchronize(after));
        float ms;
        check(cudaEventElapsedTime(&ms,before,after));
        return ms;
    }
    void finish() {
        if (++count<15) return;
        count=0;
        Json row;
        if (streams.active) {
            require(streams.pending.empty(),"unjoined decode stream");
            row["overlaps"]=streams.overlaps;
            streams.active=false;
        }
        if (!capture) row["direct_ms"]=elapsed();
        else {
            cudaGraph_t graph{};
            check(cudaStreamEndCapture(cudaStreamPerThread,&graph));
            size_t nodes=0;
            check(cudaGraphGetNodes(graph,nullptr,&nodes));
            row["nodes"]=nodes;
            if (branches.active) row["forks"]=branches.forks;
            branches=BranchProbe{};
            cudaGraphExec_t exec{};
            check(cudaGraphInstantiate(&exec,graph,0));
            check(cudaGraphDestroy(graph));
            // A repeat rewrites the same append slots from the same immutable
            // prefill. No state is published until the last replay completes.
            int launches=std::getenv("MUXRT_PROBE_ONCE") ? 1 : 4;
            for (int i=0;i<launches;++i) {
                check(cudaEventRecord(before,cudaStreamPerThread));
                check(cudaGraphLaunch(exec,cudaStreamPerThread));
                row["launch_ms"].push_back(elapsed());
            }
            check(cudaGraphExecDestroy(exec));
        }
        std::ofstream log(std::getenv("MUXRT_PROBE_LOG"),std::ios::app);
        log<<row.dump()<<"\n";
        require(bool(log),"cannot write burst measurements");
    }
};
static thread_local DecodeBurst probe;
}
