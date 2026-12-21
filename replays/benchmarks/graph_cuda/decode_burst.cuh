// Benchmark only. One single-session continuation owns all live addresses
// until its final prediction. The step probe rebinds every node before
// each launch, including when another request owns the current buffers.
#include "decode_branches.cuh"
namespace graph {
struct DecodeBurst {
    cudaEvent_t before{}, after{};
    bool capture=false, incremental=false;
    // A single executable per worker thread, irrespective of token count,
    // input length or request identity. Never launch stale parameters.
    cudaGraphExec_t cached{};
    size_t updates=0, rebuilds=0, forks=0, kernels=0;
    ~DecodeBurst() {
        if (cached) cudaGraphExecDestroy(cached);
        if (before) cudaEventDestroy(before);
        if (after) cudaEventDestroy(after);
    }
    void step() {
        if (!incremental) return;
        branches=BranchProbe{};
        branches.active=true;
        check(cudaStreamBeginCapture(cudaStreamPerThread,cudaStreamCaptureModeThreadLocal));
    }
    void submit() {
        cudaGraph_t graph{};
        check(cudaStreamEndCapture(cudaStreamPerThread,&graph));
        size_t nodes=0;
        check(cudaGraphGetNodes(graph,nullptr,&nodes));
        kernels+=nodes;
        forks+=branches.forks;
        branches=BranchProbe{};
        if (cached) {
            cudaGraphExecUpdateResultInfo info{};
            auto status=cudaGraphExecUpdate(cached,graph,&info);
            if (status==cudaErrorGraphExecUpdateFailure) {
                auto last=cudaGetLastError();
                if (last!=cudaErrorGraphExecUpdateFailure) check(last);
                check(cudaGraphExecDestroy(cached));
                cached=nullptr;
            } else {
                check(status);
                require(info.result==cudaGraphExecUpdateSuccess,"incomplete executable update");
                ++updates;
            }
        }
        if (!cached) {
            check(cudaGraphInstantiate(&cached,graph,0));
            ++rebuilds;
        }
        check(cudaGraphLaunch(cached,cudaStreamPerThread));
        check(cudaGraphDestroy(graph));
    }
    size_t count=0;
    void begin() {
        require(!count,"nested decode probe");
        if (!before) {
            check(cudaEventCreate(&before));
            check(cudaEventCreate(&after));
        }
        capture=std::getenv("MUXRT_PROBE_CAPTURE")!=nullptr;
        incremental=std::getenv("MUXRT_PROBE_STEP")!=nullptr;
        updates=rebuilds=forks=kernels=0;
        require(!incremental || (!capture && !std::getenv("MUXRT_PROBE_STREAMS")),"mixed graph modes");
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
        if (incremental) submit();
        if (++count<15) return;
        count=0;
        Json row;
        if (streams.active) {
            require(streams.pending.empty(),"unjoined decode stream");
            row["overlaps"]=streams.overlaps;
            streams.active=false;
        }
        if (incremental) {
            row={{"step_ms",elapsed()},{"updates",updates},{"rebuilds",rebuilds},
                 {"forks",forks},{"nodes",kernels}};
            incremental=false;
        } else if (!capture) row["direct_ms"]=elapsed();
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
