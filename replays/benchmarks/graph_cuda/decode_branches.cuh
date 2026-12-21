namespace graph {
using BranchProbe=DecodeEdges;
static thread_local BranchProbe branches;
}

// One-shot comparison with no graph construction. Start the paired
// projection on a side stream and keep its rotations on that stream.
// Only independent linear projections may run concurrently on the main
// stream. Join before any other work or reuse of conflicting storage.
namespace graph {
struct StreamProbe {
    using Step=BranchProbe::Step;
    cudaStream_t side{};
    cudaEvent_t ready{}, done{};
    std::vector<Step> pending;
    bool active=false;
    size_t overlaps=0;
    void join() {
        if (pending.empty()) return;
        check(cudaEventRecord(done,side));
        check(cudaStreamWaitEvent(cudaStreamPerThread,done));
        pending.clear();
    }
    void before(Op op,const std::vector<Operand>& args,const TensorModel::Frame& f,
                const TensorSpec& spec,void* dst) {
        if (!active) return;
        panels::probe_stream=cudaStreamPerThread;
        if ((op!=Op::linear && op!=Op::parallel_linear && op!=Op::rotary && op!=Op::rms_rotary)
            || spec.shape()[0]!=1 || args.empty() || args[0].weight || !args[0].compact ||
            !std::all_of(args.begin()+1,args.end(),[](auto& a){return a.weight!=nullptr;})) {
            join();
            return;
        }
        if (op==Op::parallel_linear) {
            join();
            if (!side) {
                check(cudaStreamCreateWithFlags(&side,cudaStreamNonBlocking));
                check(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
                check(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));
            }
            check(cudaEventRecord(ready,cudaStreamPerThread));
            check(cudaStreamWaitEvent(side,ready));
        } else if (pending.empty()) return;
        const auto& input=f.input(args[0].input);
        Step next{{input.data(),input.spec().bytes()},{dst,spec.bytes()}};
        if (op==Op::linear) {
            for (const auto& prior:pending) if (prior.blocks(next)) { join(); return; }
            ++overlaps;
            // Any following rotation could read this result. Join after
            // launching the independent projection on the main stream.
            return;
        }
        panels::probe_stream=side;
        pending.push_back(next);
    }
    void after(Op op) {
        if (active && op==Op::linear) join();
        panels::probe_stream=cudaStreamPerThread;
    }
};
static thread_local StreamProbe streams;
}
