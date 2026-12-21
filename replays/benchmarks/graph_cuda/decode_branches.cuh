// Private CUDA 13 experiment. Only reorder consecutive single-row native
// operations with immutable weights, one tensor input and one output.
// Track full byte ranges, including both planes of a shared scratch tensor.
namespace graph {
struct BranchProbe {
    using Nodes=std::vector<cudaGraphNode_t>;
    struct Span {
        uintptr_t start, end;
        Span(const void* p,size_t n): start(reinterpret_cast<uintptr_t>(p)), end(start+n) {
            require(start && end>start,"invalid branch storage");
        }
        bool overlaps(Span b) const { return start<b.end && b.start<end; }
    };
    struct Step {
        Span read, write;
        cudaGraphNode_t node=nullptr;
        bool blocks(const Step& next) const {
            return write.overlaps(next.read) || write.overlaps(next.write) || read.overlaps(next.write);
        }
    };
    Nodes base, leaves;
    std::vector<Step> steps;
    size_t forks=0;
    bool active=false;
    static Nodes current() {
        cudaStreamCaptureStatus status;
        const cudaGraphNode_t* nodes=nullptr;
        size_t n=0;
        check(cudaStreamGetCaptureInfo(cudaStreamPerThread,&status,nullptr,nullptr,&nodes,nullptr,&n));
        require(status==cudaStreamCaptureStatusActive && n,"missing capture frontier");
        return Nodes(nodes,nodes+n);
    }
    static void set(Nodes& nodes) {
        check(cudaStreamUpdateCaptureDependencies(cudaStreamPerThread,nodes.data(),nullptr,
                                                  nodes.size(),cudaStreamSetCaptureDependencies));
    }
    bool before(Op op,const std::vector<Operand>& args,const TensorModel::Frame& f,
                const TensorSpec& spec,void* dst) {
        if (!active) return false;
        if ((op!=Op::linear && op!=Op::parallel_linear && op!=Op::rotary && op!=Op::rms_rotary)
            || spec.shape()[0]!=1 || args.empty() || args[0].weight || !args[0].compact ||
            !std::all_of(args.begin()+1,args.end(),[](auto& a){return a.weight!=nullptr;})) {
            steps.clear();
            return false;
        }
        auto now=current();
        // A non-instrumented command is a barrier, even between two eligible operations.
        if (steps.empty() || now!=leaves) {
            steps.clear();
            base=now;
            leaves.clear();
        }
        const auto& input=f.input(args[0].input);
        Step next{{input.data(),input.spec().bytes()},{dst,spec.bytes()}};
        Nodes deps;
        for (auto& prior:steps) if (prior.blocks(next)) {
            deps.push_back(prior.node);
            leaves.erase(std::remove(leaves.begin(),leaves.end(),prior.node),leaves.end());
        }
        if (!leaves.empty()) ++forks;
        set(deps.empty() ? base : deps);
        steps.push_back(next);
        return true;
    }
    void after() {
        auto end=current();
        require(end.size()==1,"expected single operation exit");
        steps.back().node=end.front();
        leaves.push_back(end.front());
        set(leaves);
    }
};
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
