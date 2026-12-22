#pragma once
// Reorder only adjacent native single-input steps. Read/write dependencies
// include scratch aliases and view planes. Everything else is a barrier.
// Single-row operations with immutable weights, one tensor input and one output.
// Track full byte ranges, including both planes of a shared scratch tensor.
namespace graph {
struct DecodeEdges {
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
#if CUDART_VERSION >= 13000
        check(cudaStreamGetCaptureInfo(cudaStreamPerThread,&status,nullptr,nullptr,&nodes,nullptr,&n));
#else
        check(cudaStreamGetCaptureInfo_v2(cudaStreamPerThread,&status,nullptr,nullptr,&nodes,&n));
#endif
        require(status==cudaStreamCaptureStatusActive && n,"missing capture frontier");
        return Nodes(nodes,nodes+n);
    }
    static void set(Nodes& nodes) {
        check(cudaStreamUpdateCaptureDependencies(cudaStreamPerThread,nodes.data(),
#if CUDART_VERSION >= 13000
                                                  nullptr,
#endif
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

// The direct command fence owns this executable. Capture uses the current
// frame bindings. A prior executable may run only after a successful update.
class DecodeGraph {
    cudaGraphExec_t executable{};
    struct Graph {
        cudaGraph_t value{};
        ~Graph() { if (value) cudaGraphDestroy(value); }
    };
public:
    DecodeEdges edges;
    DecodeGraph()=default;
    DecodeGraph(const DecodeGraph&)=delete;
    ~DecodeGraph() {
        cancel();
        if (executable) cudaGraphExecDestroy(executable);
    }
    void begin() {
        require(!edges.active,"nested decoder capture");
        check(cudaStreamBeginCapture(cudaStreamPerThread,cudaStreamCaptureModeThreadLocal));
        edges.active=true;
    }
    void cancel() noexcept {
        if (!edges.active) return;
        Graph discarded;
        cudaStreamEndCapture(cudaStreamPerThread,&discarded.value);
        edges=DecodeEdges{};
    }
    template<class BeforeLaunch>
    void submit(BeforeLaunch before_launch) {
        require(edges.active,"missing decoder capture");
        Graph graph;
        edges=DecodeEdges{};
        check(cudaStreamEndCapture(cudaStreamPerThread,&graph.value));
        if (executable) {
            cudaGraphExecUpdateResultInfo info{};
            auto status=cudaGraphExecUpdate(executable,graph.value,&info);
            if (status==cudaErrorGraphExecUpdateFailure) {
                auto last=cudaGetLastError();
                if (last!=cudaErrorGraphExecUpdateFailure) check(last);
                check(cudaGraphExecDestroy(executable));
                executable=nullptr;
            } else {
                check(status);
                require(info.result==cudaGraphExecUpdateSuccess,"incomplete decoder update");
            }
        }
        if (!executable) check(cudaGraphInstantiate(&executable,graph.value,0));
        before_launch();
        check(cudaGraphLaunch(executable,cudaStreamPerThread));
    }
};
} // namespace graph
