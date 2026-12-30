// CUPTI driver callbacks for the pinned GB206 build only. Compare host
// argument storage synchronously during graph construction. Never dereference
// device pointers or log argument values, handles or model contents.
#include <cupti.h>
#include <cstring>
#include <mutex>
#include "../graph-summary.hpp"

namespace {
struct Expected {
    std::string symbol;
    std::vector<std::string> args;
    bool matches(void** actual) const {
        if (!actual) return false;
        for (size_t i=0;i<args.size();++i)
            if (!actual[i] || std::memcmp(actual[i],args[i].data(),args[i].size())) return false;
        return true;
    }
};
struct Graph {
    unsigned kernels=0;
    std::map<unsigned,Expected> nodes;
};
struct Observed {
    unsigned kernels=0,seen=0;
    std::set<std::string> candidates;
};
struct State {
    std::mutex mutex;
    std::ofstream log;
    std::map<std::string,Graph> expected;
    std::map<CUfunction,std::string> functions;
    std::map<CUgraph,Observed> pending;
    std::map<CUgraphExec,std::string> ready;
    std::set<std::string> symbols;
    CUpti_SubscriberHandle handle{};
    void record(const Json& row) { log<<row.dump()<<std::endl; }

    void load(const char* manifest,const char* graphs) {
        auto summary=graph_summary(manifest,graphs,true,true,
            [&](const std::string& name,unsigned index,View symbol,View call) {
                auto& graph=expected[name];
                graph.kernels=index+1;
                if (symbol.find("tiered_moe_gather_kernel")==View::npos &&
                    symbol.find("W4A16FusedMoeKernel")==View::npos &&
                    symbol.find("W4A16TopKSumKernel")==View::npos) return;
                auto& node=graph.nodes[index];
                node.symbol=std::string(symbol);
                symbols.insert(node.symbol);
                for (auto arg:fields(call,5)) {
                    auto bytes=one(arg,1);
                    require(!bytes.empty() && bytes.size()<=4096,"bad argument");
                    node.args.emplace_back(bytes);
                }
            });
        for (const auto& [name,graph]:expected)
            require(graph.nodes.size()==3*summary.at(name).at("a16_fused").get<unsigned>(),
                    "unexpected routed invocation count");
        record({{"event","loaded"},{"symbols",symbols.size()},{"graphs",expected.size()}});
    }

    void add(const cuGraphAddKernelNode_v2_params& p) {
        auto& g=pending[p.hGraph];
        auto index=g.kernels++;
        const auto* params=p.nodeParams;
        const auto fn=functions.find(params->func);
        if (fn==functions.end()) return;
        if (!g.seen++) for (auto& [name,graph]:expected)
            if (!graph.nodes.empty()) g.candidates.insert(name);
        for(auto it=g.candidates.begin();it!=g.candidates.end();) {
            const auto& nodes=expected.at(*it).nodes;
            auto n=nodes.find(index);
            if (n==nodes.end() || n->second.symbol!=fn->second || params->extra ||
                !n->second.matches(params->kernelParams)) it=g.candidates.erase(it);
            else ++it;
        }
        if (g.candidates.empty() && g.seen==1)
            record({{"event","first_mismatch"},{"index",index}});
    }

    void instantiate(const cuGraphInstantiateWithFlags_params& p) {
        auto& g=pending[p.hGraph];
        std::string match;
        for (const auto& name:g.candidates) {
            auto& graph=expected.at(name);
            if (g.kernels==graph.kernels && g.seen==graph.nodes.size()) {
                require(match.empty(),"ambiguous graph");
                match=name;
            }
        }
        ready[*p.phGraphExec]=match;
        record({{"event","instantiate"},{"kernels",g.kernels},{"observed",g.seen},{"match",match}});
    }
};

#define CB(name) CUPTI_DRIVER_TRACE_CBID_##name
#define PARAM(name) (*static_cast<const name##_params*>(call->functionParams))
void CUPTIAPI observe(void* opaque,CUpti_CallbackDomain,CUpti_CallbackId id,const void* data) {
    auto& state=*static_cast<State*>(opaque);
    auto call=static_cast<const CUpti_CallbackData*>(data);
    if (call->callbackSite!=CUPTI_API_EXIT) return;
    std::lock_guard<std::mutex> lock(state.mutex);
    try {
        if (!call->functionReturnValue || *static_cast<const CUresult*>(call->functionReturnValue)!=CUDA_SUCCESS) {
            state.record({{"event","driver_error"},{"api",call->functionName}});
            return;
        }
        switch (id) {
        case CB(cuModuleGetFunction): {
            const auto& p=PARAM(cuModuleGetFunction);
            if (state.symbols.count(p.name)) state.functions[*p.hfunc]=p.name;
            else state.functions.erase(*p.hfunc);
            break;
        }
        case CB(cuGraphAddKernelNode_v2):state.add(PARAM(cuGraphAddKernelNode_v2));break;
        case CB(cuGraphInstantiateWithFlags):state.instantiate(PARAM(cuGraphInstantiateWithFlags));break;
        case CB(cuGraphDestroy):state.pending.erase(PARAM(cuGraphDestroy).hGraph);break;
        case CB(cuGraphExecDestroy):state.ready.erase(PARAM(cuGraphExecDestroy).hGraphExec);break;
        case CB(cuGraphLaunch):
        case CB(cuGraphLaunch_ptsz): {
            auto exec=PARAM(cuGraphLaunch).hGraph;
            state.record({{"event","launch"},{"match",state.ready.at(exec)}});
            break;
        }
        default:state.record({{"event","mutation"},{"api",call->functionName}});
        }
    } catch (...) {state.record({{"event","error"},{"api",call->functionName}});}
}
}
extern "C" int InitializeInjection() try {
    const char *manifest=getenv("MUXRT_BIND_MANIFEST"),*graphs=getenv("MUXRT_BIND_GRAPHS"),
               *path=getenv("MUXRT_BIND_LOG");
    if (!manifest || !graphs || !path) return 0;
    // Keep callback state alive until driver teardown.
    static State* state=new State;
    state->log.open(path,std::ios::app);
    require(bool(state->log),"cannot open trace");
    state->load(manifest,graphs);
    require(cuptiSubscribe(&state->handle,observe,state)==CUPTI_SUCCESS,"subscription failed");
    for(auto id:{CB(cuModuleGetFunction),CB(cuGraphAddKernelNode_v2),
                 CB(cuGraphInstantiateWithFlags),CB(cuGraphDestroy),CB(cuGraphExecDestroy),
                 CB(cuGraphLaunch),CB(cuGraphLaunch_ptsz),CB(cuGraphExecUpdate),CB(cuGraphExecUpdate_v2),
                 CB(cuGraphKernelNodeSetParams),CB(cuGraphKernelNodeSetParams_v2),
                 CB(cuGraphExecKernelNodeSetParams),CB(cuGraphExecKernelNodeSetParams_v2),
                 CB(cuGraphNodeSetEnabled),CB(cuGraphNodeSetParams),CB(cuGraphExecNodeSetParams)})
        require(cuptiEnableCallback(1,state->handle,CUPTI_CB_DOMAIN_DRIVER_API,id)==CUPTI_SUCCESS,
                "driver callback unavailable");
    state->record({{"event","ready"}});
    return 1;
} catch (const std::exception& ex) {
    std::cerr<<"binding audit: "<<ex.what()<<'\n';
    return 0;
}
