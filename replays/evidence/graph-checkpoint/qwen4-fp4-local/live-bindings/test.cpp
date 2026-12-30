// Host-only negative control using copies of the verified launch blobs.
#include "bindings.cpp"
int main(int argc,char** argv) try {
    require(argc==3,"expected manifest and graph file");
    State s;
    s.load(argv[1],argv[2]);
    unsigned tested=0;
    for (auto& [name,graph]:s.expected) {
        if (graph.nodes.empty()) continue;
        ++tested;
        for (bool swap:{false,true}) {
            auto& pending=s.pending[nullptr];
            pending={};
            std::string activation;
            bool changed=false;
            for (auto& [index,node]:graph.nodes) {
                auto args=node.args;
                if (node.symbol.find("tiered_moe_gather_kernel")!=std::string::npos)
                    activation=args.at(8);
                if (!changed && node.symbol.find("W4A16FusedMoeKernel")!=std::string::npos) {
                    require(activation.size()>=8 && args.at(10).size()>=8 && activation.substr(0,8)!=args.at(10).substr(0,8),"invalid control");
                    if (swap) args[10].replace(0,8,activation,0,8);
                    changed=true;
                }
                std::vector<void*> ptrs;
                for (auto& arg:args) ptrs.push_back(arg.data());
                CUDA_KERNEL_NODE_PARAMS params{};
                params.kernelParams=ptrs.data();
                cuGraphAddKernelNode_v2_params p{};
                p.nodeParams=&params;
                s.functions[nullptr]=node.symbol;
                pending.kernels=index;
                s.add(p);
            }
            pending.kernels=graph.kernels;
            CUgraphExec exec{};
            cuGraphInstantiateWithFlags_params inst{};
            inst.phGraphExec=&exec;
            s.instantiate(inst);
            require(changed && s.ready.at(exec)==(swap?"":name),"wrong graph match");
        }
    }
    require(tested==10,"unexpected coverage");
    std::cout<<tested<<" graph controls passed\n";
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
