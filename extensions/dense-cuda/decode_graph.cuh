#pragma once
#include <cuda_runtime.h>
#include <stdexcept>

namespace dense {
// One graph per decode width and model instance. The worker uses CUDA's
// per-thread default stream. All referenced buffers live in its fixed pool.
class DecodeGraph {
    cudaGraphExec_t exec = nullptr;

    static void checked(cudaError_t status) {
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }
public:
    DecodeGraph() = default;
    DecodeGraph(const DecodeGraph&) = delete;
    DecodeGraph& operator=(const DecodeGraph&) = delete;
    ~DecodeGraph() { if (exec) cudaGraphExecDestroy(exec); }

    template<typename Launch>
    void run(Launch launch) {
        if (!exec) {
            cudaGraph_t graph = nullptr;
            checked(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
            try {
                launch();
            } catch (...) {
                cudaStreamEndCapture(cudaStreamPerThread, &graph);
                if (graph) cudaGraphDestroy(graph);
                throw;
            }
            checked(cudaStreamEndCapture(cudaStreamPerThread, &graph));
            const auto status = cudaGraphInstantiate(&exec, graph, 0);
            cudaGraphDestroy(graph);
            checked(status);
        }
        checked(cudaGraphLaunch(exec, cudaStreamPerThread));
    }
};
} // namespace dense
