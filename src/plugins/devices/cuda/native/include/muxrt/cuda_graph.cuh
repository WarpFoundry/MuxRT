#pragma once
#include <cuda_runtime.h>
#include <stdexcept>

namespace muxrt::cuda {
// One graph per stable launch shape and set of buffer addresses. Callers
// use --default-stream per-thread and update dynamic inputs before replay.
class CapturedGraph {
    cudaGraphExec_t exec = nullptr;

    static void checked(cudaError_t status) {
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }
public:
    CapturedGraph() = default;
    CapturedGraph(const CapturedGraph&) = delete;
    CapturedGraph& operator=(const CapturedGraph&) = delete;
    ~CapturedGraph() { if (exec) cudaGraphExecDestroy(exec); }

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
} // namespace muxrt::cuda
