#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace muxrt::cuda {
struct GraphInput {
    void* device = nullptr;
    const void* host = nullptr;
    size_t bytes = 0;
};

// One graph per stable launch shape and set of buffer addresses. Callers
// use --default-stream per-thread and update dynamic inputs before replay.
class CapturedGraph {
    cudaGraphExec_t exec = nullptr;

    void* staging = nullptr;
    const void* source = nullptr;
    size_t extent = 0;
    void* input = nullptr;
    size_t input_bytes = 0;

    static void checked(cudaError_t status) {
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }
public:
    // Fixed for the lifetime of the worker. A graph must never switch
    // between separate and captured transfers after instantiation.
    static bool capture_transfers() {
        static const bool enabled = [] {
            const char* value = std::getenv("MUXRT_CUDA_GRAPH_TRANSFERS");
            return value && std::strcmp(value, "1") == 0;
        }();
        return enabled;
    }

    CapturedGraph() = default;
    CapturedGraph(const CapturedGraph&) = delete;
    CapturedGraph& operator=(const CapturedGraph&) = delete;
    ~CapturedGraph() {
        if (exec) cudaGraphExecDestroy(exec);
        if (staging) cudaFreeHost(staging);
    }

    template<typename Launch>
    void run(Launch launch) {
        if (source) throw std::logic_error("graph requires a result buffer");
        enqueue(launch);
    }

    // Bind small fixed-size transfers to a serial graph. One pinned slot
    // serves both directions in stream order. No caller-owned host address
    // survives the call, and device addresses must stay stable across runs.
    template<typename Launch>
    void run_to_host(Launch launch, const void* device, void* host, size_t bytes,
                     GraphInput upload = {}) {
        if (upload.bytes ? (!upload.device || !upload.host) : (upload.device || upload.host))
            throw std::invalid_argument("incomplete graph input");
        if (!device || !host || !bytes)
            throw std::invalid_argument("missing graph result");
        if (exec || source) {
            if (source != device || extent != bytes || input != upload.device || input_bytes != upload.bytes)
                throw std::logic_error("graph transfer binding changed");
        } else {
            checked(cudaPeekAtLastError());
            auto rc = cudaMallocHost(&staging, std::max(bytes, upload.bytes));
            if (rc == cudaErrorMemoryAllocation) {
                auto error = cudaGetLastError();
                if (error != cudaErrorMemoryAllocation) checked(error);
                staging = nullptr;
            } else checked(rc);
            source = device;
            extent = bytes;
            input = upload.device;
            input_bytes = upload.bytes;
        }
        if (input) {
            if (staging) std::memcpy(staging, upload.host, input_bytes);
            else checked(cudaMemcpy(input, upload.host, input_bytes, cudaMemcpyHostToDevice));
        }
        enqueue(launch);
        if (staging) {
            checked(cudaStreamSynchronize(cudaStreamPerThread));
            std::memcpy(host, staging, bytes);
        } else {
            checked(cudaMemcpy(host, device, bytes, cudaMemcpyDeviceToHost));
        }
    }
private:
    template<typename Launch>
    void enqueue(Launch& launch) {
        if (!exec) {
            cudaGraph_t graph = nullptr;
            checked(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
            try {
                if (staging && input)
                    checked(cudaMemcpyAsync(input, staging, input_bytes, cudaMemcpyHostToDevice,
                                            cudaStreamPerThread));
                launch();
                if (staging)
                    checked(cudaMemcpyAsync(staging, source, extent, cudaMemcpyDeviceToHost,
                                            cudaStreamPerThread));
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
