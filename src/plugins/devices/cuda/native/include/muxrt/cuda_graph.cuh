#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <vector>

namespace muxrt::cuda {
// One serial worker owns the context and the scratch arena. Streaming
// weights compete with intermediate activations. Hint the hot part of
// the arena only when the replay workspace exceeds the device L2.
class GraphWorkspace {
    size_t l2 = 0, previous = 0, arena = 0;
    cudaAccessPolicyWindow window{};

    static bool supported(cudaError_t rc) {
        if (rc == cudaSuccess) return true;
        if (rc == cudaErrorUnsupportedLimit || rc == cudaErrorNotSupported) {
            cudaGetLastError();
            return false;
        }
        throw std::runtime_error(cudaGetErrorString(rc));
    }
public:
    GraphWorkspace() = default;
    GraphWorkspace(const GraphWorkspace&) = delete;
    GraphWorkspace& operator=(const GraphWorkspace&) = delete;
    ~GraphWorkspace() {
        if (window.num_bytes > previous)
            cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, previous);
    }
    void prepare(int device, void* base, size_t bytes) {
        if (window.num_bytes) throw std::logic_error("workspace already bound");
        int cache, capacity, maximum;
        if (!base || !bytes ||
            !supported(cudaDeviceGetAttribute(&cache, cudaDevAttrL2CacheSize, device)) ||
            cache <= 0 || bytes <= size_t(cache) ||
            !supported(cudaDeviceGetAttribute(&capacity, cudaDevAttrMaxPersistingL2CacheSize, device)) ||
            !supported(cudaDeviceGetAttribute(&maximum, cudaDevAttrMaxAccessPolicyWindowSize, device)) ||
            capacity <= 0 || maximum <= 0) return;
        size_t size = std::min(bytes, size_t(std::min(capacity, maximum)));
        if (!supported(cudaDeviceGetLimit(&previous, cudaLimitPersistingL2CacheSize)) ||
            (size > previous && !supported(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, size)))) return;
        l2 = cache;
        arena = bytes;
        window = {base, size, 1.f, cudaAccessPropertyPersisting, cudaAccessPropertyNormal};
    }
    std::optional<cudaAccessPolicyWindow> for_bytes(size_t bytes, size_t offset = 0) const {
        if (!window.num_bytes || bytes <= l2 || bytes > arena) return std::nullopt;
        auto hint = window;
        hint.num_bytes = std::min(bytes, window.num_bytes);
        hint.base_ptr = static_cast<char*>(window.base_ptr) + std::min(offset, bytes - hint.num_bytes);
        return hint;
    }
};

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
                     GraphInput upload = {}, const cudaAccessPolicyWindow* workspace = nullptr) {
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
        enqueue(launch, workspace);
        if (staging) {
            checked(cudaStreamSynchronize(cudaStreamPerThread));
            std::memcpy(host, staging, bytes);
        } else {
            checked(cudaMemcpy(host, device, bytes, cudaMemcpyDeviceToHost));
        }
    }
private:
    // Stream hints alone do not cover captured kernels. Bind the immutable
    // window once at instantiation, including kernels on joined side streams.
    static void hint(cudaGraph_t graph, const cudaAccessPolicyWindow& window) {
        size_t count = 0;
        checked(cudaGraphGetNodes(graph, nullptr, &count));
        std::vector<cudaGraphNode_t> nodes(count);
        checked(cudaGraphGetNodes(graph, nodes.data(), &count));
        cudaKernelNodeAttrValue value{};
        value.accessPolicyWindow = window;
        for (auto node : nodes) {
            cudaGraphNodeType type;
            checked(cudaGraphNodeGetType(node, &type));
            if (type == cudaGraphNodeTypeKernel)
                checked(cudaGraphKernelNodeSetAttribute(node, cudaKernelNodeAttributeAccessPolicyWindow, &value));
        }
    }
    template<typename Launch>
    void enqueue(Launch& launch, const cudaAccessPolicyWindow* workspace = nullptr) {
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
            if (workspace) {
                try {
                    hint(graph, *workspace);
                } catch (...) {
                    cudaGraphDestroy(graph);
                    throw;
                }
            }
            const auto status = cudaGraphInstantiate(&exec, graph, 0);
            cudaGraphDestroy(graph);
            checked(status);
        }
        checked(cudaGraphLaunch(exec, cudaStreamPerThread));
    }
};

// Per replay shape. The target is the time between opportunities to
// hand off, not a deadline. Keep quarter waits only for costly, contested
// shapes. Midpoint waits provide fresh timing even after demand subsides.
class CheckpointCadence {
    double half_us = 0;
    using Clock = std::chrono::steady_clock;
    Clock::time_point until{};
public:
    void sample(double us) {
        half_us = half_us ? (7 * half_us + std::min(us, 2 * half_us)) / 8 : us;
    }
    void yielded(Clock::time_point now) {
        until = now + std::chrono::milliseconds(128);
    }
    bool quarters(Clock::time_point now) const {
        return now < until && half_us > 2000;
    }
};

// Capture only the interior of a cooperative turn. The caller owns state
// snapshots and the last graph, which may bind a result transfer.
class GraphCheckpoints {
    CapturedGraph parts[3];
    unsigned extent = 0;
    CheckpointCadence cadence;
    using Clock = std::chrono::steady_clock;

    static bool adaptive() {
        static const bool enabled = [] {
            const char* value = std::getenv("MUXRT_CUDA_GRAPH_SEGMENTS");
            return value && std::strcmp(value, "auto") == 0;
        }();
        return enabled;
    }
    static unsigned segments(unsigned count) {
        static const bool four = [] {
            const char* value = std::getenv("MUXRT_CUDA_GRAPH_SEGMENTS");
            return value && std::strcmp(value, "4") == 0;
        }();
        return (four || adaptive()) && count >= 4 ? 4 : 2;
    }
public:
    // Each range is half-open. Resume only at a completed checkpoint.
    // The last range always starts at tail(), even after cancellation
    // changes the batch width and selects another set of graphs.
    static unsigned tail(unsigned count) {
        const unsigned n = segments(count);
        return unsigned(size_t(count) * (n - 1) / n);
    }

    template<class Launch, class Yield>
    unsigned advance(unsigned count, unsigned resume, Launch launch, Yield stop) {
        if (count < 2 || (extent && extent != count))
            throw std::logic_error("invalid graph segment extent");
        extent = count;
        const unsigned n = segments(count);
        const bool tune = n == 4 && adaptive();
        const auto start = tune ? Clock::now() : Clock::time_point{};
        const bool wait_all = !tune || cadence.quarters(start);
        bool captured = false;
        unsigned begin = 0;
        for (unsigned i = 1; i < n; ++i) {
            const unsigned end = unsigned(size_t(count) * i / n);
            if (resume <= begin) {
                parts[i-1].run([&] {
                    captured = true;
                    launch(begin, end);
                });
                // A pending hint still gets the earliest boundary. Otherwise
                // adjacent launches can queue on the same stream without
                // blocking the host. Never publish unfinished work.
                const bool early = !wait_all && i != 2;
                if (early && !stop()) {
                    begin = end;
                    continue;
                }
                const auto status = cudaStreamSynchronize(cudaStreamPerThread);
                if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
                if (tune && i == 2 && !resume && !captured)
                    cadence.sample(std::chrono::duration<double, std::micro>(Clock::now() - start).count());
                if (early || stop()) {
                    if (tune) cadence.yielded(Clock::now());
                    return end;
                }
            } else if (resume < end) {
                throw std::invalid_argument("invalid graph resume boundary");
            }
            begin = end;
        }
        if (resume > begin) throw std::invalid_argument("graph resume beyond final boundary");
        return 0;
    }
};
} // namespace muxrt::cuda
