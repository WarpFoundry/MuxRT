// Exercise graph checkpoint scheduling without any model package.
#include <cuda_runtime.h>

// Count explicit host waits in this translation unit only. Preserve the
// real stream operation, including CUDA's per-thread stream binding.
static unsigned waits = 0;
static cudaError_t counted_wait(cudaStream_t stream) {
    ++waits;
    return cudaStreamSynchronize(stream);
}
#undef cudaStreamSynchronize
#define cudaStreamSynchronize counted_wait
#include <muxrt/cuda_graph.cuh>
#undef cudaStreamSynchronize
#include <cassert>

using muxrt::cuda::GraphCheckpoints;

__global__ void record(unsigned* visits, unsigned begin, unsigned end) {
    for (unsigned i = begin; i < end; ++i) ++visits[i];
}

int main(int argc, char** argv) {
    using namespace std::chrono;
    muxrt::cuda::CheckpointCadence policy;
    const auto now = steady_clock::now();
    policy.sample(1300);
    assert(!policy.quarters(now));
    policy.yielded(now);
    policy.sample(50000); // One outlier must not arm quarter waits.
    assert(!policy.quarters(now));
    for (int i = 0; i < 8; ++i) policy.sample(3900);
    assert(policy.quarters(now + milliseconds(127)));
    assert(!policy.quarters(now + milliseconds(128)));
    policy.yielded(now + milliseconds(100));
    assert(policy.quarters(now + milliseconds(150)));
    for (int i = 0; i < 16; ++i) policy.sample(1100);
    assert(!policy.quarters(now + milliseconds(151)));

    setenv("MUXRT_CUDA_GRAPH_SEGMENTS", argc > 1 ? argv[1] : "4", 1);
    assert(GraphCheckpoints::tail(1) == 0);
    assert(GraphCheckpoints::tail(3) == 1);
    assert(GraphCheckpoints::tail(7) == 5);
    unsigned* visits;
    if (cudaMalloc(&visits, 7*sizeof(unsigned)) != cudaSuccess) return 1;
    {
        GraphCheckpoints graphs;
        unsigned captures = 0;
        auto advance = [&](unsigned resume, bool pause, unsigned count = 7) {
            return graphs.advance(count, resume, [&](unsigned begin, unsigned end) {
                ++captures;
                record<<<1,1>>>(visits, begin, end);
            }, [=] { return pause; });
        };
        assert(cudaMemset(visits, 0, 7*sizeof(unsigned)) == cudaSuccess);
        assert(advance(0, false) == 0);
        assert(waits == (argc > 1 && !std::strcmp(argv[1], "auto") ? 1u : 3u));
        waits = 0;
        assert(advance(0, true) == 1);
        assert(waits == 1);
        assert(advance(1, true) == 3);
        assert(advance(3, true) == 5);
        assert(advance(5, true) == 0);
        assert(waits == 3);
        assert(advance(0, false) == 0);
        assert(advance(0, true) == 1);
        assert(advance(1, false) == 0);
        for (unsigned invalid : {2, 4, 6, 7}) {
            try { advance(invalid, false); assert(false); }
            catch (const std::invalid_argument&) {}
        }
        try { advance(0, false, 8); assert(false); }
        catch (const std::logic_error&) {}
        assert(captures == 3);
        unsigned result[7]{};
        assert(cudaMemcpy(result, visits, sizeof(result), cudaMemcpyDeviceToHost) == cudaSuccess);
        for (unsigned i = 0; i < 7; ++i) assert(result[i] == (i < 5 ? 4u : 0u));
    }
    return cudaFree(visits) != cudaSuccess;
}
