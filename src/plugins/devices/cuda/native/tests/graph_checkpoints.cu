// Exercise graph checkpoint scheduling without any model package.
#include <muxrt/cuda_graph.cuh>
#include <cassert>

using muxrt::cuda::GraphCheckpoints;

__global__ void record(unsigned* visits, unsigned begin, unsigned end) {
    for (unsigned i = begin; i < end; ++i) ++visits[i];
}

int main() {
    setenv("MUXRT_CUDA_GRAPH_SEGMENTS", "4", 1);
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
        assert(advance(0, true) == 1);
        assert(advance(1, true) == 3);
        assert(advance(3, true) == 5);
        assert(advance(5, true) == 0);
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
        for (unsigned i = 0; i < 7; ++i) assert(result[i] == (i < 5 ? 3u : 0u));
    }
    return cudaFree(visits) != cudaSuccess;
}
