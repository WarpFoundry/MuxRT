// A graph captured at one packed width must see updated page IDs, offsets
// and inputs even when subsequent turns have different row boundaries.
#include <muxrt/paged_turn.cuh>
#include <muxrt/cuda_graph.cuh>
#include <cassert>
#include <vector>

using muxrt::cuda::PagedTurn;

static void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

struct Pool {
    void* base = nullptr;
    void* take(size_t bytes, const char*) {
        assert(!base && bytes == 3*12 + 6*4);
        check(cudaMalloc(&base, bytes));
        return base;
    }
    ~Pool() { if (base) cudaFree(base); }
};

struct Row {
    const int32_t* tokens;
    struct Cache {
        const uint32_t* ids;
        uint32_t count, width, committed, pending;
    } cache;
};

__global__ void read_inputs(PagedTurn::View view, uint32_t* out) {
    auto i = threadIdx.x;
    auto position = view.positions[i];
    out[3*i] = view.tokens[i];
    out[3*i+1] = position.index;
    out[3*i+2] = view.pages[position.table + position.index/2];
}

int main() {
    Pool pool;
    PagedTurn turn;
    turn.prepare(pool, 3, 6);
    auto stream = cudaStreamPerThread;
    uint32_t* output;
    check(cudaMalloc(&output, 9*sizeof(uint32_t)));
    muxrt::cuda::CapturedGraph graph;
    int captures = 0;
    auto run = [&](const std::vector<Row>& rows) {
        auto view = turn.upload(rows, stream);
        assert(view.count == 3);
        graph.run([&] {
            ++captures;
            read_inputs<<<1,3,0,stream>>>(view,output);
        });
        uint32_t result[9];
        check(cudaMemcpyAsync(result,output,sizeof(result),cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
        unsigned i = 0;
        for (auto& row : rows) {
            auto& c = row.cache;
            for (unsigned j = 0; j < c.pending; ++j) {
                assert(result[i++] == uint32_t(row.tokens[j]));
                assert(result[i++] == c.committed+j);
                assert(result[i++] == c.ids[(c.committed+j)/c.width]);
            }
        }
    };
    int32_t a[]{31,32,33}, b[]{41,42};
    uint32_t pages[]{2,5,3,7,11,13};
    run({{a,{pages,2,2,0,3}}});
    run({{b,{pages+2,3,2,4,2}}, {a,{pages,2,2,3,1}}});
    run({{b,{pages,1,2,1,1}}, {b+1,{pages+1,2,2,2,1}}, {a+2,{pages+3,3,2,5,1}}});
    assert(captures == 1);
    auto invalid = [&](std::vector<Row> rows) {
        try {
            turn.upload(rows, stream);
            assert(false);
        } catch (const std::length_error&) {}
    };
    invalid({});
    invalid({{a,{pages,1,2,0,3}}});
    invalid({{a,{pages,7,2,0,1}}});
    invalid({{a,{pages,3,2,0,3}}, {b,{pages,1,2,0,1}}});
    invalid({{a,{pages,1,2,0,1}}, {b,{pages,1,4,0,1}}});
    invalid({{a,{pages,2,UINT32_MAX,UINT32_MAX,1}}});
    run({{a,{pages,2,2,0,3}}});
    check(cudaFree(output));
}
