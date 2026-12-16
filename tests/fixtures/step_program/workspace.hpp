// Loaded into the actual worker. Persistent graph output and two transient
// stream buffers must stay distinct through prompt and decode calls.
#pragma once
#include <muxrt/cuda_step_workspace.hpp>
#include <muxrt/cuda_graph.cuh>
#include <muxrt/kernel_pair_tuning.cuh>
#include <cassert>

struct WorkspaceTest {
    const muxrt_cuda_workspace_v1* table = nullptr;
    muxrt::cuda::CapturedGraph graph;
    muxrt::cuda::KernelTuning<1, 1, 2> dispatch;
    unsigned captures = 0;
    static void check(cudaError_t rc) {
        if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
    }
    void run(const muxrt_step_memory& memory, void* state, unsigned value) {
        assert(table && table->grant_bytes == memory.grant_bytes(memory.ctx));
        muxrt::cuda::StepWorkspace pool(*table);
        auto free = memory.free_bytes(memory.ctx);
        auto dst = static_cast<unsigned char*>(state);
        auto stream = cudaStreamPerThread;
        cudaStream_t other;
        check(cudaStreamCreateWithFlags(&other, cudaStreamNonBlocking));
        check(cudaMemsetAsync(dst, 0, 3, stream));
        graph.run([&] {
            ++captures;
            bool refused = false;
            try {
                pool.with_workspace(4096, stream, [](void*) { assert(false); });
            } catch (const std::runtime_error&) { refused = true; }
            assert(refused);
            check(cudaMemsetAsync(dst, 37, 1, stream));
        });
        assert(captures == 1);
        check(cudaStreamSynchronize(stream));
        dispatch.begin();
        // The first option fits the grant but cannot coexist with state.
        decltype(dispatch)::Options options{{{pool.grant_bytes()}, {4096}}};
        bool ran = dispatch.try_run_pooled(0, 0, options, pool.grant_bytes(), pool, stream,
            [&](unsigned variant, void* a) {
                assert(variant == 1 && a && memory.give(memory.ctx, a) != 0);
                check(cudaMemsetAsync(a, value, 4096, stream));
                bool nested = pool.with_workspace(4096, other, [&](void* b) {
                    assert(b && a != b);
                    check(cudaMemsetAsync(b, value+1, 4096, other));
                    check(cudaMemcpyAsync(dst+2, b, 1, cudaMemcpyDeviceToDevice, other));
                });
                assert(nested);
                check(cudaMemcpyAsync(dst+1, a, 1, cudaMemcpyDeviceToDevice, stream));
            });
        assert(ran);
        struct Failed {};
        try {
            pool.with_workspace(4096, stream, [&](void* ptr) {
                check(cudaMemsetAsync(ptr, 0, 4096, stream));
                throw Failed{};
            });
            assert(false);
        } catch (Failed&) {}
        check(cudaStreamSynchronize(other));
        check(cudaStreamDestroy(other));
        check(cudaStreamSynchronize(stream));
        dispatch.finish();
        unsigned char got[3];
        check(cudaMemcpy(got, dst, 3, cudaMemcpyDeviceToHost));
        assert(got[0] == 37 && got[1] == value && got[2] == value+1);
        assert(memory.free_bytes(memory.ctx) == free);
    }
};
