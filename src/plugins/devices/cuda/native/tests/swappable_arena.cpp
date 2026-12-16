// Exercise one captured graph across partial grants and multiple remaps.
#include <muxrt/cuda_swappable_arena.hpp>
#include <iostream>
#include <vector>

namespace {
constexpr size_t MiB = 1u << 20;
void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
void require(bool condition) {
    if (!condition) throw std::runtime_error("unexpected arena state");
}
template<class F>
void rejects(F action) {
    try { action(); }
    catch (const std::logic_error&) { return; }
    throw std::runtime_error("accepted invalid operation");
}
}

int main() {
    check(cudaFree(nullptr));
    using muxrt::cuda::SwappableArena;
    constexpr size_t bytes = 48 * MiB;
    const std::string key = "cuda:0";
    rejects([&] { SwappableArena bad(key, bytes, 17); });
    rejects([&] { SwappableArena bad(key, bytes, 64); });
    SwappableArena arena(key, bytes, 32);
    void* input = arena.address(0);
    rejects([&] { arena.address(bytes); });
    rejects([&] { arena.trim("wrong", 1); });
    void* output = nullptr;
    check(cudaMalloc(&output, bytes));
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    check(cudaMemcpyAsync(output, input, bytes, cudaMemcpyDeviceToDevice, stream));
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));

    std::vector<unsigned char> source(bytes), result(bytes);
    for (unsigned round = 0; round < 3; ++round) {
        for (size_t i = 0; i < bytes; ++i)
            source[i] = static_cast<unsigned char>(round + i * 31 + i / MiB);
        check(cudaMemcpy(input, source.data(), bytes, cudaMemcpyHostToDevice));
        require(arena.trim(key, 1) == 16);
        require(arena.trim(key, 99) == 16);
        require(arena.trim(key, 1) == 0);
        rejects([&] { arena.address(0); });
        rejects([&] { arena.grow(key, 33); });
        arena.grow(key, 5);
        require(arena.report()[key]["quota"] == 21 * MiB);
        require(arena.report()[key]["allocated"] == 16 * MiB);
        arena.grow(key, 11);
        require(!arena.ready());
        require(arena.report()[key]["allocated"] == 32 * MiB);
        rejects([&] { arena.grow(key, 17); });
        arena.grow(key, 16);
        require(arena.ready() && arena.address(0) == input);
        check(cudaGraphLaunch(exec, stream));
        check(cudaStreamSynchronize(stream));
        check(cudaMemcpy(result.data(), output, bytes, cudaMemcpyDeviceToHost));
        require(result == source);
    }
    // Three interleaved slots, eight stripes each. Leave a hole at teardown.
    rejects([&] { SwappableArena bad(key, bytes, 32, 0, 2 * MiB); });
    rejects([&] { SwappableArena bad(key, bytes, 31, 3, 2 * MiB); });
    SwappableArena striped(key, bytes, 32, 3, 2 * MiB);
    auto* base = static_cast<unsigned char*>(striped.address(0));
    check(cudaMemcpy(base, source.data(), bytes, cudaMemcpyHostToDevice));
    striped.touch(2, true);
    striped.touch(0, true);
    require(striped.trim(key, 16) == 16);
    require(striped.available(0) && !striped.available(1) && striped.available(2));
    striped.touch(2, true); // cannot change a partially spilled permutation
    check(cudaMemset(base + 6 * MiB, 42, 2 * MiB));
    std::fill_n(source.begin() + 6 * MiB, 2 * MiB, 42);
    require(striped.trim(key, 16) == 16);
    require(striped.available(0) && !striped.available(2));
    require(striped.wait_for(2)["telemetry"]["cache_debt_target_mib"] == 16);
    striped.grow(key, 5);
    require(!striped.available(2));
    striped.grow(key, 11);
    require(striped.available(2) && !striped.available(1));
    striped.grow(key, 16);
    check(cudaMemcpy(result.data(), base, bytes, cudaMemcpyDeviceToHost));
    require(result == source);
    striped.touch(1, true);
    striped.touch(0, false);
    require(striped.trim(key, 1) == 2 && !striped.available(0));
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    check(cudaStreamDestroy(stream));
    check(cudaFree(output));
    std::cout << "Three graph replays matched all 48 MiB each\n";
}
