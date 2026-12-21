// Independent read-only reference. One dependent output per thread keeps
// all four lanes live. Report input bytes only, excluding the small sinks.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <stdexcept>

static void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

__global__ void initialize(uint4* x, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        unsigned u = unsigned(i) * 2654435761u;
        x[i] = make_uint4(u, u ^ 0xc957f18u, u * 27u, ~u);
    }
}

__global__ void read_all(const uint4* x, unsigned* sink, size_t n) {
    unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    uint4 sum{};
    for (size_t i = index; i < n; i += gridDim.x * blockDim.x) {
        uint4 v = x[i];
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
    }
    sink[index] = sum.x ^ sum.y ^ sum.z ^ sum.w;
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    size_t bytes = std::stoull(argv[1]);
    if (!bytes || bytes % sizeof(uint4)) return 2;
    int sm;
    check(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0));
    int blocks = 8 * sm;
    uint4* x;
    unsigned* sink;
    check(cudaMalloc(&x, bytes));
    check(cudaMalloc(&sink, blocks * 256 * sizeof(unsigned)));
    size_t n = bytes / sizeof(uint4);
    initialize<<<blocks,256>>>(x, n);
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    for (int i=0; i<100; ++i) read_all<<<blocks,256>>>(x, sink, n);
    check(cudaDeviceSynchronize());
    std::printf("{\"bytes\":%zu,\"sm\":%d,\"ms_per_pass\":[", bytes, sm);
    for (int i=0; i<21; ++i) {
        check(cudaEventRecord(start));
        for (int j=0; j<15; ++j) read_all<<<blocks,256>>>(x, sink, n);
        check(cudaEventRecord(end));
        check(cudaEventSynchronize(end));
        float ms;
        check(cudaEventElapsedTime(&ms, start, end));
        std::printf("%s%.8f", i ? "," : "", ms / 15);
    }
    std::puts("]}");
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
    check(cudaFree(x));
    check(cudaFree(sink));
}
