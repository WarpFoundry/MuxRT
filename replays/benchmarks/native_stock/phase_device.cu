// Run with the same visible device as the single-GPU phase benchmark.
#include <cuda_runtime.h>
#include <cstdio>

int main() {
    cudaDeviceProp p{};
    int khz = 0, driver = 0;
    if (cudaGetDeviceProperties(&p, 0) != cudaSuccess ||
        cudaDeviceGetAttribute(&khz, cudaDevAttrMemoryClockRate, 0) != cudaSuccess ||
        cudaDriverGetVersion(&driver) != cudaSuccess) return 1;
    std::printf("%s sm%d%d, CUDA driver API %d\n"
                "%d SM, %d threads/SM, %d registers/SM, %zu shared bytes/SM\n"
                "%d L2 bytes, %zu global bytes, %d bit bus, %d kHz memory clock\n",
                p.name, p.major, p.minor, driver, p.multiProcessorCount,
                p.maxThreadsPerMultiProcessor, p.regsPerMultiprocessor,
                p.sharedMemPerMultiprocessor, p.l2CacheSize, p.totalGlobalMem,
                p.memoryBusWidth, khz);
}
