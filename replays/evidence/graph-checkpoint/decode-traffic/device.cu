#include <cuda_runtime.h>
#include <cstdio>
int main(){
    int memory,bus,cache,limit,window;
    if(cudaDeviceGetAttribute(&memory,cudaDevAttrMemoryClockRate,0)!=cudaSuccess ||
       cudaDeviceGetAttribute(&bus,cudaDevAttrGlobalMemoryBusWidth,0)!=cudaSuccess ||
       cudaDeviceGetAttribute(&cache,cudaDevAttrL2CacheSize,0)!=cudaSuccess ||
       cudaDeviceGetAttribute(&limit,cudaDevAttrMaxPersistingL2CacheSize,0)!=cudaSuccess ||
       cudaDeviceGetAttribute(&window,cudaDevAttrMaxAccessPolicyWindowSize,0)!=cudaSuccess) return 1;
    printf("{\"clock_khz\":%d,\"bus_bits\":%d,\"l2_bytes\":%d,\"max_persist_bytes\":%d,\"max_window_bytes\":%d}\n",memory,bus,cache,limit,window);
}
