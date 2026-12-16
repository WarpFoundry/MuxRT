// Exercise both graph transfers and the same graph with pinning unavailable.
#include <muxrt/cuda_graph.cuh>
#include <cassert>

static unsigned allocations;
static bool fail_pin;

extern "C" cudaError_t __real_cudaMallocHost(void**, size_t);
extern "C" cudaError_t __wrap_cudaMallocHost(void** slot, size_t bytes) {
    ++allocations;
    if (fail_pin) return cudaErrorMemoryAllocation;
    return __real_cudaMallocHost(slot, bytes);
}

__global__ void sum(const int* in, int* out) {
    *out = in[0] + in[1];
}

template<class Call>
static void reject(Call call) {
    try {
        call();
        assert(false);
    } catch (const std::logic_error&) {}
}

int main() {
    int* device;
    if (cudaMalloc(&device, 4*sizeof(int)) != cudaSuccess) return 1;
    for (bool fail : {false, true}) {
        fail_pin = fail;
        allocations = 0;
        muxrt::cuda::CapturedGraph graph;
        int captures = 0;
        auto launch = [&] {
            ++captures;
            sum<<<1,1,0,cudaStreamPerThread>>>(device, device+2);
        };
        int result[2]{};
        int input[2][2] = {{7,4},{9,8}};
        auto run = [&](int index) {
            graph.run_to_host(launch, device+2, result+index, sizeof(int),
                              {device,input[index],sizeof(input[index])});
        };
        run(0);
        run(1);
        assert(result[0]==11 && result[1]==17);
        reject([&] { graph.run(launch); });
        reject([&] { graph.run_to_host(launch,device+2,result,sizeof(int)); });
        reject([&] { graph.run_to_host(launch,device+3,result,sizeof(int),
                                       {device,input,sizeof(input[0])}); });
        reject([&] { graph.run_to_host(launch,device+2,result,sizeof(result),
                                       {device,input,sizeof(input[0])}); });
        reject([&] { graph.run_to_host(launch,device+2,result,sizeof(int),
                                       {device+1,input,sizeof(input[0])}); });
        input[0][0] = 19;
        run(0);
        assert(captures==1 && allocations==1 && result[0]==23 && result[1]==17);
        muxrt::cuda::CapturedGraph read;
        read.run_to_host(launch,device+2,result,sizeof(int));
        assert(captures==2 && allocations==2 && result[0]==23);
    }
    return cudaFree(device)!=cudaSuccess;
}
