// Exercise real file transfers, including hosts that cannot pin staging pages.
#include <muxrt/weight_upload.cuh>
#include <cassert>

namespace fs = std::filesystem;
using muxrt::cuda::upload::Ranges;
using muxrt::cuda::upload::checked;

static size_t staging;
static bool fail_pin;
extern "C" cudaError_t __real_cudaMallocHost(void**, size_t);
extern "C" cudaError_t __wrap_cudaMallocHost(void** slot, size_t bytes) {
    staging += bytes;
    if (fail_pin) return cudaErrorMemoryAllocation;
    return __real_cudaMallocHost(slot, bytes);
}

template<class Exception, class Call>
static void reject(Call call) {
    try {
        call();
        assert(false);
    } catch (const Exception&) {}
}

int main(int argc, char** argv) {
    assert(argc == 2);
    auto a = fs::path(argv[1])/"a.bin", b = fs::path(argv[1])/"b.bin";
    assert(!fs::exists(a) && !fs::exists(b));
    std::ofstream(a, std::ios::binary) << "01abcdefghijk";
    std::ofstream(b, std::ios::binary) << "XYZ";
    char* device = nullptr;
    checked(cudaMalloc(&device, 16));
    for (bool fail : {false, true}) {
        fail_pin = fail;
        staging = 0;
        Ranges ranges(3);
        ranges.add(b, 0, 3, 1);
        ranges.add(a, 2, 11, 5);
        checked(cudaMemsetAsync(device, '.', 16));
        ranges.copy_to(device, 16);
        assert(staging == 12);
        std::string bytes(16, ' ');
        checked(cudaMemcpy(bytes.data(), device, 16, cudaMemcpyDeviceToHost));
        assert(bytes == ".XYZ.abcdefghijk");
        Ranges ordered(3);
        ordered.add(a, 2, 11);
        std::string seen;
        ordered.visit([&](size_t dest, const char* data, size_t size) {
            assert(dest == seen.size());
            seen.append(data, size);
        });
        assert(seen == "abcdefghijk" && staging == 12);
        reject<std::invalid_argument>([&] { ranges.copy_to(device, 15); });
        ranges.add(a, 0, 2, 3);
        reject<std::invalid_argument>([&] { ranges.copy_to(device, 16); });
        assert(staging == 12);
        reject<std::invalid_argument>([&] { ranges.add(a, SIZE_MAX, 2); });
        reject<std::invalid_argument>([&] { ranges.add(a, 0, 2, SIZE_MAX); });
        Ranges short_file(3);
        short_file.add(a, 0, 14);
        reject<std::runtime_error>([&] { short_file.copy_to(device, 16); });
    }
    checked(cudaFree(device));
}
