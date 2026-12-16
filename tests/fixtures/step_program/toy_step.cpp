// A step program shared object for the muxrt/step_abi.h worker tests. It needs no device code:
// it takes its state block from the grant, never touches it, and computes on the host.
//
// The "model" file only has to exist with the declared size. Options: {"vocab": V, "state_mib": M}.
// Logits of a position are a fixed function of the sequence so far; greedy is their argmax.
#include <muxrt/step_abi.h>
#ifdef TOY_CUDA_WORKSPACE
#include "workspace.hpp"
#include <muxrt/cuda_step_device.h>
#endif

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {
int option(const char* json, const char* key, int fallback) {
    const std::string needle = std::string("\"") + key + "\":";
    const char* at = std::strstr(json, needle.c_str());
    return at ? std::atoi(at + needle.size()) : fallback;
}
int fail(char* err, size_t len, const char* message) {
    std::snprintf(err, len, "%s", message);
    return 1;
}
} // namespace

struct muxrt_step {
    const muxrt_step_memory* memory;
    void* state;
    int vocab;
    std::vector<int32_t> seq;
#ifdef TOY_CUDA_WORKSPACE
    WorkspaceTest test{};
    std::string cleanup_path{};
#endif
};

extern "C" {
#ifdef TOY_CUDA_WORKSPACE
__attribute__((visibility("default"))) muxrt_step* muxrt_step_create_cuda_v1(
    const char* path, const char* options, const muxrt_step_memory* memory,
    const muxrt_cuda_device_v1* device, char* err, size_t len) {
    cudaDeviceProp props{};
    if (!device || cudaGetDeviceProperties(&props, device->ordinal) != cudaSuccess ||
        device->major != props.major || device->minor != props.minor ||
        device->sms != props.multiProcessorCount || device->warp_size != props.warpSize ||
        device->global_bytes != props.totalGlobalMem || device->l2_bytes != uint64_t(props.l2CacheSize) ||
        device->threads_per_sm != props.maxThreadsPerMultiProcessor ||
        device->registers_per_sm != props.regsPerMultiprocessor ||
        device->shared_bytes_per_sm != props.sharedMemPerMultiprocessor ||
        device->memory_bus_bits != props.memoryBusWidth || device->driver_version <= 0 ||
        device->runtime_version <= 0 || option(options, "min_sms", 1) > device->sms) {
        fail(err, len, "incompatible CUDA device");
        return nullptr;
    }
    return muxrt_step_create(path, options, memory, err, len);
}

__attribute__((visibility("default"))) int muxrt_step_bind_cuda_workspace_v1(
    muxrt_step* step, const muxrt_cuda_workspace_v1* workspace, char* err, size_t len) {
    if (!step->cleanup_path.empty() || step->memory->free_bytes(step->memory->ctx) < 8192)
        return fail(err, len, "insufficient test scratch");
    step->test.table = workspace;
    return 0;
}
#endif
__attribute__((visibility("default"))) int muxrt_step_abi(void) { return MUXRT_STEP_ABI; }

__attribute__((visibility("default"))) muxrt_step* muxrt_step_create(const char* model_path, const char* options,
                                                                     const muxrt_step_memory* memory, char* err,
                                                                     size_t errlen) {
    if (FILE* f = std::fopen(model_path, "rb")) {
        std::fclose(f);
    } else {
        fail(err, errlen, "cannot open model");
        return nullptr;
    }
    const uint64_t state = uint64_t(option(options, "state_mib", 1)) << 20;
    if (state > memory->free_bytes(memory->ctx)) {
        fail(err, errlen, "state does not fit the grant");
        return nullptr;
    }
    // A scratch block proves give() hands memory back to the grant.
    void* scratch = memory->take(memory->ctx, 4096, "toy scratch");
    if (!scratch || memory->give(memory->ctx, scratch) != 0) {
        fail(err, errlen, "grant refused the scratch block");
        return nullptr;
    }
    void* block = memory->take(memory->ctx, state, "toy state");
    if (!block) {
        fail(err, errlen, "grant refused the state block");
        return nullptr;
    }
    auto* result = new muxrt_step{memory, block, option(options, "vocab", 97), {}};
#ifdef TOY_CUDA_WORKSPACE
    if (option(options, "reject_binding", 0)) result->cleanup_path = std::string(model_path) + ".cleaned";
#endif
    return result;
}

__attribute__((visibility("default"))) int muxrt_step_vocab(muxrt_step* step) { return step->vocab; }

__attribute__((visibility("default"))) int muxrt_step_process(muxrt_step* step, const int32_t* tokens, int64_t n,
                                                              char* err, size_t errlen) {
    if (n <= 0) return fail(err, errlen, "empty step");
#ifdef TOY_CUDA_WORKSPACE
    try {
        step->test.run(*step->memory, step->state, 1 + step->seq.size() % 128);
    } catch (const std::exception& e) {
        return fail(err, errlen, e.what());
    }
#endif
    step->seq.insert(step->seq.end(), tokens, tokens + n);
    return 0;
}

__attribute__((visibility("default"))) int muxrt_step_logits(muxrt_step* step, float* out, size_t count, char* err,
                                                             size_t errlen) {
    if (step->seq.empty()) return fail(err, errlen, "nothing processed");
    if (count != size_t(step->vocab)) return fail(err, errlen, "wrong logits size");
    uint64_t h = 1469598103934665603ull;
    for (auto t : step->seq) h = (h ^ uint64_t(t)) * 1099511628211ull;
    for (size_t i = 0; i < count; ++i) out[i] = float((h + i * 2654435761ull) % 1000) / 100.0f;
    return 0;
}

__attribute__((visibility("default"))) int32_t muxrt_step_greedy(muxrt_step* step, char* err, size_t errlen) {
    std::vector<float> row(size_t(step->vocab));
    if (muxrt_step_logits(step, row.data(), row.size(), err, errlen) != 0) return -1;
    size_t best = 0;
    for (size_t i = 1; i < row.size(); ++i)
        if (row[i] > row[best]) best = i;
    return int32_t(best);
}

__attribute__((visibility("default"))) int muxrt_step_reset(muxrt_step* step, char*, size_t) {
    step->seq.clear();
    return 0;
}

__attribute__((visibility("default"))) void muxrt_step_destroy(muxrt_step* step) {
    const auto rc = step->memory->give(step->memory->ctx, step->state);
#ifdef TOY_CUDA_WORKSPACE
    assert(rc == 0);
    if (!step->cleanup_path.empty()) {
        if (FILE* f = std::fopen(step->cleanup_path.c_str(), "wb")) std::fclose(f);
    }
#else
    (void) rc;
#endif
    delete step;
}
}
