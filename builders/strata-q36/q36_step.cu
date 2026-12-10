// Step program for Qwen3.6-35B-A3B GGUF built from Strata's q36 engine (format muxrt.step.cuda-so, ABI 1).
//
// The engine source is compiled into this object unchanged. Its fatal paths call exit(); here they throw, and the
// entry points turn the exception into an error message. Every cudaMalloc / cudaFree / cudaMemGetInfo of the engine
// and of Strata's static libraries is redirected at link time (build.sh: --wrap) to the worker's fixed grant, so the
// engine's own free-memory rules (chunk size, expert placement) see the grant instead of the whole device.
// Library-internal allocations of cuBLAS stay outside the grant and are covered by the worker's outside_pool_mib.

// Every header the engine includes, before exit() is redefined.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/family_layout.hpp"
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/q36_prompt_route.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/moe_fused.hpp"
#include "strata/prefill/fused_tile_rule.hpp"
#include "strata/prefill/own_only_switches.hpp"
#include "strata/prefill/moe_fused_q36.hpp"
#include "strata/prefill/mmq_ids_margin.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/qwen35/context_fit.hpp"
#include "strata/qwen35/engine.hpp"
#include "strata/qwen35/sampling.hpp"
#include "strata/qwen35/expert_info.hpp"
#include "q36_kernels.cuh"
#if defined(STRATA_Q36_CPU_POOL)
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#endif

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <vector>

#include <muxrt/step_abi.h>

namespace {
struct FatalExit : std::runtime_error {
    explicit FatalExit(int code) : std::runtime_error("engine stopped with code " + std::to_string(code)) {}
};
} // namespace

[[noreturn]] void muxrt_fatal_exit(int code) { throw FatalExit(code); }
namespace std {
[[noreturn]] inline void muxrt_fatal_exit(int code) { ::muxrt_fatal_exit(code); }
} // namespace std

#define exit(code) muxrt_fatal_exit(code)
#include "q36_engine.cu"
#undef exit

// ------------------------------------------------------------------------------------------------ the fixed grant
namespace {
const muxrt_step_memory* g_memory = nullptr;
} // namespace

extern "C" {
cudaError_t __real_cudaFree(void* p);
cudaError_t __real_cudaMalloc(void** p, size_t bytes);
cudaError_t __real_cudaMemGetInfo(size_t* free_bytes, size_t* total_bytes);

cudaError_t __wrap_cudaMalloc(void** p, size_t bytes) {
    if (!g_memory) return __real_cudaMalloc(p, bytes);
    *p = g_memory->take(g_memory->ctx, bytes, "strata-q36");
    return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}

cudaError_t __wrap_cudaFree(void* p) {
    // cudaFree(nullptr) keeps its meaning (context set-up); blocks of the grant go back after pending work.
    if (!g_memory || !p) return __real_cudaFree(p);
    const cudaError_t sync = cudaDeviceSynchronize();
    if (sync != cudaSuccess) return sync;
    if (g_memory->give(g_memory->ctx, p) == 0) return cudaSuccess;
    return __real_cudaFree(p);
}

cudaError_t __wrap_cudaMemGetInfo(size_t* free_bytes, size_t* total_bytes) {
    if (!g_memory) return __real_cudaMemGetInfo(free_bytes, total_bytes);
    *free_bytes = (size_t) g_memory->free_bytes(g_memory->ctx);
    *total_bytes = (size_t) g_memory->grant_bytes(g_memory->ctx);
    return cudaSuccess;
}
}

// ------------------------------------------------------------------------------------------------ the program
struct muxrt_step {
    Model model;
    Engine engine;   // declared after the model: it points into it
    std::vector<float> logits;
};

namespace {

void put_error(char* err, size_t len, const std::string& msg) {
    if (!err || len == 0) return;
    std::snprintf(err, len, "%s", msg.c_str());
}

template <class F> int guarded(char* err, size_t len, F&& f) {
    try {
        f();
        return 0;
    } catch (const std::exception& e) {
        put_error(err, len, e.what());
    } catch (...) {
        put_error(err, len, "unknown failure");
    }
    return 1;
}

// Builder tunables from program.json's options: {"ctx": N, "chunk": N (0 = the engine's rule)}.
int option_int(const std::string& json, const char* key, int fallback) {
    const std::string k = std::string("\"") + key + "\"";
    const auto at = json.find(k);
    if (at == std::string::npos) return fallback;
    const auto colon = json.find(':', at + k.size());
    if (colon == std::string::npos) return fallback;
    return std::atoi(json.c_str() + colon + 1);
}

// The engine entry's own chunk rule (strata::qwen35::run, single session, every expert placed by free memory).
int auto_chunk(const Model& m, int ctx) {
    size_t fr = 0, tot = 0, experts = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    for (const Layer& L : m.layers) experts += L.stride * (size_t) m.g.n_expert;
    const size_t fr_raw = fr;
    size_t packed = 0;
    for (const auto& pk : m.packed) packed += std::get<2>(pk);
    fr += packed;
    const double GiB = (double) (1ull << 30);
    const bool fits = (double) experts + 1.1 * GiB <= (double) fr;
    int chunk = fits ? 512 : 2048;
    if (fits) {
        const double kv_one = 45056.0, kv_shared = 5120.0;
        const double sess_extra = std::max(0.0, (double) ctx * (kv_one + kv_shared) - 8192.0 * (kv_one + kv_shared));
        for (int c : {4096, 2048, 1024})
            if ((double) experts + 2.75 * GiB + (double) (c - 512) * 0.5 * 1048576.0 + sess_extra <= (double) fr_raw) {
                chunk = c;
                break;
            }
    } else {
        const double fr_gib = (double) fr / GiB;
        chunk = fr_gib >= 7.5 ? 2048 : fr_gib >= 5.5 ? 1024 : 512;
    }
    if (const char* cv = std::getenv("STRATA_Q36_CHUNK")) chunk = std::max(256, std::min(4096, std::atoi(cv)));
    return chunk;
}

void set_default_env() {
    setenv("CUDA_MODULE_LOADING", "EAGER", 0);
    setenv("STRATA_Q8_PACKED", "1", 0);
    setenv("STRATA_MMQ_KQ", "1", 0);
    for (const char* v : strata::prefill::q36_entry_switches(MMQ::built())) setenv(v, "1", 0);
    const int pf_now = strata::prefill::fused_tile::pf_env(std::getenv("STRATA_PF_FUSED"));
    if (pf_now < 0 && strata::prefill::fused_tile::q36_start_env(MMQ::built(), pf_now) == 1)
        setenv("STRATA_PF_FUSED", "1", 1);
}

} // namespace

extern "C" {

__attribute__((visibility("default"))) int muxrt_step_abi(void) { return MUXRT_STEP_ABI; }

__attribute__((visibility("default"))) muxrt_step* muxrt_step_create(const char* model_path, const char* options_json,
                                                                     const muxrt_step_memory* memory, char* err,
                                                                     size_t errlen) {
    if (!model_path || !memory || !memory->take || !memory->give || !memory->free_bytes || !memory->grant_bytes) {
        put_error(err, errlen, "muxrt_step_create needs a model path and the grant callbacks");
        return nullptr;
    }
    g_memory = memory;
    const std::string options = options_json ? options_json : "{}";
    // Held for the life of the worker: the engine keeps device blocks and graphs that end with the process.
    auto* step = new muxrt_step();
    const int rc = guarded(err, errlen, [&] {
        set_default_env();
        const int ctx = option_int(options, "ctx", 32768);
        int chunk = option_int(options, "chunk", 0);
        if (ctx < 256 || chunk < 0 || chunk > 4096) throw std::runtime_error("bad ctx / chunk option");
        std::string msg;
        if (!load(model_path, step->model, msg, false)) throw std::runtime_error(msg);
        Engine& E = step->engine;
        E.use_graph = true;
        if (chunk == 0) chunk = auto_chunk(step->model, ctx);
        E.init(step->model, ctx, chunk, 0, false);
        if (!place_experts(step->model, E, -1.0, 0, 128, 0, msg)) throw std::runtime_error(msg);
        E.expert_info = strata::qwen35::expert_info(step->model.layers, step->model.g.n_expert);
        E.reset();
        E.mtp_d = 0;
        E.draft_n = 0;
        E.bmtp = false;
        E.warmup();
        std::fprintf(stderr, "strata-q36 step: ctx %d, chunk %d, hybrid %d\n", ctx, chunk, (int) step->model.hybrid);
    });
    if (rc != 0) return nullptr;   // the partial engine is left to the process exit, as its blocks are in the grant
    return step;
}

__attribute__((visibility("default"))) int muxrt_step_vocab(muxrt_step* step) { return (int) step->model.g.n_vocab; }

__attribute__((visibility("default"))) int muxrt_step_process(muxrt_step* step, const int32_t* tokens, int64_t n,
                                                              char* err, size_t errlen) {
    return guarded(err, errlen, [&] {
        if (n <= 0) throw std::runtime_error("process needs at least one token");
        for (int64_t i = 0; i < n; ++i)
            if (tokens[i] < 0 || tokens[i] >= (int32_t) step->model.g.n_vocab)
                throw std::runtime_error("token id out of the vocabulary");
        if (step->engine.pos + n > step->engine.ctx) throw std::runtime_error("sequence exceeds the context");
        step->engine.process(tokens, n, [](int64_t) {});
    });
}

__attribute__((visibility("default"))) int32_t muxrt_step_greedy(muxrt_step* step, char* err, size_t errlen) {
    int32_t pick = -1;
    if (guarded(err, errlen, [&] { pick = step->engine.greedy(); }) != 0) return -1;
    return pick;
}

__attribute__((visibility("default"))) int muxrt_step_logits(muxrt_step* step, float* out, size_t count, char* err,
                                                             size_t errlen) {
    return guarded(err, errlen, [&] {
        if (count != (size_t) step->model.g.n_vocab) throw std::runtime_error("logits count is not the vocabulary");
        step->engine.host_logits(step->logits);
        std::memcpy(out, step->logits.data(), count * sizeof(float));
    });
}

__attribute__((visibility("default"))) int muxrt_step_reset(muxrt_step* step, char* err, size_t errlen) {
    return guarded(err, errlen, [&] { step->engine.reset(); });
}

__attribute__((visibility("default"))) void muxrt_step_destroy(muxrt_step*) {
    // The worker exits after this; the engine's device blocks belong to the grant and end with it.
}

} // extern "C"
