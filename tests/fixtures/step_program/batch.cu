// Same model as the scalar fixture. One GPU launch for all selected sequences.
#include "toy_step.cpp"
#include <muxrt/step_snapshot_abi.h>
#include <cassert>

namespace {
constexpr unsigned slots = 3, vocab = 97;
struct Input {
    unsigned slot, count, fresh;
    int32_t tokens[16];
};
struct Batch { Input rows[slots]; };
struct State {
    uint64_t hash[slots];
    float logits[slots][vocab];
};
bool live[slots]{};

__global__ void process_rows(State* state, Batch batch) {
    const auto& row = batch.rows[blockIdx.x];
    __shared__ uint64_t hash;
    if (!threadIdx.x) {
        uint64_t h = row.fresh ? 1469598103934665603ull : state->hash[row.slot];
        for (unsigned j=0; j<row.count; ++j) h = (h ^ uint64_t(row.tokens[j])) * 1099511628211ull;
        state->hash[row.slot] = hash = h;
    }
    __syncthreads();
    const auto i = threadIdx.x;
    state->logits[blockIdx.x][i] = float((hash + i*2654435761ull) % 1000) / 100.f;
}

int process(muxrt_step* step, muxrt_step_row_v1* rows, size_t n, char* err, size_t len) {
    assert(n && n <= slots && step->vocab == int(vocab));
    Batch batch{};
    for (size_t i=0; i<n; ++i) {
        auto& r = rows[i];
        assert(r.slot < slots && r.count && r.count <= 16 && r.bucket == (r.count == 1 ? 1u : 16u));
        assert(bool(r.prefill) != live[r.slot]);
        live[r.slot] = true;
        auto& item = batch.rows[i];
        item = {r.slot, r.count, r.prefill, {}};
        memcpy(item.tokens, r.tokens, r.count*sizeof(int32_t));
        if (r.prefill && r.tokens[0] == 94) assert(n == 2 && !rows[1].prefill);
        if (r.prefill && r.tokens[0] == 95) return fail(err, len, "batch failure");
        if (r.prefill && r.tokens[0] == 96) std::strcpy(r.error, "row failure");
    }
    auto* device = static_cast<State*>(step->state);
    process_rows<<<n,vocab>>>(device, batch);
    State result{};
    auto rc = cudaMemcpy(&result, device, sizeof(result), cudaMemcpyDeviceToHost);
    if (rc != cudaSuccess) return fail(err, len, cudaGetErrorString(rc));
    for (size_t i=0; i<n; ++i) {
        auto& r = rows[i];
        auto* scores = result.logits[i];
        if (r.logits) memcpy(r.logits, scores, vocab*sizeof(float));
        if (r.need_greedy) {
            r.greedy = 0;
            for (unsigned t=1; t<vocab; ++t) if (scores[t] > scores[r.greedy]) r.greedy = t;
        }
    }
    return 0;
}

void release(muxrt_step*, uint32_t slot) {
    assert(slot < slots);
    live[slot] = false;
}
} // namespace

extern "C" __attribute__((visibility("default")))
const muxrt_step_batch_api_v1* muxrt_step_batch_v1(muxrt_step*) {
    static const muxrt_step_batch_api_v1 api{slots, process, release};
    return &api;
}

namespace {
bool injected(const void* image, unsigned first) {
    uint64_t hash;
    memcpy(&hash, image, sizeof(hash));
    return hash == (1469598103934665603ull ^ first) * 1099511628211ull;
}

int save_state(muxrt_step* step, uint32_t slot, void* dst, size_t bytes, char* err, size_t len) {
    assert(live[slot] && bytes == sizeof(uint64_t));
    auto* state = static_cast<State*>(step->state);
    auto rc = cudaMemcpy(dst, &state->hash[slot], bytes, cudaMemcpyDeviceToHost);
    if (rc != cudaSuccess) return fail(err, len, cudaGetErrorString(rc));
    return injected(dst, 92) ? fail(err, len, "save refused") : 0;
}

int restore_state(muxrt_step* step, uint32_t slot, const void* src, size_t bytes, char* err, size_t len) {
    assert(!live[slot] && bytes == sizeof(uint64_t));
    auto* state = static_cast<State*>(step->state);
    if (injected(src, 93)) return fail(err, len, "restore refused");
    auto rc = cudaMemcpy(&state->hash[slot], src, bytes, cudaMemcpyHostToDevice);
    if (rc != cudaSuccess) return fail(err, len, cudaGetErrorString(rc));
    live[slot] = true;
    return 0;
}
} // namespace

extern "C" __attribute__((visibility("default")))
const muxrt_step_snapshot_api_v1* muxrt_step_snapshot_v1(muxrt_step*) {
    static const muxrt_step_snapshot_api_v1 api{sizeof(uint64_t), save_state, restore_state};
    return &api;
}
