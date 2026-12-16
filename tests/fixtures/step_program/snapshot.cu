// Exercise transfer sizes using real CUDA allocations. Each input token
// contributes a MiB of distinct state, up to 16 MiB per physical slot.
#include "toy_step.cpp"
#include <muxrt/step_snapshot_abi.h>
#include <cassert>

namespace {
constexpr unsigned slots = 3, mib = 1u<<20, capacity = 16*mib;
size_t sizes[slots]{};
unsigned tags[slots]{};

unsigned char* address(muxrt_step* step, unsigned slot) {
    return static_cast<unsigned char*>(step->state) + slot*capacity;
}

int process(muxrt_step* step, muxrt_step_row_v1* rows, size_t n, char* err, size_t len) {
    for (size_t i=0; i<n; ++i) {
        auto& r = rows[i];
        auto slot = r.slot;
        auto* data = address(step, slot);
        assert(r.prefill == (sizes[slot] == 0));
        if (!r.prefill) {
            // Verify every byte outside the measured transfer callbacks.
            std::vector<unsigned char> image(sizes[slot]);
            auto rc = cudaMemcpy(image.data(), data, image.size(), cudaMemcpyDeviceToHost);
            if (rc != cudaSuccess) return fail(err, len, cudaGetErrorString(rc));
            for (size_t j=0; j<image.size(); ++j) assert(image[j] == tags[slot]+j/mib);
        } else {
            tags[slot] = r.tokens[0];
        }
        for (unsigned j=0; j<r.count && sizes[slot]<capacity; ++j) {
            auto rc = cudaMemset(data+sizes[slot], tags[slot]+sizes[slot]/mib, mib);
            if (rc != cudaSuccess) return fail(err, len, cudaGetErrorString(rc));
            sizes[slot] += mib;
        }
        r.greedy = tags[slot];
    }
    return 0;
}

void release(muxrt_step*, uint32_t slot) { sizes[slot] = 0; }

int save(muxrt_step* step, uint32_t slot, void* dst, size_t bytes, char* err, size_t len) {
    assert(bytes == sizes[slot]);
    auto rc = cudaMemcpy(dst, address(step, slot), bytes, cudaMemcpyDeviceToHost);
    return rc == cudaSuccess ? 0 : fail(err, len, cudaGetErrorString(rc));
}

int restore(muxrt_step* step, uint32_t slot, const void* src, size_t bytes, char* err, size_t len) {
    assert(!sizes[slot] && bytes <= capacity);
    auto rc = cudaMemcpy(address(step, slot), src, bytes, cudaMemcpyHostToDevice);
    if (rc != cudaSuccess) return fail(err, len, cudaGetErrorString(rc));
    sizes[slot] = bytes;
    tags[slot] = *static_cast<const unsigned char*>(src);
    return 0;
}
} // namespace

extern "C" __attribute__((visibility("default")))
const muxrt_step_batch_api_v1* muxrt_step_batch_v1(muxrt_step*) {
    static const muxrt_step_batch_api_v1 api{slots, process, release};
    return &api;
}

extern "C" __attribute__((visibility("default")))
const muxrt_step_snapshot_api_v1* muxrt_step_snapshot_v1(muxrt_step*) {
    static const muxrt_step_snapshot_api_v1 api{capacity, save, restore};
    return &api;
}

extern "C" __attribute__((visibility("default")))
size_t muxrt_step_snapshot_size_v1(muxrt_step*, uint32_t slot) {
    if (tags[slot] == 91) return capacity+1;
    if (tags[slot] == 92) return 0;
    return sizes[slot];
}
