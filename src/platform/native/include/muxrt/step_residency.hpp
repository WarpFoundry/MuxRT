#pragma once
#include <muxrt/step_snapshot_abi.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace muxrt {
// Single worker, one execution turn at a time. The scheduler chooses logical
// sessions. Only the step program sees the physical slots assigned below.
class StepResidency {
    static constexpr uint32_t none = UINT32_MAX;
    struct State {
        uint32_t slot = none;
        uint64_t turn = 0;
        std::unique_ptr<unsigned char[]> image;
        bool restored = false;
    };
    muxrt_step* step;
    const muxrt_step_batch_api_v1& batch;
    const muxrt_step_snapshot_api_v1& api;
    std::vector<State> sessions;
    std::vector<uint32_t> owners;
    uint64_t turn = 0;

    uint32_t make_room() {
        uint32_t victim = none;
        for (uint32_t slot = 0; slot < owners.size(); ++slot) {
            auto id = owners[slot];
            if (id == none) return slot;
            if (sessions[id].turn != turn &&
                (victim == none || sessions[id].turn < sessions[victim].turn)) victim = id;
        }
        if (victim == none) throw std::logic_error("no evictable step slot");
        auto& old = sessions[victim];
        auto image = std::unique_ptr<unsigned char[]>(new unsigned char[api.bytes]);
        char err[512] = {};
        if (api.save(step, old.slot, image.get(), api.bytes, err, sizeof err))
            throw std::runtime_error(std::string("step save: ") + err);
        // Publish only a complete image. A failed save must never retire the victim.
        const auto slot = old.slot;
        old.image = std::move(image);
        batch.release(step, slot);
        old.slot = none;
        owners[slot] = none;
        return slot;
    }

public:
    StepResidency(muxrt_step* step, const muxrt_step_batch_api_v1& batch,
                  const muxrt_step_snapshot_api_v1& api, uint32_t count)
        : step(step), batch(batch), api(api), sessions(count), owners(batch.slots, none) {}

    void bind(muxrt_step_row_v1* rows, size_t n) {
        if (n > owners.size()) throw std::invalid_argument("batch exceeds physical step slots");
        ++turn;
        // Protect every participant before choosing a victim, including peers
        // appearing later in a permuted batch.
        for (size_t i = 0; i < n; ++i) {
            auto& state = sessions.at(rows[i].slot);
            if (state.turn == turn) throw std::invalid_argument("duplicate step slot");
            state.turn = turn;
            state.restored = false;
        }
        for (size_t i = 0; i < n; ++i) {
            auto id = rows[i].slot;
            auto& state = sessions[id];
            if (state.slot == none) {
                state.slot = make_room();
                owners[state.slot] = id;
                if (state.image) {
                    char err[512] = {};
                    if (api.restore(step, state.slot, state.image.get(), api.bytes, err, sizeof err))
                        throw std::runtime_error(std::string("step restore: ") + err);
                    state.image.reset();
                    state.restored = true;
                }
            }
            rows[i].slot = state.slot;
        }
    }

    void release(uint32_t id) {
        auto& state = sessions[id];
        if (state.slot != none) {
            batch.release(step, state.slot);
            owners[state.slot] = none;
        }
        state = {};
    }
    size_t image_bytes() const { return api.bytes; }
    size_t restored_bytes(uint32_t id) const { return sessions[id].restored ? api.bytes : 0; }
};
} // namespace muxrt
