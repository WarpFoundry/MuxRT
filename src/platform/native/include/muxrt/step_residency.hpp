#pragma once
#include <muxrt/step_snapshot_abi.h>
#include <chrono>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace muxrt {
// Single worker, one execution turn at a time. The scheduler chooses logical
// sessions. Only the step program sees the physical slots assigned below.
class StepResidency {
public:
    struct Transfers {
        size_t saved = 0, restored = 0;
        double save_ms = 0, restore_ms = 0;
    };

private:
    using Clock = std::chrono::steady_clock;
    static double elapsed(Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    static constexpr uint32_t none = UINT32_MAX;
    struct State {
        uint32_t slot = none;
        uint64_t turn = 0;
        std::unique_ptr<unsigned char[]> image;
        size_t image_size = 0;
        Transfers transfers;
    };
    muxrt_step* step;
    const muxrt_step_batch_api_v1& batch;
    const muxrt_step_snapshot_api_v1& api;
    decltype(&muxrt_step_snapshot_size_v1) live_size;
    std::vector<State> sessions;
    std::vector<uint32_t> owners;
    uint64_t turn = 0;

    uint32_t make_room(Transfers& transfers) {
        for (uint32_t slot = 0; slot < owners.size(); ++slot)
            if (owners[slot] == none) return slot;

        uint32_t victim = none;
        size_t bytes = 0;
        for (auto id : owners) {
            const auto& state = sessions[id];
            if (state.turn == turn) continue;
            const auto size = live_size ? live_size(step, state.slot) : api.bytes;
            if (!size || size > api.bytes) continue;
            if (victim == none || size < bytes ||
                (size == bytes && state.turn < sessions[victim].turn)) {
                victim = id;
                bytes = size;
            }
        }
        if (victim == none) throw std::runtime_error("no valid step snapshot fits the grant");
        auto& old = sessions[victim];
        const auto start = Clock::now();
        auto image = std::unique_ptr<unsigned char[]>(new unsigned char[bytes]);
        char err[512] = {};
        if (api.save(step, old.slot, image.get(), bytes, err, sizeof err))
            throw std::runtime_error(std::string("step save: ") + err);
        // Publish only a complete image. A failed save must never retire the victim.
        const auto slot = old.slot;
        old.image = std::move(image);
        old.image_size = bytes;
        batch.release(step, slot);
        old.slot = none;
        owners[slot] = none;
        transfers.saved = bytes;
        transfers.save_ms = elapsed(start);
        return slot;
    }

public:
    StepResidency(muxrt_step* step, const muxrt_step_batch_api_v1& batch,
                  const muxrt_step_snapshot_api_v1& api, uint32_t count,
                  decltype(&muxrt_step_snapshot_size_v1) size = nullptr)
        : step(step), batch(batch), api(api), live_size(size), sessions(count), owners(batch.slots, none) {}

    void bind(muxrt_step_row_v1* rows, size_t n) {
        if (n > owners.size()) throw std::invalid_argument("batch exceeds physical step slots");
        ++turn;
        // Protect every participant before choosing a victim, including peers
        // appearing later in a permuted batch.
        for (size_t i = 0; i < n; ++i) {
            auto& state = sessions.at(rows[i].slot);
            if (state.turn == turn) throw std::invalid_argument("duplicate step slot");
            state.turn = turn;
            state.transfers = {};
        }
        for (size_t i = 0; i < n; ++i) {
            auto id = rows[i].slot;
            auto& state = sessions[id];
            if (state.slot == none) {
                state.slot = make_room(state.transfers);
                owners[state.slot] = id;
                if (state.image) {
                    const auto start = Clock::now();
                    char err[512] = {};
                    if (api.restore(step, state.slot, state.image.get(), state.image_size, err, sizeof err))
                        throw std::runtime_error(std::string("step restore: ") + err);
                    state.image.reset();
                    state.transfers.restored = state.image_size;
                    state.transfers.restore_ms = elapsed(start);
                    state.image_size = 0;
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
    uint32_t physical(uint32_t id) const { return sessions[id].slot; }
    size_t current_bytes(uint32_t id) const {
        const auto bytes = live_size ? live_size(step, physical(id)) : api.bytes;
        return bytes <= api.bytes ? bytes : 0;
    }
    size_t image_bytes() const { return api.bytes; }
    const Transfers& transfers(uint32_t id) const { return sessions[id].transfers; }
};
} // namespace muxrt
