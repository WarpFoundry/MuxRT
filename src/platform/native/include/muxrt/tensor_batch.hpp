// Cooperative, node-wise batching on the existing StepBatch worker ABI.
#pragma once
#include "tensor_planner.hpp"
#include <chrono>

namespace muxrt::execution {
class BatchedTensorModel : public TensorModel, public StepBatch {
    using Rows = std::vector<size_t>;
    using Clock = std::chrono::steady_clock;

public:
    using TensorModel::TensorModel;

    BatchRows step_batch(const std::vector<Session*>& sessions) override {
        return step_batch_with_budget(sessions, 0);
    }

    BatchRows step_batch_with_budget(const std::vector<Session*>& sessions, double ms) override {
        return step_with_peer(sessions, ms, nullptr);
    }

    // Both programs share the tick budget. Stage identity below isolates
    // bindings, while each pending turn keeps its own program and arena.
    BatchRows step_with_peer(const std::vector<Session*>& sessions, double ms,
                             const BatchedTensorModel* peer) {
        const auto start = Clock::now();
        auto remaining = [&] {
            if (ms <= 0) return 0.0;
            return std::max(0.0, ms - std::chrono::duration<double, std::milli>(Clock::now()-start).count());
        };
        std::set<Session*> seen;
        for (auto* session : sessions) {
            owned_cursor(session, peer);
            if (!seen.insert(session).second) throw std::invalid_argument("duplicate execution cursor");
        }

        BatchRows results(sessions.size());
        std::vector<std::unique_ptr<PendingTurn>> active(sessions.size());
        auto fail = [&](size_t index, const std::exception& e) {
            results[index] = std::string(e.what());
            active[index].reset();
        };
        // Group by loaded phase identity, including task, bindings and kernels.
        std::map<const void*, Rows> phases;
        for (size_t r = 0; r < sessions.size(); ++r) {
            try {
                active[r] = std::make_unique<PendingTurn>(owned_cursor(sessions[r], peer));
                active[r]->prepare();
                phases[&active[r]->stage].push_back(r);
            } catch (const std::exception& e) { fail(r, e); }
        }
        // Only reuse storage within this tick. Frames and destinations belong
        // to one launch and must not carry over into another group.
        Rows common, participating;
        std::vector<TensorBatch::Row> args;
        for (auto& item : phases) {
            const auto& rows = item.second;
            const auto& nodes = active[rows.front()]->stage.nodes;
            for (size_t i = 0; i < nodes.size(); ++i) {
                const auto& batch = nodes[i].run.batch;
                common.clear();
                std::map<Shape, Rows> groups;
                for (auto r : rows) {
                    if (!active[r]) continue;
                    auto& turn = *active[r];
                    try {
                        if (turn.reuse(i)) continue;
                        if (batch) {
                            auto key = batch->group(turn.frame(i,remaining()), turn.prepared[i].output);
                            if (key) {
                                if (key->empty()) common.push_back(r);
                                else groups[std::move(*key)].push_back(r);
                                continue;
                            }
                        }
                        turn.single(i,remaining());
                    } catch (const std::exception& e) { fail(r, e); }
                }
                auto dispatch = [&](const Rows& indices) {
                    size_t next = 0;
                    while (next < indices.size()) {
                        if (indices.size()-next == 1) {
                            const auto r = indices[next++];
                            try { active[r]->single(i,remaining()); }
                            catch (const std::exception& e) { fail(r,e); }
                            continue;
                        }
                        const double budget = remaining();
                        args.clear();
                        participating.clear();
                        const auto width = std::min(batch->limit, indices.size()-next);
                        args.reserve(width);
                        participating.reserve(width);
                        while (next < indices.size() && args.size() < width) {
                            const auto r = indices[next++];
                            auto& turn = *active[r];
                            try {
                                auto frame = turn.frame(i,budget);
                                const auto& spec = turn.prepared[i].output;
                                auto& output = turn.output(i);
                                output.emplace(turn.prepared[i].allocate(frame));
                                args.push_back({frame,spec,output->writable()});
                                participating.push_back(r);
                            } catch (const std::exception& e) { fail(r,e); }
                        }
                        if (args.empty()) continue;
                        // Allocation failure can shrink a group to one. Release
                        // its unused destination before single-row dispatch.
                        if (args.size() == 1) {
                            auto r = participating.front();
                            active[r]->output(i).reset();
                            try { active[r]->single(i,remaining()); }
                            catch (const std::exception& e) { fail(r,e); }
                            continue;
                        }
                        try { batch->launch(args); }
                        catch (const std::exception& e) {
                            for (auto r : participating) fail(r,e);
                            continue;
                        }
                        for (auto r : participating) {
                            try { active[r]->publish(i); }
                            catch (const std::exception& e) { fail(r,e); }
                        }
                    }
                };
                // The empty shape sorts before all other keys. A missing key
                // still invokes the single-row implementation immediately.
                if (!common.empty()) dispatch(common);
                for (const auto& group : groups) dispatch(group.second);
            }
        }
        for (size_t i = 0; i < active.size(); ++i) {
            if (!active[i]) continue;
            try { results[i] = active[i]->finish(); }
            catch (const std::exception& e) { fail(i,e); }
        }
        return results;
    }
};
} // namespace muxrt::execution
