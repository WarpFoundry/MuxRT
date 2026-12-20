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

    // Both programs share a tick budget. Only explicitly shared provider
    // bindings may join. Each turn retains its own program, slots and arena.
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
        auto run = [&](const auto& batch, const Rows& rows, auto index) {
            common.clear();
            std::map<Shape, Rows> groups;
            for (auto r : rows) {
                if (!active[r]) continue;
                auto& turn = *active[r];
                const auto i = index(r);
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
                        try { active[r]->single(index(r),remaining()); }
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
                            const auto i = index(r);
                            auto frame = turn.frame(i,budget);
                            const auto& spec = turn.prepared[i].output;
                            auto& output = turn.output(i);
                            output.emplace(turn.prepared[i].allocate(frame));
                            args.push_back({frame,spec,output->writable(),&turn.stage});
                            participating.push_back(r);
                        } catch (const std::exception& e) { fail(r,e); }
                    }
                    if (args.empty()) continue;
                    // Allocation failure can shrink a group to one. Release
                    // its unused destination before single-row dispatch.
                    if (args.size() == 1) {
                        auto r = participating.front();
                        active[r]->output(index(r)).reset();
                        try { active[r]->single(index(r),remaining()); }
                        catch (const std::exception& e) { fail(r,e); }
                        continue;
                    }
                    try { batch->launch(args); }
                    catch (const std::exception& e) {
                        for (auto r : participating) fail(r,e);
                        continue;
                    }
                    for (auto r : participating) {
                        try { active[r]->publish(index(r)); }
                        catch (const std::exception& e) { fail(r,e); }
                    }
                }
            };
            // The empty shape sorts before all other keys. A missing key
            // still invokes the single-row implementation immediately.
            if (!common.empty()) dispatch(common);
            for (const auto& group : groups) dispatch(group.second);
        };
        auto single_stage = [&](const auto& nodes, const Rows& rows, size_t i) {
            run(nodes[i].run.batch, rows, [i](size_t) { return i; });
        };
        if (peer && phases.size() == 2 &&
            active[phases.begin()->second.front()]->same_phase(*active[phases.rbegin()->second.front()])) {
            const auto& left = phases.begin()->second;
            const auto& right = phases.rbegin()->second;
            const auto& a = active[left.front()]->stage.nodes;
            const auto& b = active[right.front()]->stage.nodes;
            // Merge the two ordered streams without moving a node past any
            // predecessor. Private operations keep their original row set.
            Rows joined;
            for (size_t r = 0; r < active.size(); ++r) if (active[r]) joined.push_back(r);
            const auto* first = &active[left.front()]->stage;
            size_t i = 0, j = 0;
            while (i < a.size() && j < b.size()) {
                const auto& x = a[i].run.batch;
                const auto& y = b[j].run.batch;
                if (x && x->order && x == y) {
                    run(x, joined, [&](size_t r) { return &active[r]->stage == first ? i : j; });
                    ++i;
                    ++j;
                } else if (!x || !x->order || (y && y->order && x->order <= y->order)) {
                    single_stage(a, left, i++);
                } else {
                    single_stage(b, right, j++);
                }
            }
            while (i < a.size()) single_stage(a, left, i++);
            while (j < b.size()) single_stage(b, right, j++);
        } else {
            for (const auto& item : phases) {
                const auto& rows = item.second;
                const auto& nodes = active[rows.front()]->stage.nodes;
                for (size_t i = 0; i < nodes.size(); ++i) single_stage(nodes, rows, i);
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
