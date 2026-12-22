// Phase-local register allocation and per-task invalidation, computed once at load.
#pragma once
#include <algorithm>
#include <cstddef>
#include <optional>
#include <set>
#include <stdexcept>
#include <vector>

namespace muxrt::execution::detail {
// One contiguous instruction stream per phase. Offsets remain valid when
// the owning graph moves. Each non-final output has exactly one last use.
struct ReleaseRange {
    size_t first = 0, end = 0;
};
struct ReleaseSlot {
    size_t slot;
};
struct ReleaseState {
    size_t slot;
    std::optional<size_t> write;
};

template<class Action>
struct Releases {
    std::vector<Action> actions;

    template<class Nodes, class Emit>
    size_t compile(Nodes& nodes, Emit emit) {
        std::vector<size_t> last(nodes.size());
        for (size_t i = 0; i < nodes.size(); ++i) {
            last[i] = i;
            for (size_t input : nodes[i].inputs) last[input] = i;
        }
        // Count releases by consumer, then append in producer order. The
        // last output stays live for finish(), including a final state write.
        for (size_t i = 0; i + 1 < nodes.size(); ++i) ++nodes[last[i]].release.end;
        size_t total = 0;
        for (auto& node : nodes) {
            auto count = node.release.end;
            node.release = {total, total};
            total += count;
        }
        actions.resize(total);
        std::vector<size_t> free;
        size_t count = 0;
        for (size_t i = 0; i < nodes.size(); ++i) {
            auto& n = nodes[i];
            for (auto& input : n.inputs) input = nodes[input].output;
            if (free.empty()) free.push_back(count++);
            n.output = free.back();
            free.pop_back();
            if (i + 1 < nodes.size())
                actions[nodes[last[i]].release.end++] = emit(n);
            for (auto j = n.release.first; j < n.release.end; ++j)
                free.push_back(actions[j].slot);
        }
        return count;
    }
};

struct Layout {
    size_t cache_slots = 0;
    std::vector<std::vector<size_t>> invalidate;

    // Inputs arrive as node IDs. Replace them with slots only after analyzing
    // dependencies, so sharing a slot cannot introduce a spurious dependency.
    template<class Nodes>
    size_t compile(Nodes& nodes, Releases<ReleaseState>& releases) {
        std::vector<std::set<size_t>> deps(nodes.size());
        for (size_t i = 0; i < nodes.size(); ++i) {
            auto& n = nodes[i];
            bool enabled = n.allowed;
            for (size_t input : n.inputs) {
                if (input >= i) throw std::invalid_argument("forward phase edge");
                if (!n.reusable) continue;
                if (!nodes[input].reusable) throw std::runtime_error("dynamic reuse input");
                enabled &= nodes[input].cache.has_value();
                deps[i].insert(deps[input].begin(), deps[input].end());
            }
            if (!n.reusable) continue;
            if (n.write) throw std::runtime_error("cannot reuse a state writer");
            if (!enabled) continue;
            n.cache = cache_slots++;
            deps[i].insert(n.reads.begin(), n.reads.end());
            for (auto group : deps[i]) invalidate.at(group).push_back(*n.cache);
        }

        return releases.compile(nodes, [](const auto& node) { return ReleaseState{node.output, node.write}; });
    }
};
} // namespace muxrt::execution::detail
