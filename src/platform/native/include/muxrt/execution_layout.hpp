// Phase-local register allocation and per-task invalidation, computed once at load.
#pragma once
#include <algorithm>
#include <cstddef>
#include <optional>
#include <set>
#include <stdexcept>
#include <vector>

namespace muxrt::execution::detail {
// Shared by phase plans and graphs that can yield between blocks.
template<class Nodes>
size_t assign_slots(Nodes& nodes) {
    std::vector<size_t> last(nodes.size());
    for (size_t i = 0; i < nodes.size(); ++i) {
        last[i] = i;
        for (size_t input : nodes[i].inputs) last[input] = i;
    }
    // Record producer indices. At last use the consumer can retire a temporary
    // or transfer the producer's handle to its pending state before slot reuse.
    std::vector<size_t> free;
    size_t count = 0;
    for (size_t i = 0; i < nodes.size(); ++i) {
        auto& n = nodes[i];
        for (auto& input : n.inputs) input = nodes[input].output;
        if (free.empty()) free.push_back(count++);
        n.output = free.back();
        free.pop_back();
        if (i + 1 != nodes.size()) nodes[last[i]].release.push_back(i);
        for (size_t producer : n.release) free.push_back(nodes[producer].output);
    }
    return count;
}

struct Layout {
    size_t cache_slots = 0;
    std::vector<std::vector<size_t>> invalidate;

    // Inputs arrive as node IDs. Replace them with slots only after analyzing
    // dependencies, so sharing a slot cannot introduce a spurious dependency.
    template<class Nodes>
    size_t compile(Nodes& nodes) {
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

        return assign_slots(nodes);
    }
};
} // namespace muxrt::execution::detail
