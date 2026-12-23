#pragma once
#include <array>
#include <cstdint>
#include <optional>

namespace muxrt::cuda {
// One owner per serial stream. Require a second observation within
// eight requests. A third sighting in this window can displace a graph
// absent for the entire window. Isolated pairs keep the longer guard.
template<class Key,class Graph>
class ReplayShapes {
    struct Entry {
        std::optional<Graph> graph;
        Key key{};
        uint64_t last=0;
    };
    std::array<Entry,4> live{};
    std::array<std::optional<Key>,8> recent{};
    uint64_t tick=0;
public:
    Graph* find_or_prepare(Key key) {
        ++tick;
        unsigned seen=0;
        for(const auto& k:recent) if(k && *k==key) ++seen;
        recent[tick%recent.size()]=key;
        Entry* oldest=&live[0];
        for(auto& e:live) {
            if(e.graph && e.key==key) {
                e.last=tick;
                return &*e.graph;
            }
            if(e.last<oldest->last) oldest=&e;
        }
        const auto guard=seen>=2 ? recent.size() : 32;
        if(!seen || (oldest->graph && tick-oldest->last<guard)) return nullptr;
        oldest->key=key;
        oldest->last=tick;
        return &oldest->graph.emplace();
    }
};
}
