#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
#include <vector>

namespace muxrt::cuda {
// Enumerate only attainable larger grants before device measurements.
// The builder supplies each indivisible matrix size and its multiplicity.
// Savings are unknown at inspection time. Runtime placement still selects
// the profitable subset within the granted capacity.
struct ViewInventory {
    size_t bytes;
    unsigned copies;
};

inline std::vector<size_t> extra_view_grants(const std::vector<ViewInventory>& inventory,
                                            size_t base, size_t limit) {
    std::set<size_t> charges{0};
    for (auto item : inventory) {
        if (!item.bytes) throw std::invalid_argument("zero view size");
        uint64_t remaining=item.copies;
        for (uint64_t step=1;remaining;step*=2) {
            const auto count=step<remaining ? step : remaining;
            remaining-=count;
            if (count>limit/item.bytes) continue;
            const size_t cost=count*item.bytes;
            auto next=charges;
            for (auto used : charges) {
                if (used>limit-cost) break;
                next.insert(used+cost);
            }
            charges.swap(next);
        }
    }
    return {charges.upper_bound(base),charges.end()};
}

// Equal-sized objects at one projection site have the same measured
// benefit. A view is indivisible. Zero copies is always legal.
struct ViewCost {
    size_t bytes;
    unsigned copies;
    double saving;
};

inline std::vector<unsigned> place_views(const std::vector<ViewCost>& costs,size_t grant) {
    struct State {
        double saving=0;
        std::vector<unsigned> counts;
    };
    std::map<size_t,State> frontier;
    frontier[0].counts.resize(costs.size());
    for (size_t i=0;i<costs.size();++i) {
        const auto& item=costs[i];
        if (!item.bytes || !std::isfinite(item.saving))
            throw std::invalid_argument("invalid view cost");
        if (item.bytes>grant || item.saving<=0 || !item.copies) continue;
        // Binary groups give a bounded knapsack without iterating over
        // the byte grant. Keep the cheaper state on a tie.
        uint64_t remaining=item.copies;
        for (uint64_t step=1;remaining;step*=2) {
            const auto count=step<remaining ? step : remaining;
            remaining-=count;
            if (count>grant/item.bytes) continue;
            const size_t charge=count*item.bytes;
            auto next=frontier;
            for (const auto& [used,state]:frontier) {
                if (used>grant-charge) break;
                const double score=state.saving+item.saving*count;
                auto& candidate=next[used+charge];
                if (score<=candidate.saving) continue;
                candidate=state;
                candidate.saving=score;
                candidate.counts[i]+=unsigned(count);
            }
            double best=-1;
            for (auto it=next.begin();it!=next.end();) {
                if (it->second.saving<=best) it=next.erase(it);
                else best=(it++)->second.saving;
            }
            frontier.swap(next);
        }
    }
    return frontier.rbegin()->second.counts;
}
} // namespace muxrt::cuda
