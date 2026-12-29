#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace muxrt::llm {
// Greedy log probability from raw logits, before filtering or temperature.
inline void score_greedy(const std::vector<float>& logits,int32_t& token,float& logprob) {
    if (logits.empty() || logits.size()>INT32_MAX) throw std::invalid_argument("invalid score width");
    auto best=std::max_element(logits.begin(),logits.end());
    double mass=0;
    for (float score : logits) {
        if (!std::isfinite(score)) throw std::runtime_error("nonfinite greedy score");
        mass+=std::exp(double(score)-double(*best));
    }
    if (!std::isfinite(mass) || mass<1) throw std::runtime_error("invalid greedy mass");
    token=static_cast<int32_t>(best-logits.begin());
    logprob=static_cast<float>(-std::log(mass));
}

// Call after score_greedy has checked all logits. Keep the smaller ID
// first on ties. Storage is bounded by the requested output width.
inline std::vector<int32_t> ranked_tokens(const std::vector<float>& logits, unsigned count) {
    if (!count || count>20 || count>logits.size() || logits.size()>INT32_MAX)
        throw std::invalid_argument("invalid top logprob count");
    std::vector<int32_t> ids;
    ids.reserve(count);
    for (int32_t id=0; id<static_cast<int32_t>(logits.size()); ++id) {
        if (ids.size()==count) {
            if (logits[id]<=logits[ids.back()]) continue;
            ids.pop_back();
        }
        auto pos=std::upper_bound(ids.begin(),ids.end(),id,
            [&](int32_t a,int32_t b){ return logits[a]>logits[b]; });
        ids.insert(pos,id);
    }
    return ids;
}
} // namespace muxrt::llm
