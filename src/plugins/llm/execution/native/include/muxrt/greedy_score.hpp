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
} // namespace muxrt::llm
