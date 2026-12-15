// Token sampling for native workers: temperature, top-k, top-p and a seeded generator.
//
// Request fields: "temperature" (0 = greedy, the default), "top_k" (0 = off), "top_p" (1 = off)
// and "seed" (uint64; a random seed when absent). The draw is defined exactly, so any
// implementation can reproduce it from the same logits row and seed:
//   1. Candidates are the whole vocabulary in index order. With top_k or top_p set, candidates
//      are instead ordered by logit, highest first, ties by lower index; top_k keeps the first k.
//   2. Weights are exp((logit - max) / temperature) in double. The candidates' total is summed in
//      index order; top_p keeps the shortest ranked prefix whose running weight reaches top_p of it.
//   3. u = (next() >> 11) * 2^-53 with splitmix64; the pick is the first candidate whose running
//      weight exceeds u times the kept total (the last candidate if rounding leaves none).
#pragma once
#include <algorithm>
#include <cmath>
#include <climits>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

namespace muxrt {

struct SamplingParams {
    double temperature = 0;
    uint32_t top_k = 0;
    double top_p = 1;
    uint64_t seed = 0;

    bool greedy() const { return temperature == 0; }

    template<class Json>
    static SamplingParams from(const Json& input) {
        SamplingParams p;
        p.temperature = input.value("temperature", 0.0);
        const auto k = input.value("top_k", int64_t(0));
        if (k < 0 || k > INT32_MAX) throw std::invalid_argument("top_k must be >= 0");
        p.top_k = (uint32_t) k;
        p.top_p = input.value("top_p", 1.0);
        if (!(p.temperature >= 0) || !std::isfinite(p.temperature))
            throw std::invalid_argument("temperature must be a finite number >= 0");
        if (!(p.top_p > 0 && p.top_p <= 1)) throw std::invalid_argument("top_p must be in (0, 1]");
        p.seed = input.contains("seed") ? input.at("seed").template get<uint64_t>() : std::random_device{}() * 0x100000001ULL;
        return p;
    }
};

class Sampler {
    SamplingParams params;
    uint64_t state;
    std::vector<uint32_t> order;
    std::vector<double> weight;

    uint64_t next() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

public:
    explicit Sampler(const SamplingParams& p) : params(p), state(p.seed) {}
    bool greedy() const { return params.greedy(); }

    // Highest logit, ties by lower index.
    static int32_t argmax(const float* logits, size_t n) {
        return (int32_t) (std::max_element(logits, logits + n) - logits);
    }

    int32_t pick(const float* logits, size_t n) {
        if (n == 0) throw std::invalid_argument("empty logits");
        if (params.greedy()) return argmax(logits, n);
        const double top = *std::max_element(logits, logits + n);
        const bool ranked = params.top_k > 0 || params.top_p < 1;
        size_t keep = params.top_k > 0 ? std::min<size_t>(params.top_k, n) : n;
        order.resize(n);
        for (size_t i = 0; i < n; ++i) order[i] = (uint32_t) i;
        auto before = [&](uint32_t a, uint32_t b) { return logits[a] > logits[b] || (logits[a] == logits[b] && a < b); };
        auto w = [&](uint32_t i) { return std::exp((double(logits[i]) - top) / params.temperature); };
        if (keep < n) std::nth_element(order.begin(), order.begin() + keep, order.end(), before);
        double total = 0;
        for (size_t i = 0; i < n; ++i)
            if (keep == n || before((uint32_t) i, order[keep])) total += w((uint32_t) i);
        if (ranked) {
            // Rank only as deep as the nucleus needs: widen a sorted prefix until it reaches top_p.
            const double target = params.top_p * total;
            size_t sorted = std::min<size_t>(keep, 64);
            for (;;) {
                std::partial_sort(order.begin(), order.begin() + sorted, order.begin() + keep, before);
                double sum = 0;
                size_t cut = sorted;
                for (size_t i = 0; i < sorted; ++i) {
                    sum += w(order[i]);
                    if (params.top_p < 1 && sum >= target) {
                        cut = i + 1;
                        break;
                    }
                }
                if (cut < sorted || sorted == keep || (params.top_p < 1 && sum >= target)) {
                    keep = std::min(cut, keep);
                    break;
                }
                sorted = std::min(keep, sorted * 4);
            }
        }
        weight.resize(keep);
        double kept = 0;
        for (size_t i = 0; i < keep; ++i) kept += (weight[i] = w(order[i]));
        const double u = double(next() >> 11) * 0x1.0p-53 * kept;
        double run = 0;
        for (size_t i = 0; i < keep; ++i)
            if ((run += weight[i]) > u) return (int32_t) order[i];
        return (int32_t) order[keep - 1];
    }
};

}  // namespace muxrt
