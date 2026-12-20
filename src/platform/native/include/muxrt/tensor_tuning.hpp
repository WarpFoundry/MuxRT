// Per-worker adaptive selection. Only opt in implementations that are already
// qualified to produce the same result. Each invocation launches exactly once.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace muxrt::execution {
class TensorTuning {
public:
    using Poll = std::function<std::optional<double>()>; // milliseconds, nullopt while pending
    using Launch = std::function<void()>;
    using Measure = std::function<Poll(const Launch&)>;
    using Read = std::function<bool(const std::string&, std::vector<double>&)>;
    using Write = std::function<void(const std::string&, const std::vector<double>&)>;
    struct Stats {
        uint64_t measured = 0, hits = 0, restored = 0, evicted = 0, pending = 0;
    };
private:
    struct Entry {
        uint64_t age = 0;
        size_t winner = 0, candidates = 0;
        bool ready = false;
        std::vector<double> samples, medians;
        Poll pending;
    };
    Measure measure;
    Read read;
    Write write;
    size_t capacity;
    uint64_t clock = 0;
    std::map<std::string, Entry> table;
    Stats counts;
    bool frozen = false;

    static constexpr size_t rounds = 7;
    static size_t candidate(size_t ordinal, size_t n) {
        const size_t slot = ordinal % n;
        return (ordinal / n) % 2 ? n - 1 - slot : slot;
    }
    static bool valid(double x) { return std::isfinite(x) && x > 0; }
    static void choose(Entry& entry, const std::vector<double>& medians) {
        entry.winner = std::min_element(medians.begin(), medians.end()) - medians.begin();
        // Preserve the preferred implementation when the gap is within 5%.
        if (medians[entry.winner] >= medians.front() * 0.95) entry.winner = 0;
        entry.medians = medians;
        entry.ready = true;
        entry.samples.clear();
    }
public:
    explicit TensorTuning(Measure timer, size_t max_keys = 128, Read load = {}, Write save = {})
        : measure(std::move(timer)), read(std::move(load)), write(std::move(save)), capacity(max_keys) {
        if (!measure || !capacity) throw std::invalid_argument("invalid tensor timing configuration");
    }
    // End calibration before serving. No file access, timing or new entries after freeze.
    void freeze() {
        frozen = true;
        for (auto& item : table) item.second.pending = {};
    }
    Stats stats() const { return counts; }
    // Cold-path inspection in candidate registration order, for replay evidence.
    template<class Visit>
    void for_each_result(Visit visit) const {
        for (const auto& item : table)
            if (item.second.ready) visit(item.first, item.second.medians, item.second.winner);
    }

    // Read qualified medians without creating a live tuning entry. A worker
    // can bind the returned choice during load and serve without sampling.
    std::optional<size_t> cached_winner(const std::string& key, size_t n,
                                        std::vector<double>& times) const {
        if (!read || n < 2) return {};
        times.assign(n, 0.);
        if (!read(key, times) || times.size() != n || !std::all_of(times.begin(), times.end(), valid))
            return {};
        Entry entry;
        choose(entry, times);
        return entry.winner;
    }

    template<class Run>
    void run(const std::string& key, size_t n, Run launch) {
        if (n < 2 || n > SIZE_MAX / (rounds+1)) throw std::invalid_argument("invalid candidate count");
        auto it = table.find(key);
        if (it != table.end() && it->second.candidates != n)
            throw std::invalid_argument("tensor timing identity changed candidate count");
        if (frozen && (it == table.end() || !it->second.ready)) {
            launch(0);
            return;
        }
        if (it == table.end()) {
            if (table.size() == capacity) {
                table.erase(std::min_element(table.begin(), table.end(), [](const auto& a, const auto& b) {
                    return a.second.age < b.second.age;
                }));
                ++counts.evicted;
            }
            it = table.try_emplace(key).first;
            it->second.candidates = n;
            if (auto winner = cached_winner(key, n, it->second.medians)) {
                it->second.winner = *winner;
                it->second.ready = true;
                ++counts.restored;
            }
        }
        auto& entry = it->second;
        entry.age = ++clock;
        if (entry.pending) {
            auto sample = entry.pending();
            if (!sample) {
                ++counts.pending;
                launch(0);
                return;
            }
            entry.pending = {};
            if (valid(*sample)) entry.samples.push_back(*sample);
            if (entry.samples.size() == (rounds+1) * n) {
                std::vector<double> times(n);
                for (size_t i = 0; i < n; ++i) {
                    // Round zero warms all kernels. Reverse traversal on alternate rounds.
                    double row[rounds];
                    for (size_t r = 1; r <= rounds; ++r)
                        row[r-1] = entry.samples[r*n + candidate(r*n+i, n)];
                    std::sort(row, row+rounds);
                    times[i] = row[rounds/2];
                }
                choose(entry, times);
                if (write) write(key, times);
            }
        }
        if (entry.ready) {
            ++counts.hits;
            launch(entry.winner);
            return;
        }
        const size_t index = candidate(entry.samples.size(), n);
        entry.pending = measure([&] { launch(index); });
        ++counts.measured;
    }
};
} // namespace muxrt::execution
