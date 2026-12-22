#pragma once
#include <muxrt/model_worker.hpp>
#include <chrono>
#include <cstdlib>
#include <optional>
#include <string_view>

namespace muxrt::llm::detail {
// Batch timings belong to one invocation. Do not duplicate the intervals
// across sessions or serialize them between consecutive forwards.
class GenerationTiming {
    using Clock = std::chrono::steady_clock;
    struct Step {
        int64_t forward, commit = 0, sample = 0, end = 0;
        std::optional<int64_t> stream_ns = std::nullopt;
    };
    Clock::time_point start_;
    std::vector<Step> steps_;

public:
    static bool enabled() {
        const auto* flag = std::getenv("MUXRT_MEASURE_WORKER_STEPS");
        return flag && std::string_view(flag) == "1";
    }
    GenerationTiming(std::optional<Clock::time_point> start, size_t capacity)
        : start_(start ? *start : Clock::now()) {
        steps_.reserve(capacity);
    }
    int64_t ns() const {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start_).count();
    }
    void forward(int64_t begin, std::optional<int64_t> stream_ns) {
        steps_.push_back({ns() - begin});
        steps_.back().stream_ns = stream_ns;
    }
    void commit(int64_t begin) { steps_.back().commit += ns() - begin; }
    void sample(int64_t begin) { steps_.back().sample += ns() - begin; }
    void finish_step() { steps_.back().end = ns(); }

    void publish(BatchRows& replies, std::optional<double> grant) const {
        if (steps_.empty()) return; // Page reservation without a forward.
        const auto total = ns();
        Json steps = Json::array();
        for (const auto& step : steps_) {
            steps.push_back({{"forward_ns",step.forward}, {"commit_ns",step.commit},
                             {"sample_ns",step.sample}, {"end_ns",step.end}});
            if (step.stream_ns) steps.back()["device_stream_ns"] = *step.stream_ns;
        }
        auto& timing = std::get<Json>(replies.front())["telemetry"]["generation_timing"];
        timing = {{"run_ns",total}, {"width",replies.size()}, {"steps",std::move(steps)}};
        if (grant) timing["grant_ms"] = *grant;
    }
};
} // namespace muxrt::llm::detail
