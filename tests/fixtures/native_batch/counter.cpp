#include <muxrt/model_worker.hpp>
#include <chrono>
#include <thread>

class Counter final : public muxrt::Session {
public:
    inline static int live = 0;
    int value;
    explicit Counter(int initial) : value(initial) { ++live; }
    ~Counter() override { --live; }
    muxrt::Json step() override {
        return {{"phase","count"},{"output",++value}};
    }
    muxrt::Json step_with_budget(double ms) override {
        auto result = step();
        result["telemetry"]["granted_ms"] = ms;
        return result;
    }
    void append(const muxrt::Json& chunk) override { value += chunk.at("data").get<int>(); }
};

class Counters final : public muxrt::Model, public muxrt::RequestBatch, public muxrt::StepBatch {
public:
    muxrt::Json resident_pool_bytes() const override {
        return {{"cpu:0", {{"allocated",static_cast<size_t>(Counter::live)*sizeof(int)},{"quota",4096}}}};
    }
    std::unique_ptr<muxrt::Session> open(std::string, muxrt::Json initial) override {
        if (initial.is_object()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(initial.at("delay_ms").get<int>()));
            initial = initial.at("value").get<int>();
        }
        return std::make_unique<Counter>(initial.get<int>());
    }
    muxrt::BatchRows predict_batch(const std::string&, const std::vector<muxrt::Json>& inputs) override {
        muxrt::BatchRows rows;
        for (const auto& x : inputs) {
            if (x == 0) rows.emplace_back(std::string("bad value"));
            else if (x == -1) rows.emplace_back(muxrt::Json{{"phase","unfinished"}});
            else rows.emplace_back(muxrt::Json{{"phase","double"},{"output",x.get<int>()*2}});
        }
        return rows;
    }
    muxrt::BatchRows step_batch_with_budget(const std::vector<muxrt::Session*>& sessions, double ms) override {
        auto rows = step_batch(sessions);
        for (auto& row : rows)
            if (auto* result = std::get_if<muxrt::Json>(&row)) (*result)["telemetry"]["batch_ms"] = ms;
        return rows;
    }
    muxrt::BatchRows step_batch(const std::vector<muxrt::Session*>& sessions) override {
        muxrt::BatchRows rows;
        for (auto* state : sessions) {
            auto& counter = dynamic_cast<Counter&>(*state);
            if (counter.value == -1) throw std::runtime_error("group failed");
            if (counter.value == -2) return {};
            if (counter.value == 0) rows.emplace_back(std::string("row failed"));
            else if (counter.value == 1) rows.emplace_back(muxrt::Json{{"phase","wait"},{"input_boundary",{{"update",1}}}});
            else rows.emplace_back(counter.step());
        }
        return rows;
    }
};

int main() {
    return muxrt::serve_model([](const auto&, const auto&) { return std::make_unique<Counters>(); });
}
