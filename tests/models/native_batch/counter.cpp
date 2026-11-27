#include <edge/model_worker.hpp>

class Counter final : public edge::Session {
public:
    inline static int live = 0;
    int value;
    explicit Counter(int initial) : value(initial) { ++live; }
    ~Counter() override { --live; }
    edge::Json step() override {
        return {{"phase","count"},{"output",++value}};
    }
    edge::Json step_with_budget(double ms) override {
        auto result = step();
        result["telemetry"]["granted_ms"] = ms;
        return result;
    }
    void append(const edge::Json& chunk) override { value += chunk.at("data").get<int>(); }
};

class Counters final : public edge::Model, public edge::RequestBatch, public edge::StepBatch {
public:
    edge::Json resident_pool_bytes() const override {
        return {{"cpu:0", {{"allocated",static_cast<size_t>(Counter::live)*sizeof(int)},{"quota",4096}}}};
    }
    std::unique_ptr<edge::Session> open(std::string, edge::Json initial) override {
        return std::make_unique<Counter>(initial.get<int>());
    }
    edge::BatchRows predict_batch(const std::string&, const std::vector<edge::Json>& inputs) override {
        edge::BatchRows rows;
        for (const auto& x : inputs) {
            if (x == 0) rows.emplace_back(std::string("bad value"));
            else if (x == -1) rows.emplace_back(edge::Json{{"phase","unfinished"}});
            else rows.emplace_back(edge::Json{{"phase","double"},{"output",x.get<int>()*2}});
        }
        return rows;
    }
    edge::BatchRows step_batch(const std::vector<edge::Session*>& sessions) override {
        edge::BatchRows rows;
        for (auto* state : sessions) {
            auto& counter = dynamic_cast<Counter&>(*state);
            if (counter.value == -1) throw std::runtime_error("group failed");
            if (counter.value == -2) return {};
            if (counter.value == 0) rows.emplace_back(std::string("row failed"));
            else if (counter.value == 1) rows.emplace_back(edge::Json{{"phase","wait"},{"input_boundary",{{"update",1}}}});
            else rows.emplace_back(counter.step());
        }
        return rows;
    }
};

int main() {
    return edge::serve_model([](const auto&, const auto&) { return std::make_unique<Counters>(); });
}
