// Adapter for a native model that completes one request in a single forward call.
#pragma once
#include "model_worker.hpp"

namespace muxrt {
class ForwardModel : public Model {
    class Invocation final : public Session {
        ForwardModel& owner;
        std::string task;
        Json input;
    public:
        Invocation(ForwardModel& owner, std::string task, Json input)
            : owner(owner), task(std::move(task)), input(std::move(input)) {}
        Json step() override {
            auto output = owner.predict(task, input);
            if (output.is_null()) throw std::runtime_error("predict must return a result");
            return {{"phase", "forward"}, {"work", {{"unit", "calls"}, {"count", 1}}},
                    {"output", std::move(output)}};
        }
    };
public:
    virtual Json predict(const std::string& task, const Json& input) = 0;
    std::unique_ptr<Session> open(std::string task, Json input) override {
        return std::make_unique<Invocation>(*this, std::move(task), std::move(input));
    }
};

using LoadModel = std::unique_ptr<ForwardModel> (*)(const std::filesystem::path&, const Json&);
inline int serve_forward(LoadModel factory) { return serve_model(factory); }
}  // namespace muxrt
