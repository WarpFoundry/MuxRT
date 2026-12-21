// Static task routing for models sharing a serialized ABI 1 worker loop.
#pragma once
#include "model_worker.hpp"

namespace muxrt {
// Each route owns a distinct model and limits its own live sessions. The caller
// supplies the total memory grant and selects only compatible implementations.
// No batch or shared cache policy is inferred from individual children.
class SerialModels final : public Model {
    struct Slot {
        std::unique_ptr<Model> model;
        std::string task;
        size_t limit, active = 0;
    };
    class Lease final : public Session {
        // Keep the owning model alive until its session releases borrowed state.
        std::shared_ptr<Slot> slot;
        std::unique_ptr<Session> state;
    public:
        Lease(std::shared_ptr<Slot> owner, Json input) : slot(std::move(owner)) {
            if (slot->active >= slot->limit) throw std::runtime_error("resident slot busy");
            state = slot->model->open(slot->task, std::move(input));
            if (!state) throw std::runtime_error("empty resident session");
            ++slot->active;
        }
        ~Lease() override {
            state.reset();
            --slot->active;
        }
        Json step() override { return state->step(); }
        Json step_with_budget(double ms) override { return state->step_with_budget(ms); }
        void append(const Json& chunk) override { state->append(chunk); }
    };
    std::map<std::string, std::shared_ptr<Slot>> routes;
public:
    void bind(std::string route, std::unique_ptr<Model> model, std::string task, size_t limit = 1) {
        if (route.empty() || task.empty() || !model || !limit || routes.count(route))
            throw std::invalid_argument("invalid resident route");
        routes.emplace(std::move(route), std::make_shared<Slot>(Slot{std::move(model), std::move(task), limit}));
    }
    std::unique_ptr<Session> open(std::string route, Json input) override {
        auto it = routes.find(route);
        if (it == routes.end()) throw std::invalid_argument("unknown resident route");
        return std::make_unique<Lease>(it->second, std::move(input));
    }
};
} // namespace muxrt
