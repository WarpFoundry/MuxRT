// CUDA graph adapter for one shape-static tensor implementation. Build with
// --default-stream per-thread. The callback receives no request or position:
// dynamic arguments must be carried by the contents of the input tensors.
#pragma once
#include "cuda_graph.cuh"
#include <muxrt/tensor_planner.hpp>

namespace muxrt::cuda {
class TensorGraph {
public:
    struct Operand {
        const execution::TensorSpec* spec;
        const void* data;
    };
    struct Bindings {
        std::vector<Operand> inputs, states;
        const execution::TensorSpec& output;
        void* destination;
    };
    using Launch = std::function<void(const Bindings&)>;
    struct Stats { uint64_t captures = 0, replays = 0, evictions = 0, bypasses = 0; };

private:
    struct Entry {
        std::weak_ptr<const void> reservation;
        std::unique_ptr<CapturedGraph> graph;
        uint64_t age;
    };
    std::map<std::string, Entry> graphs;
    Launch launch;
    size_t capacity;
    uint64_t clock = 0;
    Stats counters;

public:
    TensorGraph(size_t limit, Launch fn) : launch(std::move(fn)), capacity(limit) {
        if (!capacity || !launch) throw std::invalid_argument("invalid tensor graph configuration");
    }
    Stats stats() const { return counters; }
    void operator()(const execution::TensorModel::Frame& frame,
                    const execution::TensorSpec& output, void* dest) {
        Bindings bindings{{}, {}, output, dest};
        std::string key;
        auto bind = [&](const execution::TensorSpec* spec, const void* ptr) {
            execution::TensorOp::append(key, spec);
            key.append(reinterpret_cast<const char*>(&ptr), sizeof ptr);
        };
        bool local = true;
        auto operand = [&](const execution::Tensor* t) {
            if (t && !t->charge_in(frame.arena())) local = false;
            Operand op{t ? &t->spec() : nullptr, t ? t->data() : nullptr};
            bind(op.spec, op.data);
            return op;
        };
        bind(&output, dest);
        for (size_t i = 0; i < frame.input_count(); ++i)
            bindings.inputs.push_back(operand(&frame.input(i)));
        key += '|';
        for (size_t i = 0; i < frame.state_count(); ++i) {
            const auto& state = frame.state(i);
            bindings.states.push_back(operand(state ? &*state : nullptr));
        }
        if (!local) {
            ++counters.bypasses;
            launch(bindings);
            return;
        }
        const auto reservation = frame.arena().reservation();
        auto it = graphs.find(key);
        if (it != graphs.end()) {
            const auto& previous = it->second.reservation;
            if (!previous.owner_before(reservation) && !reservation.owner_before(previous)) {
                it->second.age = ++clock;
                it->second.graph->run([&] { launch(bindings); });
                ++counters.replays;
                return;
            }
            graphs.erase(it);
        }
        for (auto i = graphs.begin(); i != graphs.end(); ) {
            if (i->second.reservation.expired()) i = graphs.erase(i);
            else ++i;
        }
        if (graphs.size() == capacity) {
            graphs.erase(std::min_element(graphs.begin(), graphs.end(), [](const auto& a, const auto& b) {
                return a.second.age < b.second.age;
            }));
            ++counters.evictions;
        }
        auto graph = std::make_unique<CapturedGraph>();
        graph->run([&] { launch(bindings); });
        graphs.emplace(std::move(key), Entry{reservation, std::move(graph), ++clock});
        ++counters.captures;
    }
};
} // namespace muxrt::cuda
