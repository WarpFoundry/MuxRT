// Device-neutral phase planning. Operators supply shape rules and ordered
// implementations for a provider already admitted by stage placement.
#pragma once
#include "execution_plan.hpp"
#include "tensor.hpp"
#include "tensor_tuning.hpp"

namespace muxrt::execution {
struct TensorOp;
using TensorModel = PlanModel<Tensor, TensorOp>;

struct ShapeContext {
    const Json& request;
    uint64_t position;
    const std::string& domain;
    std::vector<const TensorSpec*> inputs;
    std::vector<const TensorSpec*> states; // nullptr before the first state write
    const TensorSpec& input(size_t i) const { return *inputs.at(i); }
    const TensorSpec* state(size_t i) const { return states.at(i); }
};

struct TensorVariant {
    std::string name;
    std::function<bool(const ShapeContext&, const TensorSpec&)> supports;
    std::function<void(const TensorModel::Frame&, const TensorSpec&, void*)> launch;
};

struct TensorOp {
    using Infer = std::function<TensorSpec(const ShapeContext&)>;
    Infer infer;
    std::vector<TensorVariant> variants;
    std::shared_ptr<TensorTuning> tuning;
    std::string identity;
    explicit operator bool() const { return infer && !variants.empty(); }

    struct Step {
        TensorSpec output;
        const TensorVariant* variant;
        TensorTuning* tuning;
        std::vector<const TensorVariant*> eligible;
        std::string key;
        Tensor operator()(const TensorModel::Frame& frame) const {
            Tensor result(output, frame.allocate(output.bytes()));
            if (!tuning) variant->launch(frame, output, result.writable());
            else tuning->run(key, eligible.size(), [&](size_t i) {
                eligible[i]->launch(frame, output, result.writable());
            });
            return result;
        }
    };

    static void append(std::string& key, const TensorSpec* spec) {
        // Include actual strides and state presence. Only timing hints are cached.
        if (!spec) { key.push_back('0'); return; }
        key.push_back('1');
        auto number = [&](uint64_t x) { key.append(reinterpret_cast<const char*>(&x), sizeof x); };
        number(spec->domain().size());
        key += spec->domain();
        number(static_cast<uint64_t>(spec->dtype()));
        number(spec->shape().size());
        for (auto d : spec->shape()) number(d);
        for (auto stride : spec->strides()) number(stride);
    }

    Step select(const ShapeContext& ctx, TensorSpec spec) const {
        Step step{std::move(spec), nullptr, nullptr, {}, {}};
        for (const auto& v : variants) {
            if (!v.supports(ctx, step.output)) continue;
            if (!step.variant) step.variant = &v;
            if (!tuning) break;
            step.eligible.push_back(&v);
        }
        if (!step.variant) throw std::invalid_argument("no compatible tensor implementation");
        if (step.eligible.size() > 1) {
            step.tuning = tuning.get();
            step.key = identity;
            for (auto v : step.eligible) step.key += std::to_string(v->name.size()) + ":" + v->name;
            step.key += "|";
            for (auto input : ctx.inputs) append(step.key, input);
            step.key += "|";
            for (auto state : ctx.states) append(step.key, state);
            step.key += "|";
            append(step.key, &step.output);
        }
        return step;
    }

    template<class Stage, class Bank>
    static std::vector<Step> prepare(const Stage& stage, const Json& request, uint64_t position,
                                     const Bank& bank, const Bank& cache, const BufferArena& arena) {
        std::vector<Step> steps;
        steps.reserve(stage.nodes.size()); // stable addresses for inferred specs
        std::vector<const TensorSpec*> slots(stage.slots);
        std::vector<uint64_t> transient(stage.slots);
        uint64_t live = 0;
        const auto capacity = arena.stats().capacity;
        // Committed values stay live through the decision, even when overwritten.
        // A restored snapshot can still belong to a different reservation.
        std::set<const void*> seen;
        for (const auto& value : bank) {
            if (value && seen.insert(value->data()).second) live += value->charge_in(arena);
        }
        ShapeContext ctx{request, position, arena.domain(), {}, {}};
        for (const auto& node : stage.nodes) {
            ctx.inputs.clear();
            ctx.states.clear();
            for (auto i : node.inputs) ctx.inputs.push_back(slots.at(i));
            for (auto i : node.reads) ctx.states.push_back(bank[i] ? &bank[i]->spec() : nullptr);
            auto spec = node.run.infer(ctx);
            if (spec.domain() != ctx.domain) throw std::invalid_argument("wrong tensor output domain");
            if (node.cache && cache[*node.cache] && !(cache[*node.cache]->spec() == spec))
                throw std::invalid_argument("reusable tensor changed shape, dtype or layout");

            // Unrelated snapshots and fragmentation remain subject to the allocator's hard limit.
            const auto charge = BufferArena::charge(spec.bytes());
            if (charge > capacity - live) throw std::length_error("phase exceeds session memory");
            live += charge;
            transient[node.output] = node.write ? 0 : charge;
            steps.push_back(node.run.select(ctx, std::move(spec)));
            slots[node.output] = &steps.back().output;
            for (auto i : node.release) {
                live -= transient[i];
                slots[i] = nullptr;
            }
        }
        return steps;
    }
};

class TensorRegistry {
    using Key = std::pair<std::string, std::string>;
    std::map<Key, TensorOp> ops;
public:
    void add(std::string op, std::string provider, TensorOp::Infer infer,
             std::vector<TensorVariant> variants, std::shared_ptr<TensorTuning> tuning = {}) {
        if (op.empty() || !infer || variants.empty()) throw std::invalid_argument("incomplete tensor op");
        std::set<std::string> names;
        for (const auto& v : variants)
            if (v.name.empty() || !v.supports || !v.launch || !names.insert(v.name).second)
                throw std::invalid_argument("invalid tensor implementation");
        auto identity = Json::array({op, provider}).dump();
        if (!ops.emplace(Key{std::move(op), std::move(provider)},
                         TensorOp{std::move(infer), std::move(variants), std::move(tuning), std::move(identity)}).second)
            throw std::invalid_argument("duplicate tensor op and provider");
    }
    TensorOp operator()(const std::string& op, const std::string& provider) const {
        auto it = ops.find({op, provider});
        return it == ops.end() ? TensorOp{} : it->second;
    }
};
} // namespace muxrt::execution
