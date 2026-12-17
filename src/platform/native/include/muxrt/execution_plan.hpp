// C++17 execution of host-validated execution_plan v1. T is a cheap immutable
// value or owning handle. Providers own buffers, stream ordering and lifetimes.
#pragma once
#include "execution_memory.hpp"
#include "execution_layout.hpp"
#include <functional>
#include <limits>
#include <optional>
#include <set>
#include <type_traits>

namespace muxrt::execution {
struct Decision {
    std::string next;
    Json output = nullptr;
    uint64_t advance = 1;
    std::string unit = "step";
};

template<class T, class Planner = void>
class PlanModel : public Model {
    using Bank = std::vector<std::optional<T>>;
    enum class Recovery { replay, exact, truncate };
public:
    class Cursor;
    struct Frame {
        const Json& request;
        uint64_t position;
        double phase_budget_ms;
        Buffer allocate(uint64_t bytes) const {
            return cursor.arena.allocate(bytes, [this] { cursor.discard_reuse(); });
        }
        size_t input_count() const { return inputs.size(); }
        size_t state_count() const { return reads.size(); }
        const BufferArena& arena() const { return cursor.arena; }
        const T& input(size_t i) const { return values.at(inputs.at(i)).value(); }
        const std::optional<T>& state(size_t i) const { return bank.at(reads.at(i)); }
    private:
        friend class Cursor;
        Cursor& cursor;
        Frame(Cursor& c, const Json& r, uint64_t pos, double ms, const Bank& v,
              const Bank& b, const std::vector<size_t>& args, const std::vector<size_t>& states)
            : request(r), position(pos), phase_budget_ms(ms), cursor(c), values(v), bank(b),
              inputs(args), reads(states) {}
        const Bank& values;
        const Bank& bank;
        const std::vector<size_t>& inputs;
        const std::vector<size_t>& reads;
    };
    using Kernel = std::conditional_t<std::is_void_v<Planner>, std::function<T(const Frame&)>, Planner>;
    using Binder = std::function<Kernel(const std::string& op, const std::string& provider)>;
    // Both producer and provider must opt in. A denied node also disables its descendants.
    using AllowReuse = std::function<bool(const std::string& op, const std::string& provider)>;
    using Finish = std::function<Decision(const std::string& task, const std::string& phase,
                                          const Json& request, uint64_t position, const T&)>;
    using Slice = std::function<T(size_t group, const T&, uint64_t length)>;

private:
    struct Node {
        Kernel run;
        std::vector<size_t> inputs, reads;
        std::optional<size_t> write, cache;
        bool reusable = false, allowed = false;
        size_t output = 0;
        std::vector<size_t> release;
    };
    struct Direct { struct PhasePlans {}; };
    struct Phase {
        std::vector<Node> nodes;
        std::set<std::string> next;
        bool terminal;
        size_t slots = 0;
        // Owned by the loaded phase, never shared with another binding.
        mutable typename std::conditional_t<std::is_void_v<Planner>, Direct, Planner>::PhasePlans plans;
    };
    struct Flow {
        detail::Layout layout;
        std::string entry;
        std::map<std::string, Phase> phases;
    };
    struct Program {
        std::vector<Recovery> recovery;
        std::map<std::string, Flow> tasks;
        Finish finish;
        SessionMemory memory;
    };
    std::shared_ptr<const Program> program;
    Json report;

public:
    class Cursor final : public Session {
        friend struct Frame;
        std::shared_ptr<const Program> owner;
        std::string task, phase;
        Json request;
        BufferArena arena;
        Bank bank, cache;
        uint64_t position = 0;
        const Flow& flow() const { return owner->tasks.at(task); }

    public:
        Cursor(std::shared_ptr<const Program> p, std::string t, Json input)
            : owner(std::move(p)), task(std::move(t)), request(std::move(input)),
              arena(owner->memory), bank(owner->recovery.size()) {
            phase = flow().entry;
            cache.resize(flow().layout.cache_slots);
        }

        // Derived values are disposable. Never transfer them to another request.
        void discard_reuse() noexcept {
            for (auto& value : cache) value.reset();
        }
        BufferStats buffer_stats() const { return arena.stats(); }
        size_t temporary_slots() const { return flow().phases.at(phase).slots; }

        class Snapshot {
            friend class Cursor;
            std::weak_ptr<const Program> owner;
            std::string task, phase;
            Bank bank;
            uint64_t position;
            explicit Snapshot(const Cursor& c)
                : owner(c.owner), task(c.task), phase(c.phase), bank(c.bank), position(c.position) {}
        };
        Snapshot checkpoint() const { return Snapshot(*this); }

        // Caller must verify input prefix and continuation phase, including any
        // conditioning or sampling state. Restore only into a fresh cursor.
        bool restore_verified(const Snapshot& s, uint64_t length, const std::string& resume,
                              const Slice& slice = {}) {
            if (position || !length || length > s.position || s.owner.lock() != owner ||
                task != s.task || resume.empty() || resume != s.phase || bank.empty()) return false;
            for (size_t i = 0; i < bank.size(); ++i) {
                auto rule = owner->recovery[i];
                if (!s.bank[i] || rule == Recovery::replay ||
                    (length != s.position && (rule != Recovery::truncate || !slice))) return false;
            }
            Bank restored = s.bank;
            if (length != s.position)
                for (size_t i = 0; i < bank.size(); ++i)
                    restored[i] = slice(i, *s.bank[i], length);
            phase = resume;
            bank.swap(restored);
            position = length;
            return true;
        }

        Json step() override { return step_with_budget(0); }
        Json step_with_budget(double ms) override {
            const auto& stage = flow().phases.at(phase);
            Bank values(stage.slots);
            Bank pending = bank;
            // If any callback throws, discard even partially filled cache entries.
            struct Guard {
                Cursor& cursor;
                bool committed = false;
                ~Guard() { if (!committed) cursor.discard_reuse(); }
            } guard{*this};
            // Optional phase preflight shares the ordinary cursor and commit path.
            [[maybe_unused]] auto prepared = [&]() {
                if constexpr (!std::is_void_v<Planner>)
                    return Planner::prepare(stage, request, position, bank, cache, arena);
                else return nullptr;
            }();
            for (size_t i = 0; i < stage.nodes.size(); ++i) {
                const auto& n = stage.nodes[i];
                auto& out = values[n.output];
                if (n.cache && cache[*n.cache]) {
                    out = cache[*n.cache];
                } else {
                    Frame frame{*this, request, position, ms, values, bank, n.inputs, n.reads};
                    if constexpr (std::is_void_v<Planner>) out = n.run(frame);
                    else out = prepared[i](frame);
                    if (n.cache) cache[*n.cache] = out;
                }
                if (n.write) pending[*n.write] = out;
                for (auto slot : n.release) values[slot].reset();
            }
            auto d = owner->finish(task, phase, request, position, *values[stage.nodes.back().output]);
            const bool done = !d.output.is_null();
            if (done ? (!stage.terminal || !d.next.empty()) : !stage.next.count(d.next))
                throw std::runtime_error("illegal execution_plan transition from " + phase);
            if (!d.advance || d.advance > std::numeric_limits<uint64_t>::max() - position ||
                d.unit.empty()) throw std::runtime_error("invalid phase progress");
            Json progress = {{"phase", phase}, {"work", {{"unit", d.unit}, {"count", d.advance}}}};
            if (done) progress["output"] = std::move(d.output);
            else progress["next_phase"] = d.next;

            // Publish only after every callback and the transition have succeeded.
            if (done) discard_reuse();
            else if (!cache.empty()) {
                const auto& invalidate = flow().layout.invalidate;
                for (const auto& n : stage.nodes)
                    if (n.write)
                        for (size_t slot : invalidate[*n.write]) cache[slot].reset();
            }
            guard.committed = true;
            bank.swap(pending);
            phase.swap(d.next);
            position += d.advance;
            return progress;
        }
    };

    PlanModel(const Json& plan, const Binder& bind, Finish finish, AllowReuse allow = {},
              SessionMemory memory = {}) {
        const auto& ir = plan.at("execution_plan");
        if (ir.at("version") != 1 || !finish) throw std::runtime_error("bad execution_plan");
        auto p = std::make_shared<Program>();
        p->memory = std::move(memory);
        p->finish = std::move(finish);
        auto spec = plan.value("state_spec", Json(nullptr));
        auto bindings = plan.value("stage_bindings", Json::object());
        Json active = Json::object();
        std::map<std::string, size_t> groups;
        p->recovery.resize(spec.is_null() ? 0 : spec.at("groups").size(), Recovery::replay);
        std::set<size_t> used;
        for (const auto& [name, state] : ir.at("states").items()) {
            size_t i = state.at("group").template get<size_t>();
            const auto& group = spec.at("groups").at(i);
            if (!used.insert(i).second) throw std::runtime_error("aliased group");
            groups.emplace(name, i);
            const auto& rule = state.at("recovery");
            if (rule == "exact") p->recovery[i] = Recovery::exact;
            else if (rule == "truncate" && group.at("kind") == "paged_kv")
                p->recovery[i] = Recovery::truncate;
            else if (rule != "replay") throw std::runtime_error("unsafe state recovery");
        }
        if (groups.size() != p->recovery.size()) throw std::runtime_error("unmapped group");
        for (const auto& [task, flow] : ir.at("tasks").items()) {
            auto& f = p->tasks[task];
            f.layout.invalidate.resize(groups.size());
            f.entry = flow.at("entry").template get<std::string>();
            for (const auto& [name, stage] : flow.at("phases").items()) {
                auto& phase = f.phases[name];
                phase.next = stage.at("next").template get<std::set<std::string>>();
                phase.terminal = stage.at("terminal").template get<bool>();
                std::map<std::string, size_t> ids;
                std::set<size_t> writes;
                for (const auto& node : stage.at("nodes")) {
                    std::string provider;
                    if (node.contains("slot")) {
                        auto slot = node.at("slot").template get<std::string>();
                        provider = bindings.at(name).at(slot).template get<std::string>();
                        active[name][slot] = provider;
                    }
                    Node n;
                    auto op = node.at("op").template get<std::string>();
                    if (node.contains("reuse") && !node.at("reuse").is_null()) {
                        if (node.at("reuse") != "dependencies")
                            throw std::runtime_error("unknown reuse mode");
                        n.reusable = true;
                        n.allowed = allow && allow(op, provider);
                    }
                    n.run = bind(op, provider);
                    if (!n.run) throw std::runtime_error("unbound operator " + op);
                    for (auto& id : node.value("inputs", std::vector<std::string>{}))
                        n.inputs.push_back(ids.at(id));
                    for (auto& id : node.value("reads", std::vector<std::string>{}))
                        n.reads.push_back(groups.at(id));
                    if (node.contains("write")) {
                        n.write = groups.at(node.at("write").template get<std::string>());
                        if (!writes.insert(*n.write).second) throw std::runtime_error("duplicate write");
                    }
                    if (!ids.emplace(node.at("id").template get<std::string>(), phase.nodes.size()).second)
                        throw std::runtime_error("duplicate node");
                    phase.nodes.push_back(std::move(n));
                }
                if (phase.nodes.empty()) throw std::runtime_error("empty phase");
                phase.slots = f.layout.compile(phase.nodes);
            }
            f.phases.at(f.entry);
            for (auto& entry : f.phases)
                for (auto& next : entry.second.next) f.phases.at(next);
        }
        program = std::move(p);
        report = {{"execution_plan", {{"ir", ir}, {"state_spec", spec}}}};
        if (plan.contains("stage_bindings")) report["stage_bindings"] = active;
    }
    Json load_report() const override { return report; }
    std::unique_ptr<Cursor> start(std::string task, Json input) const {
        return std::make_unique<Cursor>(program, std::move(task), std::move(input));
    }
    std::unique_ptr<Session> open(std::string task, Json input) override {
        return start(std::move(task), std::move(input));
    }
};
} // namespace muxrt::execution
