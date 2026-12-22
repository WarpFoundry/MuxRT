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
    Json input_update = nullptr; // Non-null parks the cursor after this turn commits.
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
        // Optional provider diagnostics. Keep them confined to this row and
        // turn. They cannot override memory or scheduling fields in telemetry.
        void record_work(Json sample) const {
            if (!sample.is_object()) throw std::invalid_argument("expected operator work object");
            samples.push_back(std::move(sample));
        }
        size_t input_count() const { return inputs.size(); }
        size_t state_count() const { return reads.size(); }
        const BufferArena& arena() const { return cursor.arena; }
        const T& input(size_t i) const { return values.at(inputs.at(i)).value(); }
        const std::optional<T>& state(size_t i) const { return bank.at(reads.at(i)); }
    private:
        friend class Cursor;
        Cursor& cursor;
        Json& samples;
        Frame(Cursor& c, Json& work, const Json& r, uint64_t pos, double ms, const Bank& v,
              const Bank& b, const std::vector<size_t>& args, const std::vector<size_t>& states)
            : request(r), position(pos), phase_budget_ms(ms), cursor(c), samples(work), values(v), bank(b),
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
    // Build a replacement request without mutating the live cursor. The provider
    // must preserve the meaning of all already committed positions.
    using Resume = std::function<Json(const Json& request, uint64_t position, const Json& chunk)>;
    using Slice = std::function<T(size_t group, const T&, uint64_t length)>;

private:
    struct Node {
        Kernel run;
        std::vector<size_t> inputs, reads;
        std::optional<size_t> write, cache;
        bool reusable = false, allowed = false;
        size_t output = 0;
        detail::ReleaseRange release;
    };
    struct Direct { struct PhasePlans {}; struct Prepared {}; };
    struct Phase {
        std::vector<Node> nodes;
        detail::Releases<detail::ReleaseState> releases;
        std::vector<size_t> invalidate;
        std::vector<size_t> writes;
        std::set<std::string> next;
        bool terminal;
        size_t slots = 0;
        // Owned by the loaded phase, never shared with another binding.
        mutable typename std::conditional_t<std::is_void_v<Planner>, Direct, Planner>::PhasePlans plans;
    };
    struct Flow {
        size_t cache_slots = 0;
        std::string entry;
        bool step_batch = false;
        std::map<std::string, Phase> phases;
    };
    struct Program {
        std::vector<Recovery> recovery;
        std::map<std::string, Flow> tasks;
        Finish finish;
        Resume resume;
        SessionMemory memory;
    };
    std::shared_ptr<const Program> program;
    Json report;

public:
    class Cursor final : public Session {
        friend struct Frame;
        friend class PlanModel;
        std::shared_ptr<const Program> owner;
        std::string task, phase;
        Json request;
        BufferArena arena;
        Bank bank, cache;
        // Only empty storage survives a turn, never a temporary or a pending handle.
        Bank spare_values, spare_pending;
        uint64_t position = 0;
        bool waiting = false;
        const Flow& flow() const { return owner->tasks.at(task); }

    public:
        Cursor(std::shared_ptr<const Program> p, std::string t, Json input)
            : owner(std::move(p)), task(std::move(t)), request(std::move(input)),
              arena(owner->memory), bank(owner->recovery.size()) {
            phase = flow().entry;
            cache.resize(flow().cache_slots);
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
        Snapshot checkpoint() const {
            if (waiting) throw std::logic_error("cannot detach an input boundary from its cursor");
            return Snapshot(*this);
        }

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

    private:
        // One transaction per cursor, regardless of whether a kernel serves one
        // or multiple rows. Never publish pending state until finish succeeds.
        struct Turn {
            Cursor& c;
            const Phase& stage;
            Bank values, pending;
            Json samples;
            typename std::conditional_t<std::is_void_v<Planner>, Direct, Planner>::Prepared prepared;
            bool committed = false;

            explicit Turn(Cursor& cursor)
                : c(cursor), stage(c.flow().phases.at(c.phase)),
                  values(std::move(c.spare_values)), pending(std::move(c.spare_pending)) {
                values.resize(stage.slots);
                pending.resize(c.bank.size());
                // Readers always use c.bank. Carry only groups this phase will
                // not replace, leaving committed handles untouched on failure.
                if (stage.writes.size() == pending.size()) return;
                size_t next = 0;
                for (auto group : stage.writes) {
                    std::copy(c.bank.begin()+next, c.bank.begin()+group, pending.begin()+next);
                    next = group+1;
                }
                std::copy(c.bank.begin()+next, c.bank.end(), pending.begin()+next);
            }
            bool same_phase(const Turn& other) const {
                return c.task == other.c.task && c.phase == other.c.phase;
            }
            Turn(const Turn&) = delete;
            ~Turn() {
                if (!committed) c.discard_reuse();
                pending.clear();
                values.clear();
                c.spare_pending = std::move(pending);
                c.spare_values = std::move(values);
            }
            void prepare() {
                if (c.waiting) throw std::logic_error("execution cursor needs input");
                if constexpr (!std::is_void_v<Planner>)
                    prepared = Planner::prepare(stage, c.request, c.position, c.bank, c.cache, c.arena);
            }
            Frame frame(size_t i, double ms) {
                const auto& n = stage.nodes[i];
                return Frame{c, samples, c.request, c.position, ms, values, c.bank, n.inputs, n.reads};
            }
            std::optional<T>& output(size_t i) { return values[stage.nodes[i].output]; }
            void publish(size_t i) {
                const auto& n = stage.nodes[i];
                auto& out = output(i);
                if (n.cache) c.cache[*n.cache] = out;
                for (auto j = n.release.first; j < n.release.end; ++j) {
                    const auto& source = stage.releases.actions[j];
                    auto& value = values[source.slot];
                    if (source.write) pending[*source.write] = std::move(value);
                    value.reset();
                }
            }
            bool reuse(size_t i) {
                auto slot = stage.nodes[i].cache;
                if (!slot || !c.cache[*slot]) return false;
                output(i) = c.cache[*slot];
                publish(i);
                return true;
            }
            void single(size_t i, double ms) {
                auto args = frame(i, ms);
                if constexpr (std::is_void_v<Planner>) output(i) = stage.nodes[i].run(args);
                else output(i) = prepared[i](args);
                publish(i);
            }
            Json finish() {
                auto progress = c.commit(stage, values, pending, std::move(samples));
                committed = true;
                return progress;
            }
        };

        Json commit(const Phase& stage, Bank& values, Bank& pending, Json&& samples) {
            auto d = owner->finish(task, phase, request, position, *values[stage.nodes.back().output]);
            const bool done = !d.output.is_null();
            const bool park = !d.input_update.is_null();
            if (park && (done || !owner->resume))
                throw std::runtime_error("invalid execution_plan input boundary");
            if (done ? (!stage.terminal || !d.next.empty()) : !stage.next.count(d.next))
                throw std::runtime_error("illegal execution_plan transition from " + phase);
            if (!d.advance || d.advance > std::numeric_limits<uint64_t>::max() - position ||
                d.unit.empty()) throw std::runtime_error("invalid phase progress");
            Json progress = {{"phase", phase}, {"work", {{"unit", d.unit}, {"count", d.advance}}}};
            if (!samples.is_null()) progress["telemetry"]["operators"] = std::move(samples);
            if (done) progress["output"] = std::move(d.output);
            else {
                progress["next_phase"] = d.next;
                if (park) progress["input_boundary"] = {{"update",std::move(d.input_update)}};
                else if (flow().step_batch) progress["batch_key"] = d.next;
            }

            // Publish only after every callback and the transition have succeeded.
            if (done) discard_reuse();
            else for (size_t slot : stage.invalidate) cache[slot].reset();
            // The final result stays available to finish until the transition is validated.
            const auto& last = stage.nodes.back();
            if (last.write) pending[*last.write] = std::move(values[last.output]);
            if constexpr (!std::is_void_v<Planner>) Planner::commit(pending,d.advance);
            bank.swap(pending);
            phase.swap(d.next);
            waiting = park;
            position += d.advance;
            return progress;
        }

    public:
        void append(const Json& chunk) override {
            if (!waiting) throw std::logic_error("execution cursor is not waiting");
            auto updated = owner->resume(request, position, chunk);
            // Rejected chunks leave the old request, reusable values and pages intact.
            discard_reuse();
            request.swap(updated);
            waiting = false;
        }
        Json step() override { return step_with_budget(0); }
        Json step_with_budget(double ms) override {
            Turn turn(*this);
            turn.prepare();
            for (size_t i = 0; i < turn.stage.nodes.size(); ++i)
                if (!turn.reuse(i)) turn.single(i, ms);
            return turn.finish();
        }
    };

protected:
    using PendingTurn = typename Cursor::Turn;
    Cursor& owned_cursor(Session* session, const PlanModel* alternate = nullptr) const {
        auto* cursor = dynamic_cast<Cursor*>(session);
        if (!cursor || (cursor->owner != program && (!alternate || cursor->owner != alternate->program)))
            throw std::invalid_argument("foreign execution cursor");
        return *cursor;
    }

public:
    PlanModel(const Json& plan, const Binder& bind, Finish finish, AllowReuse allow = {},
              SessionMemory memory = {}, Resume resume = {}) {
        const auto& ir = plan.at("execution_plan");
        if (ir.at("version") != 1 || !finish) throw std::runtime_error("bad execution_plan");
        auto p = std::make_shared<Program>();
        p->memory = std::move(memory);
        p->finish = std::move(finish);
        p->resume = std::move(resume);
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
            if (plan.contains("step_batch"))
                f.step_batch = plan.at("step_batch").value(task, size_t(1)) > 1;
            detail::Layout layout;
            layout.invalidate.resize(groups.size());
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
                phase.writes.assign(writes.begin(), writes.end());
                phase.slots = layout.compile(phase.nodes, phase.releases);
            }
            f.phases.at(f.entry);
            f.cache_slots = layout.cache_slots;
            // Compile after all phases: a writer can invalidate cached readers
            // from a later binding, including transitive readers of several groups.
            for (auto& entry : f.phases) {
                auto& stage = entry.second;
                for (auto& next : stage.next) f.phases.at(next);
                std::set<size_t> affected;
                for (auto group : stage.writes) {
                    const auto& slots = layout.invalidate[group];
                    affected.insert(slots.begin(), slots.end());
                }
                stage.invalidate.assign(affected.begin(), affected.end());
            }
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
