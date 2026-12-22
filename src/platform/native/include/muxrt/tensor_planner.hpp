// Device-neutral phase planning. Operators supply shape rules and ordered
// implementations for a provider already admitted by stage placement.
#pragma once
#include "execution_plan.hpp"
#include "tensor.hpp"
#include "tensor_tuning.hpp"
#include "shape_buckets.hpp"

namespace muxrt::execution {
// The package must encode every request/position dependency of inference
// and eligibility. An absent signature requests ordinary dynamic planning.
struct TensorProfiles {
    using Signature = std::function<std::optional<Shape>(const Json&, uint64_t)>;
    const size_t capacity;
    const Signature signature;
    struct Stats { uint64_t hits = 0, misses = 0, evictions = 0, bypasses = 0; };
    Stats stats;
    TensorProfiles(size_t limit, Signature key) : capacity(limit), signature(std::move(key)) {
        if (!capacity || !signature) throw std::invalid_argument("invalid tensor profiles");
    }
};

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

// The provider certifies which rows can share one launch. A missing key
// requests the ordinary single-row variant for this invocation.
struct TensorBatch {
    struct Row {
        TensorModel::Frame frame;
        const TensorSpec& output;
        void* destination;
        const void* stage = nullptr;
    };
    size_t limit;
    std::function<std::optional<Shape>(const TensorModel::Frame&, const TensorSpec&)> group;
    std::function<void(const std::vector<Row>&)> launch;
    // Only the same provider-owned batch object may join two physical plans.
    // Nonzero order is a logical position, independent of lowering or fusion.
    size_t order = 0;
};

struct TensorOp {
    using Infer = std::function<TensorSpec(const ShapeContext&)>;
    Infer infer;
    std::vector<TensorVariant> variants;
    std::shared_ptr<TensorTuning> tuning;
    std::string identity;
    std::shared_ptr<const TensorBatch> batch;
    std::shared_ptr<TensorProfiles> profiles;
    std::shared_ptr<const RowLayout> pages;
    std::optional<size_t> scratch;
    // A state input initializes missing state into a transient value. Once
    // committed, readers share the original lease for this turn only.
    using StateObserver = std::function<void(const TensorModel::Frame&, const TensorSpec&)>;
    StateObserver state_input;
    bool paired = false;
    template<class Bank> static void commit(Bank& bank, uint64_t advance) {
        // Validate all groups before publishing any one of them.
        for (const auto& value:bank)
            if (value && value->history() && !value->history()->valid_advance(advance))
                throw std::invalid_argument("page extent differs from phase advance");
        for (auto& value:bank) if (value) value->commit();
    }
    explicit operator bool() const { return infer && !variants.empty(); }

    struct Step {
        TensorSpec output;
        const TensorVariant* variant;
        TensorTuning* tuning;
        std::vector<const TensorVariant*> eligible;
        std::string key;
        std::shared_ptr<const RowLayout> pages;
        std::optional<size_t> scratch;
        const StateObserver* borrowed = nullptr;
        bool paired = false;
        Tensor allocate(const TensorModel::Frame& frame) const {
            if (borrowed) throw std::logic_error("cannot allocate a borrowed state input");
            if (paired) return Tensor(output, frame.arena().claim_pair(scratch.value(), output.bytes()));
            if (scratch) return Tensor(output, frame.arena().claim(*scratch, output.bytes()));
            if (!pages) return Tensor(output, frame.allocate(output.bytes()));
            const auto& prior=frame.state(0);
            auto count=pages->rows(frame.position,output.shape());
            if (prior && !(prior->spec()==output)) {
                const auto& old=prior->spec();
                if (!pages->leading_rows || old.dtype()!=output.dtype() || !old.contiguous() ||
                    old.shape().size()!=output.shape().size() ||
                    !std::equal(old.shape().begin()+1,old.shape().end(),output.shape().begin()+1))
                    throw std::invalid_argument("changed page format");
            }
            auto row=PagedRow::stage(pages,prior ? prior->history() : nullptr,frame.arena(),
                                     frame.position,output.bytes()/count,count,[&](auto n) { return frame.allocate(n); });
            return Tensor(output,std::move(row));
        }
        Tensor operator()(const TensorModel::Frame& frame) const {
            if (borrowed) {
                // Cached plans never retain a tensor or a cursor address.
                const auto& prior = frame.state(0);
                if (!prior || prior->history() || !(prior->spec() == output))
                    throw std::invalid_argument("incompatible recurrent input");
                (*borrowed)(frame, output);
                return *prior;
            }
            Tensor result=allocate(frame);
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
        Step step{std::move(spec), nullptr, nullptr, {}, {}, pages, scratch};
        step.paired = paired;
        if (state_input && ctx.state(0)) {
            if (!(*ctx.state(0) == step.output))
                throw std::invalid_argument("incompatible recurrent input");
            step.borrowed = &state_input;
            return step;
        }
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

    struct Plan {
        std::vector<Step> steps;
        uint64_t peak = 0;
        // Fold validated writes into one capacity bound and at most one
        // interior-offset bound per width. Aligned runs can span pages.
        uint64_t last_start = UINT64_MAX;
        std::map<uint32_t, uint32_t> max_offset;
        void record_write(const RowLayout& layout, uint64_t extent) {
            last_start = std::min(last_start, layout.capacity - extent);
            if (extent == 1 || layout.contiguous) return;
            uint32_t limit = extent >= layout.width ? 0 : layout.width - extent;
            auto it = max_offset.emplace(layout.width, limit).first;
            it->second = std::min(it->second, limit);
        }
        void validate_position(uint64_t pos) const {
            if (pos > last_start) throw std::length_error("tensor block exceeds page or capacity");
            for (auto [width, limit] : max_offset)
                if (pos % width > limit)
                    throw std::length_error("tensor block exceeds page or capacity");
        }
    };
    struct PhasePlans {
        struct Entry {
            uint64_t age;
            std::shared_ptr<const Plan> plan;
        };
        // A phase owns immutable bindings. Only distinct page widths and
        // reusable outputs affect its cache lookup after the first plan.
        struct Index {
            std::vector<uint32_t> widths;
            std::vector<std::pair<size_t,size_t>> reusable;
        };
        std::optional<Index> index;
        uint64_t clock = 0;
        // The loaded phase already fixes the provider and session memory domain.
        // Compare the small signature and page classes before inspecting state
        // layouts. Retain immutable descriptors only, never tensors or arena addresses.
        struct Key {
            Shape signature;
            std::string boundaries;
            std::vector<std::optional<TensorSpec>> states;
        };
        // A lookup borrows the cursor bank only for the duration of find().
        // The map owns layout descriptors on insertion, never live buffers.
        struct Lookup {
            const Shape& signature;
            const std::string& boundaries;
            const std::vector<std::optional<Tensor>>& states;
        };
        struct Less {
            using is_transparent = void;
            static const TensorSpec& spec(const Tensor& t) { return t.spec(); }
            static const TensorSpec& spec(const TensorSpec& s) { return s; }

            template<class A, class B>
            bool operator()(const A& a, const B& b) const {
                if (a.signature != b.signature) return a.signature < b.signature;
                if (a.boundaries != b.boundaries) return a.boundaries < b.boundaries;
                if (a.states.size() != b.states.size()) return a.states.size() < b.states.size();
                for (size_t i = 0; i < a.states.size(); ++i) {
                    const auto& x = a.states[i];
                    const auto& y = b.states[i];
                    if (bool(x) != bool(y)) return !x;
                    if (x && !(spec(*x) == spec(*y))) return spec(*x) < spec(*y);
                }
                return false;
            }
        };
        std::map<Key, Entry, Less> entries;
    };
    struct Prepared {
        Plan dynamic;
        std::shared_ptr<const Plan> cached;
        const Step& operator[](size_t i) const { return (cached ? *cached : dynamic).steps[i]; }
    };

    template<class Stage, class Bank>
    static Prepared prepare(const Stage& stage, const Json& request, uint64_t position,
                            const Bank& bank, const Bank& cache, const BufferArena& arena) {
        uint64_t live = 0;
        const auto capacity = arena.stats().capacity;
        // Committed values stay live through the decision, even when overwritten.
        // A restored snapshot can still belong to a different reservation.
        std::vector<std::pair<uintptr_t, size_t>> addresses;
        addresses.reserve(bank.size());
        for (size_t i = 0; i < bank.size(); ++i)
            if (bank[i]) addresses.emplace_back(reinterpret_cast<uintptr_t>(bank[i]->data()), i);
        // For aliases keep the first bank entry, as in the original bank walk.
        if (!std::is_sorted(addresses.begin(), addresses.end()))
            std::sort(addresses.begin(), addresses.end());
        for (size_t i = 0; i < addresses.size(); ++i)
            if (!i || addresses[i].first != addresses[i-1].first)
                live += bank[addresses[i].second]->charge_in(arena);
        auto& plans = stage.plans;
        const auto& profiles = stage.nodes.front().run.profiles;
        std::optional<Shape> signature;
        PhasePlans::Key key;
        if (profiles) {
            signature = profiles->signature(request, position);
            if (signature) {
                key.signature = std::move(*signature);
                // The activation shape can stay constant while a page boundary
                // changes allocation cost. Do not reuse an interior budget there.
                if (!plans.index) {
                    PhasePlans::Index index;
                    std::set<uint32_t> widths;
                    for (size_t i = 0; i < stage.nodes.size(); ++i) {
                        const auto& node = stage.nodes[i];
                        // A direct writer allocates only on the first turn. The
                        // required prior state already distinguishes that turn.
                        if (node.run.pages && !node.run.pages->contiguous)
                            widths.insert(node.run.pages->width);
                        if (node.cache) index.reusable.emplace_back(i, *node.cache);
                    }
                    index.widths.assign(widths.begin(), widths.end());
                    plans.index.emplace(std::move(index));
                }
                for (auto width : plans.index->widths)
                    key.boundaries.push_back(!position ? 0 : position%width ? 1 : 2);
                auto item = plans.entries.find(PhasePlans::Lookup{key.signature, key.boundaries, bank});
                if (item != plans.entries.end()) {
                    const auto& plan = *item->second.plan;
                    plan.validate_position(position);
                    if (plan.peak > capacity - live)
                        throw std::length_error("phase exceeds session memory");
                    for (const auto& [i, slot] : plans.index->reusable) {
                        if (cache[slot] && !(cache[slot]->spec() == plan.steps[i].output))
                            throw std::invalid_argument("reusable tensor changed shape, dtype or layout");
                    }
                    item->second.age = ++plans.clock;
                    ++profiles->stats.hits;
                    return {{}, item->second.plan};
                }
                key.states.reserve(bank.size());
                for (const auto& value : bank) {
                    if (value) key.states.emplace_back(value->spec());
                    else key.states.emplace_back();
                }
                ++profiles->stats.misses;
            } else ++profiles->stats.bypasses;
        }
        Plan plan;
        auto& steps = plan.steps;
        steps.reserve(stage.nodes.size());
        std::vector<const TensorSpec*> slots(stage.slots);
        std::vector<uint64_t> transient(stage.slots);
        const auto baseline = live;
        ShapeContext ctx{request, position, arena.domain(), {}, {}};
        for (const auto& node : stage.nodes) {
            if (node.run.profiles != profiles)
                throw std::invalid_argument("inconsistent phase profile policy");
            ctx.inputs.clear();
            ctx.states.clear();
            for (auto i : node.inputs) ctx.inputs.push_back(slots.at(i));
            for (auto i : node.reads) ctx.states.push_back(bank[i] ? &bank[i]->spec() : nullptr);
            if (node.run.state_input && (node.reads.size() != 1 || !node.inputs.empty() ||
                    node.cache || node.write || node.run.pages || node.run.batch))
                throw std::invalid_argument("expected a read-only recurrent input");
            auto spec = node.run.infer(ctx);
            if (spec.domain() != ctx.domain) throw std::invalid_argument("wrong tensor output domain");
            if (node.cache && cache[*node.cache] && !(cache[*node.cache]->spec() == spec))
                throw std::invalid_argument("reusable tensor changed shape, dtype or layout");

            // Unrelated snapshots and fragmentation remain subject to the allocator's hard limit.
            const auto& pages=node.run.pages;
            if (pages && (!node.write || node.reads.empty() || node.reads.front()!=*node.write ||
                          !spec.contiguous()))
                throw std::invalid_argument("paged output must append to its own state");
            const auto extent = pages ? pages->rows(position,spec.shape()) : 1;
            if (pages && signature) plan.record_write(*pages, extent);
            // The committed bank was charged before the walk. Reserve the
            // initializer only on a miss, even with a fixed scratch layout.
            const bool borrow = node.run.state_input && ctx.state(0);
            const auto charge = borrow ? 0 : pages ? pages->growth(position,spec.bytes()/extent,extent)
                                                   : BufferArena::charge(spec.bytes());
            if (charge > capacity - live) throw std::length_error("phase exceeds session memory");
            live += charge;
            plan.peak = std::max(plan.peak, live - baseline);
            transient[node.output] = node.write ? 0 : charge;
            steps.push_back(node.run.select(ctx, std::move(spec)));
            slots[node.output] = &steps.back().output;
            for (auto j = node.release.first; j < node.release.end; ++j) {
                auto i = stage.releases.actions[j].slot;
                live -= transient[i];
                slots[i] = nullptr;
            }
        }
        if (!signature) return {std::move(plan), {}};
        if (plans.entries.size() == profiles->capacity) {
            plans.entries.erase(std::min_element(plans.entries.begin(), plans.entries.end(),
                [](const auto& a, const auto& b) { return a.second.age < b.second.age; }));
            ++profiles->stats.evictions;
        }
        auto stored = std::make_shared<const Plan>(std::move(plan));
        plans.entries.emplace(std::move(key), PhasePlans::Entry{++plans.clock, stored});
        return {{}, std::move(stored)};
    }
};

class TensorRegistry {
    using Key = std::pair<std::string, std::string>;
    std::map<Key, TensorOp> ops;
    std::shared_ptr<TensorProfiles> profiles;
public:
    TensorRegistry() = default;
    explicit TensorRegistry(std::shared_ptr<TensorProfiles> p) : profiles(std::move(p)) {}
    void add(std::string op, std::string provider, TensorOp::Infer infer,
             std::vector<TensorVariant> variants, std::shared_ptr<TensorTuning> tuning = {}) {
        if (op.empty() || !infer || variants.empty()) throw std::invalid_argument("incomplete tensor op");
        std::set<std::string> names;
        for (const auto& v : variants)
            if (v.name.empty() || !v.supports || !v.launch || !names.insert(v.name).second)
                throw std::invalid_argument("invalid tensor implementation");
        auto identity = Json::array({op, provider}).dump();
        if (!ops.emplace(Key{std::move(op), std::move(provider)},
                         TensorOp{std::move(infer), std::move(variants), std::move(tuning), std::move(identity), {}, profiles, {}, {}, {}}).second)
            throw std::invalid_argument("duplicate tensor op and provider");
    }
    void bind_state_input(const std::string& op, const std::string& provider,
                          TensorOp::StateObserver observe = [](const auto&, const auto&) {}) {
        auto& target = ops.at({op, provider});
        if (!observe || target.state_input || target.pages || target.batch || target.paired)
            throw std::invalid_argument("invalid recurrent input binding");
        target.state_input = std::move(observe);
    }
    void bind_recurrent_pair(const std::string& op, const std::string& provider, size_t first) {
        auto& target = ops.at({op, provider});
        if (target.state_input) throw std::invalid_argument("cannot pair a borrowed state input");
        bind_scratch(op, provider, first);
        target.paired = true;
    }
    void bind_scratch(const std::string& op, const std::string& provider, size_t slot) {
        auto& target = ops.at({op, provider});
        if (target.pages || target.scratch) throw std::invalid_argument("duplicate tensor layout");
        target.scratch = slot;
    }
    void append_rows(const std::string& op, const std::string& provider, RowLayout layout) {
        auto& target=ops.at({op,provider});
        layout.count();
        if (target.pages || target.scratch || target.state_input) throw std::invalid_argument("duplicate page layout");
        target.pages=std::make_shared<const RowLayout>(std::move(layout));
    }
    void add_batch(const std::string& op, const std::string& provider, TensorBatch batch) {
        bind_batch(op, provider, std::make_shared<const TensorBatch>(std::move(batch)));
    }
    void bind_batch(const std::string& op, const std::string& provider,
                    std::shared_ptr<const TensorBatch> batch) {
        auto& target = ops.at({op, provider});
        if (target.batch || target.state_input || !batch || batch->limit < 2 || !batch->group || !batch->launch)
            throw std::invalid_argument("invalid or duplicate tensor batch implementation");
        target.batch = std::move(batch);
    }
    TensorOp operator()(const std::string& op, const std::string& provider) const {
        auto it = ops.find({op, provider});
        return it == ops.end() ? TensorOp{} : it->second;
    }
};

// Assign slots after lowering, from physical edges and trusted maximum byte
// charges. Exclude state writers and caches whose leases can outlive the turn.
// Each transient operator must have a unique registry key within the phase.
inline std::vector<uint64_t> bind_scratch(const Json& nodes,
                                          const std::map<std::string,uint64_t>& sizes,
                                          TensorRegistry& registry,
                                          const Json* assignments=nullptr,
                                          uint64_t* workspace=nullptr) {
    if (assignments && (!assignments->is_array() || assignments->size()!=sizes.size()))
        throw std::invalid_argument("scratch assignment count mismatch");
    struct Layout {
        std::vector<uint64_t> slots;
        std::vector<std::pair<std::string,size_t>> assignments;
        uint64_t total=0;
    };
    auto plan=[&](bool best_fit) {
        Layout layout;
        auto& slots=layout.slots;
        std::map<std::string,size_t> uses,bound;
        std::vector<size_t> free;
        for (const auto& node:nodes)
            for (const auto& arg:node.at("inputs")) ++uses[arg.get<std::string>()];
        auto release=[&](const std::string& id) {
            auto it=bound.find(id);
            if (it!=bound.end() && !uses[id]) {
                free.push_back(it->second);
                bound.erase(it);
            }
        };
        for (const auto& node:nodes) {
            std::string id=node.at("id");
            if (sizes.count(id)) {
                if (node.contains("write") || (node.contains("reuse") && !node.at("reuse").is_null()))
                    throw std::invalid_argument("persistent tensor cannot use scratch");
                uint64_t bytes=BufferArena::charge(sizes.at(id));
                if (assignments) {
                    // A slot is free only after its final consumer has executed.
                    // Recompute sizes locally and require dense first-use numbering.
                    const auto& value=assignments->at(layout.assignments.size());
                    if (!value.is_number_unsigned() || value.get<uint64_t>()>slots.size())
                        throw std::invalid_argument("invalid scratch slot");
                    auto slot=value.get<size_t>();
                    if (slot==slots.size()) {
                        free.push_back(slot);
                        slots.push_back(0);
                    } else {
                        auto it=std::find(free.begin(),free.end(),slot);
                        if (it==free.end()) throw std::invalid_argument("overlapping scratch lifetimes");
                        std::iter_swap(it,free.end()-1);
                    }
                } else if (free.empty()) {
                    free.push_back(slots.size());
                    slots.push_back(0);
                } else if (best_fit) {
                    // Prefer the least growth, then the smallest fitting slot.
                    auto cost=[&](size_t i) {
                        return std::make_pair(bytes-std::min(bytes,slots[i]),slots[i]);
                    };
                    auto best=std::min_element(free.begin(),free.end(),
                        [&](size_t a,size_t b){return cost(a)<cost(b);});
                    std::iter_swap(best,free.end()-1);
                }
                auto slot=free.back();
                free.pop_back();
                slots[slot]=std::max(slots[slot],bytes);
                bound[id]=slot;
                layout.assignments.emplace_back(node.at("op").get<std::string>(),slot);
            }
            for (const auto& arg:node.at("inputs")) {
                auto name=arg.get<std::string>();
                --uses.at(name);
                release(name);
            }
            release(id);
        }
        for (auto size:slots) layout.total=workspace_sum(layout.total,size);
        return layout;
    };
    // The builder budgets a stack of free slots. Keep that bound even if
    // local best-fit decisions would increase the total reservation.
    auto stack=plan(false), fitted=assignments ? Layout{} : plan(true);
    if (stack.assignments.size()!=sizes.size())
        throw std::invalid_argument("unknown scratch output");
    auto& chosen=!assignments && fitted.total<stack.total ? fitted : stack;
    auto total=workspace_sum(workspace ? *workspace : 0,chosen.total);
    for (const auto& [op,slot]:chosen.assignments) registry.bind_scratch(op,"",slot);
    if (workspace) *workspace=total;
    return std::move(chosen.slots);
}
} // namespace muxrt::execution
