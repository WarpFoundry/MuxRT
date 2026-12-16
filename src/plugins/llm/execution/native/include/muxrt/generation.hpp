// ABI 1 autoregressive execution. A model supplies only the batched forward.
// The runner owns per-request positions, sampling and page lifetimes.
#pragma once
#include <muxrt/model_worker.hpp>
#include <muxrt/page_table.hpp>
#include <muxrt/sampling.hpp>
#include <chrono>
#include <optional>

namespace muxrt::llm {
struct Limits {
    uint32_t vocab, context, sessions, page_tokens, chunk, batch_tokens;
    uint32_t min_prefill_chunk = 1;
    // Zero disables combining an incoming prefill with a live decode.
    uint32_t mixed_chunk = 0;

    uint32_t pages() const {
        if (!context || !sessions || !page_tokens || !chunk || chunk > batch_tokens ||
            !min_prefill_chunk || min_prefill_chunk > chunk || !vocab || vocab > INT32_MAX ||
            (mixed_chunk && (mixed_chunk < min_prefill_chunk || mixed_chunk > chunk)))
            throw std::invalid_argument("invalid generation limits");
        const uint64_t total = uint64_t(sessions) * (1 + (context - 1) / page_tokens);
        if (total > UINT32_MAX) throw std::length_error("too many cache pages");
        return static_cast<uint32_t>(total);
    }
};

// A forward can return control without publishing partial KV or tokens.
// The model owns its payload. Never retain borrowed page views in it.
struct PrefillState {
    explicit PrefillState(uint32_t completed) : layers(completed) {}
    virtual ~PrefillState() = default;
    // Only compatible continuations may share a step. Empty means resume alone.
    std::string batch_key;
    const uint32_t layers;
};

struct Row {
    const int32_t* tokens; // exactly cache.pending input tokens
    PageView cache;
    bool need_logits;
    // Optional device argmax. Write a token and return empty logits, or
    // leave this untouched and return the full vocabulary as usual.
    int32_t* greedy_token = nullptr;
    const PrefillState* resume = nullptr;
    // Prefill only. Set to a fresh payload and return empty logits to pause.
    std::unique_ptr<PrefillState>* pause = nullptr;
    // All rows share a start time, even if the model splits the batch.
    // A present timestamp with zero milliseconds means the grant expired.
    std::optional<std::chrono::steady_clock::time_point> budget_start = std::nullopt;
    // Separate opt-in so prefill-only implementations keep their existing checks.
    std::unique_ptr<PrefillState>* decode_pause = nullptr;
};

class Generation : public Model, public StepBatch {
    const Limits limits_;
    SessionStorage* storage_;
    std::vector<std::unique_ptr<PagePool>> pools_;
    std::vector<bool> occupied_;

    uint32_t next_slot() const {
        if (pools_.size() == 1) return 0;
        uint32_t candidate = UINT32_MAX;
        for (uint32_t i = 0; i < pools_.size(); ++i) {
            if (occupied_[i]) continue;
            if (storage_->available(i)) return i;
            if (candidate == UINT32_MAX) candidate = i;
        }
        if (candidate == UINT32_MAX) throw std::length_error("no free storage slot");
        return candidate;
    }
    uint32_t active_ = 0;

    class Sequence final : public Session {
        Generation& owner_;
        Sampler sampler_;
        std::vector<int32_t> prompt_, output_, stops_;
        uint32_t limit_, chunk_;
        bool mixed_ = false, stream_ = false;
    public:
        bool belongs_to(const Generation& owner) const { return &owner == &owner_; }
        const uint32_t slot;
        PageTable table;
        // Destruction rolls the pending write back before releasing the table.
        std::optional<PageTable::Append> held;
        std::unique_ptr<PrefillState> state;
        Sequence(Generation& owner, const Json& input)
            : owner_(owner), sampler_(SamplingParams::from(input)), slot(owner.next_slot()),
              table(*owner.pools_[slot]) {
            const auto& ids = input.at("input_ids");
            const auto& limit = input.at("max_new_tokens");
            if (!ids.is_array() || ids.empty() || ids.size() > owner.limits_.context ||
                !limit.is_number_integer() || !limit.get<uint64_t>() ||
                limit.get<uint64_t>() > owner.limits_.context - ids.size() + 1)
                throw std::invalid_argument("generation exceeds context or has empty input");
            limit_ = limit.get<uint32_t>();
            stream_ = input.value("stream", false);
            chunk_ = owner.limits_.chunk;
            if (input.contains("prefill_chunk")) {
                const auto& cap = input.at("prefill_chunk");
                if (!cap.is_number_integer() || cap.get<uint64_t>() < owner.limits_.min_prefill_chunk ||
                    cap.get<uint64_t>() > chunk_)
                    throw std::invalid_argument("prefill_chunk outside model limits");
                chunk_ = cap.get<uint32_t>();
            }
            if (input.contains("mix_prefill_decode")) {
                mixed_ = input.at("mix_prefill_decode").get<bool>();
                if (mixed_ && !owner.limits_.mixed_chunk)
                    throw std::invalid_argument("mixed generation turns unsupported by this plan");
                if (mixed_) chunk_ = std::min(chunk_, owner.limits_.mixed_chunk);
            }
            auto read = [&](const Json& values, std::vector<int32_t>& tokens) {
                if (!values.is_array()) throw std::invalid_argument("expected token array");
                for (const auto& id : values) {
                    if (!id.is_number_integer() || id.get<uint64_t>() >= owner.limits_.vocab)
                        throw std::invalid_argument("token outside vocabulary");
                    tokens.push_back(id.get<int32_t>());
                }
            };
            read(ids, prompt_);
            if (input.contains("stop_ids")) read(input.at("stop_ids"), stops_);
            ++owner_.active_;
            if (owner_.storage_) {
                owner_.occupied_[slot] = true;
                owner_.storage_->touch(slot, true);
            }
        }
        ~Sequence() override {
            --owner_.active_;
            if (owner_.storage_ && (owner_.pools_.size() > 1 || !owner_.active_)) {
                owner_.occupied_[slot] = false;
                owner_.storage_->touch(slot, false);
            }
        }
        bool prefill() const { return table.length() < prompt_.size(); }
        uint32_t work() const {
            if (!prefill()) return 1;
            // Split each original window evenly. This keeps its boundaries
            // and avoids a tiny final turn just above a multiple of the cap.
            const auto window = owner_.limits_.chunk;
            const auto left = std::min<uint32_t>(window - table.length() % window,
                                                  prompt_.size() - table.length());
            const auto turns = 1 + (left - 1) / chunk_;
            return 1 + (left - 1) / turns;
        }
        // A newly opened chunked prompt can join an already running decode
        // on its first projection. Reserve its pages once, then offer the
        // pending window without exposing uncomputed KV to the session.
        bool offer_first() const {
            return mixed_ && !held && !table.length() && work() < prompt_.size();
        }
        Json reserve(PageTable::Append& write) {
            held.emplace(std::move(write));
            return {{"phase","reserve_pages"}, {"next_phase","prefill"}, {"batch_key","mixed"},
                    {"work",{{"unit","pages"},{"count",held->view().count}}},
                    {"telemetry",{{"cached_tokens",0},
                                  {"next_batch_work",{{"units",work()},{"limit",owner_.limits_.batch_tokens}}}}}};
        }
        bool greedy() const { return sampler_.greedy(); }
        Row row(PageView cache) const {
            return {prefill() ? prompt_.data() + cache.committed : &output_.back(),
                    cache, cache.committed + cache.pending >= prompt_.size()};
        }
        Json suspend(PageTable::Append& write, std::unique_ptr<PrefillState> next) {
            const auto advanced = next->layers - (state ? state->layers : 0);
            if (!held) held.emplace(std::move(write));
            state = std::move(next);
            Json reply = {{"phase", prefill() ? "prefill_layers" : "decode_layers"},
                          {"next_phase", prefill() ? "prefill" : "decode"},
                    {"work", {{"unit","layers"}, {"count",advanced}}},
                    {"telemetry", {{"cached_tokens", table.length()}, {"completed_layers",state->layers}}}};
            if (!state->batch_key.empty()) {
                reply["batch_key"] = state->batch_key;
                reply["telemetry"]["next_batch_work"] = {{"units",work()}, {"limit",owner_.limits_.batch_tokens}};
            }
            return reply;
        }
        Json finish(const Row& input, const std::vector<float>& logits) {
            const auto& cache = input.cache;
            Json reply = {{"phase", cache.committed < prompt_.size() ? "prefill" : "decode"},
                          {"work", {{"unit", "tokens"}, {"count", cache.pending}}},
                          {"telemetry", {{"cached_tokens", table.length()}}}};
            if (input.need_logits) {
                reply["tokens"] = 1;
                const auto token = logits.empty() ? *input.greedy_token : sampler_.pick(logits.data(), logits.size());
                output_.push_back(token);
                if (output_.size() == limit_ || std::find(stops_.begin(), stops_.end(), token) != stops_.end()) {
                    reply["output"] = {{"token_ids", std::move(output_)}};
                    return reply;
                }
                if (stream_) reply["delta"] = {{"index", output_.size() - 1}, {"token_id", token}};
            }
            // Offer a common key only between complete token windows.
            // Layer continuations retain their private resume key.
            reply["next_phase"] = prefill() ? "prefill" : "decode";
            reply["batch_key"] = mixed_ && !input.budget_start ? "mixed" : (prefill() ? "prefill" : "decode");
            reply["telemetry"]["next_batch_work"] = {{"units", work()}, {"limit", owner_.limits_.batch_tokens}};
            return reply;
        }
        Json step() override {
            auto results = owner_.step_batch({this});
            return std::get<Json>(std::move(results.front()));
        }
        Json step_with_budget(double ms) override {
            auto results = owner_.step_batch_with_budget({this}, ms);
            return std::get<Json>(std::move(results.front()));
        }
    };

protected:
    explicit Generation(Limits limits, SessionStorage* storage = nullptr)
        : limits_(limits), storage_(storage) {
        const auto count = storage ? storage->slots() : 1;
        if (count != 1 && count != limits.sessions)
            throw std::invalid_argument("storage requires one partition per session");
        const auto pages = limits.pages() / count;
        for (uint32_t i = 0; i < count; ++i)
            pools_.push_back(std::make_unique<PagePool>(pages, limits.page_tokens, i * pages));
        if (storage) occupied_.resize(count);
    }
    // Finish device access before returning, including on failure. Rows and
    // borrowed page views are valid only for this call. Unneeded logits may be empty.
    virtual std::vector<std::vector<float>> forward(const std::vector<Row>& rows, double budget_ms) = 0;
    uint32_t free_pages() const {
        uint32_t pages = 0;
        for (const auto& pool : pools_) pages += pool->available();
        return pages;
    }

public:
    std::unique_ptr<Session> open(std::string task, Json input) override {
        if (task != "generate") throw std::invalid_argument("unsupported generation task");
        if (active_ >= limits_.sessions) throw std::length_error("session capacity exhausted");
        return std::make_unique<Sequence>(*this, input);
    }
    BatchRows step_batch(const std::vector<Session*>& states) override {
        return advance(states, std::nullopt);
    }
    BatchRows step_batch_with_budget(const std::vector<Session*>& states, double ms) override {
        return advance(states, ms);
    }

private:
    BatchRows advance(const std::vector<Session*>& states, std::optional<double> budget) {
        if (states.empty()) throw std::invalid_argument("empty generation batch");
        if (!storage_) return run(states, budget);
        // Exclude unavailable slots before allocating pages or changing sampler
        // state. Scatter completed rows back into the original request order.
        std::vector<Session*> ready;
        std::vector<size_t> indices;
        BatchRows results;
        for (size_t i = 0; i < states.size(); ++i) {
            auto* seq = dynamic_cast<Sequence*>(states[i]);
            if (!seq || !seq->belongs_to(*this)) throw std::invalid_argument("invalid session");
            if (!storage_->available(seq->slot)) {
                if (results.empty()) {
                    results.resize(states.size());
                    ready.assign(states.begin(), states.begin() + i);
                    for (size_t j = 0; j < i; ++j) indices.push_back(j);
                }
                results[i] = storage_->wait_for(seq->slot);
                continue;
            }
            storage_->touch(seq->slot, true);
            if (results.empty()) continue;
            ready.push_back(seq);
            indices.push_back(i);
        }
        if (results.empty()) return run(states, budget);
        if (!ready.empty()) {
            auto completed = run(ready, budget);
            for (size_t i = 0; i < ready.size(); ++i)
                results[indices[i]] = std::move(completed[i]);
        }
        return results;
    }

    BatchRows run(const std::vector<Session*>& states, std::optional<double> budget) {
        std::optional<std::chrono::steady_clock::time_point> start;
        if (budget) start = std::chrono::steady_clock::now();
        std::vector<std::optional<PageTable::Append>> writes(states.size());
        std::vector<std::unique_ptr<PrefillState>> paused(states.size());
        std::vector<Row> rows;
        auto remaining = limits_.batch_tokens;
        for (auto* state : states) {
            if (!state) throw std::invalid_argument("missing generation session");
            auto& seq = dynamic_cast<Sequence&>(*state);
            if (!seq.belongs_to(*this)) throw std::invalid_argument("foreign generation session");
            const auto n = seq.work();
            if (n > remaining) throw std::length_error("token budget exceeded");
            remaining -= n;
            const auto i = rows.size();
            if (seq.held && std::find(states.begin(), states.begin()+i, state) != states.begin()+i)
                throw std::invalid_argument("duplicate suspended session");
            if (!seq.held) writes[i].emplace(seq.table.append(n));
            if (!budget && states.size() == 1 && active_ > 1 && seq.offer_first())
                return {seq.reserve(*writes[i])};
            rows.push_back(seq.row(seq.held ? seq.held->view() : writes[i]->view()));
            rows.back().resume = seq.state.get();
            rows.back().budget_start = start;
            if (seq.prefill()) rows.back().pause = &paused[i];
            else rows.back().decode_pause = &paused[i];
        }
        std::vector<int32_t> picks(rows.size(), -1);
        for (size_t i = 0; i < rows.size(); ++i)
            if (rows[i].need_logits && static_cast<Sequence*>(states[i])->greedy())
                rows[i].greedy_token = &picks[i];
        auto logits = forward(rows, budget.value_or(0));
        if (logits.size() != rows.size()) throw std::runtime_error("missing forward rows");
        for (size_t i = 0; i < rows.size(); ++i) {
            if (paused[i]) {
                if (!logits[i].empty() || paused[i]->layers <= (rows[i].resume ? rows[i].resume->layers : 0))
                    throw std::runtime_error("invalid layer continuation");
                continue;
            }
            if (rows[i].need_logits && logits[i].size() != limits_.vocab &&
                !(rows[i].greedy_token && logits[i].empty() && uint32_t(picks[i]) < limits_.vocab))
                throw std::runtime_error("incorrect logits width");
        }
        BatchRows results;
        for (size_t i = 0; i < rows.size(); ++i) {
            auto& seq = static_cast<Sequence&>(*states[i]);
            auto& write = seq.held ? *seq.held : *writes[i];
            if (paused[i]) {
                results.emplace_back(seq.suspend(write, std::move(paused[i])));
                continue;
            }
            write.commit(rows[i].cache.pending);
            seq.held.reset();
            seq.state.reset();
            results.emplace_back(seq.finish(rows[i], logits[i]));
        }
        return results;
    }
};
} // namespace muxrt::llm
