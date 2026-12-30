// ABI 1 autoregressive execution. A model supplies only the batched forward.
// The runner owns per-request positions, sampling and page lifetimes.
#pragma once
#include <muxrt/generation_plan.hpp>
#include <muxrt/greedy_score.hpp>
#include <muxrt/generation_timing.hpp>
#include <muxrt/prefix_cache.hpp>
#include <muxrt/sampling.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <optional>

namespace muxrt::llm {
struct Limits {
    uint32_t vocab, context, sessions, page_tokens, chunk, batch_tokens;
    uint32_t min_prefill_chunk = 1;
    // Zero disables combining an incoming prefill with a live decode.
    uint32_t mixed_chunk = 0;
    // With both score modes enabled, allow a compact greedy result unless
    // ranked alternatives require full logits. A worker can still return logits.
    bool greedy_logprobs = false;
    // Optional row granularity for intermediate boundaries. The caller's
    // cap is absolute. By default prefer fewer turns to aligned cuts.
    uint32_t prefill_alignment = 1;
    bool preserve_tiles = false;
    // Opt in only when forward can return the complete, unfiltered vocabulary.
    bool score_from_logits = false;

    uint32_t prefill_work(uint32_t position, uint32_t left, uint32_t cap) const {
        // A sub-tile grant may extend one open tile, never span two.
        if (preserve_tiles && cap < prefill_alignment)
            return std::min({left, cap, prefill_alignment - position % prefill_alignment});
        const auto turns = 1 + (left - 1) / cap;
        if (turns == 1) return left;
        // The last turn may use the whole cap. All prior turns must end
        // on tile boundaries. Balance over the fewest such turns, then
        // round to the nearest legal tile count (shorter on ties).
        if (preserve_tiles && prefill_alignment > 1 && cap >= prefill_alignment &&
            position % prefill_alignment == 0) {
            const auto tile = prefill_alignment;
            const auto step = cap - cap % tile;
            const auto cuts = 1 + (left - cap - 1) / step;
            const auto minimum = left - cap - (cuts - 1) * step;
            const auto target = 1 + (left - 1) / (cuts + 1);
            const auto nearest = target / tile + (target % tile > tile / 2);
            return std::clamp(nearest, 1 + (minimum - 1) / tile, step / tile) * tile;
        }
        const auto even = 1 + (left - 1) / turns;
        if (prefill_alignment == 1) return even;

        // Any smaller grant would require an extra turn. Choose the nearest
        // aligned endpoint in [minimum, cap], preferring the shorter on ties.
        const auto minimum = left - (turns - 1) * cap;
        const auto down = (uint64_t(position) + even) % prefill_alignment;
        const auto up = prefill_alignment - down;
        if (down <= even - minimum && (down <= up || up > cap - even))
            return even - down;
        return up <= cap - even ? even + up : even;
    }

    uint32_t pages() const {
        if (!context || !sessions || !page_tokens || !chunk || chunk > batch_tokens ||
            !prefill_alignment || !min_prefill_chunk || min_prefill_chunk > chunk || !vocab || vocab > INT32_MAX ||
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
    // Opt-in score of the selected token under the unscaled log-softmax.
    float* greedy_logprob = nullptr;
    // Size of the original prompt window before the scheduler split it.
    // Only cache.pending input tokens are readable. Zero for decode.
    uint32_t prefill_window = 0;
};

// One scheduler grant spans the whole batch, including sampling and KV commits.
// Use the slowest completed step of this turn to price another step.
struct DecodeWindow {
    using Clock = std::chrono::steady_clock;
    std::optional<double> grant;
    std::optional<Clock::time_point> start;
    double elapsed = 0, slowest = 0;
    // Work done on a pending token in earlier turns prices the next
    // token but never consumes the current grant.
    double carried = 0;

    explicit DecodeWindow(std::optional<double> ms) : grant(ms) {
        if (ms) start = Clock::now();
    }
    bool fits(Clock::time_point now) {
        const double used = std::chrono::duration<double, std::milli>(now - *start).count();
        slowest = std::max(slowest, carried + (used - elapsed));
        carried = 0;
        elapsed = used;
        return used + slowest < *grant;
    }
};

class Generation : public Model, public StepBatch {
    static constexpr uint32_t max_decode_steps = 8;
    const Limits limits_;
    const GenerationPlan schedule_;
    const bool measure_ = detail::GenerationTiming::enabled();
    SessionStorage* storage_;
    std::vector<std::unique_ptr<PagePool>> pools_;
    // Declared after pools so cached leases are destroyed first.
    std::unique_ptr<PrefixCache> prefixes_;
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
        std::vector<float> scores_;
        float current_score_ = 0;
        bool scored_ = false;
        unsigned top_count_ = 0;
        Json current_top_, top_;
        uint32_t limit_, chunk_, decode_steps_ = 1;
        bool mixed_ = false, stream_ = false, automatic_ = false;
        bool extend_ = false, waiting_ = false;
        std::string prefix_scope_;
        uint32_t prefix_tokens_ = 0;
        bool host_hit_ = false, prefix_hit_ = false, store_prefix_ = false;
        uint64_t prefix_ns_ = 0;
    public:
        void charge_prefix(uint64_t ns) {
            if (store_prefix_ && table.length() < prefix_tokens_) prefix_ns_ += ns;
        }
        bool belongs_to(const Generation& owner) const { return &owner == &owner_; }
        const uint32_t slot;
        PageTable table;
        // Destruction rolls the pending write back before releasing the table.
        std::optional<PageTable::Append> held;
        std::unique_ptr<PrefillState> state;
        size_t paused_width = 0;
        double partial_ms = 0;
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
            extend_ = input.value("more_generation", false);
            if (extend_ && limit_ > owner.limits_.context - ids.size())
                throw std::invalid_argument("no capacity for generation continuation");
            stream_ = input.value("stream", false);
            scored_ = input.value("return_logprobs", false);
            if (scored_ && (!(owner.limits_.greedy_logprobs || owner.limits_.score_from_logits) || !sampler_.greedy()))
                throw std::invalid_argument("logprobs require a supported greedy plan");
            if (input.contains("top_logprobs")) {
                const auto& count = input.at("top_logprobs");
                if (!scored_ || !owner.limits_.score_from_logits || !count.is_number_integer() ||
                    count < 1 || count > 20 || count > owner.limits_.vocab)
                    throw std::invalid_argument("top_logprobs requires full greedy scores and 1..min(20,vocab)");
                top_count_ = count.get<unsigned>();
            }
            // Explicit request policy wins. Streaming always emits one token.
            if (!input.contains("decode_steps")) {
                automatic_ = owner.schedule_.budgeted && !stream_;
            } else {
                const auto& steps = input.at("decode_steps");
                if (steps == "auto") {
                    automatic_ = !stream_;
                } else {
                    if (!steps.is_number_integer() || !steps.get<uint64_t>() || steps.get<uint64_t>() > max_decode_steps)
                        throw std::invalid_argument("decode_steps must be auto or an integer from 1 to 8");
                    if (!stream_) decode_steps_ = steps.get<uint32_t>();
                }
            }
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
                tokens.reserve(values.size());
                for (const auto& id : values) {
                    if (!id.is_number_integer() || id.get<uint64_t>() >= owner.limits_.vocab)
                        throw std::invalid_argument("token outside vocabulary");
                    tokens.push_back(id.get<int32_t>());
                }
            };
            read(ids, prompt_);
            if (input.contains("stop_ids")) read(input.at("stop_ids"), stops_);
            if (input.contains("kv_prefix")) {
                const auto& spec = input.at("kv_prefix");
                if (!owner.prefixes_ || !spec.is_object() ||
                    spec.size() != (spec.contains("store") ? 3u : 2u))
                    throw std::invalid_argument("KV prefix requires an enabled plan, scope and tokens");
                prefix_scope_ = spec.at("scope").get<std::string>();
                const auto& count = spec.at("tokens");
                if (prefix_scope_.empty() || prefix_scope_.size()>128 || !count.is_number_integer() ||
                    !count.get<uint64_t>() || count.get<uint64_t>()>=prompt_.size() ||
                    count.get<uint64_t>()%owner.limits_.page_tokens)
                    throw std::invalid_argument("expected a scoped, whole-page, nonterminal KV prefix");
                prefix_tokens_ = count.get<uint32_t>();
                store_prefix_ = spec.value("store",true);
                prefix_hit_ = owner.prefixes_->acquire(table,prefix_scope_,chunk_,
                                                       prompt_,prefix_tokens_,store_prefix_);
                if (!prefix_hit_)
                    host_hit_ = owner.prefixes_->restore(table,prefix_scope_,chunk_,prompt_,
                                                         prefix_tokens_,store_prefix_,prefix_ns_);
            }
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
        void append(const Json& chunk) override {
            if (!waiting_) throw std::logic_error("generation is not waiting for input");
            const auto& data = chunk.at("data");
            const auto& extra = data.at("max_new_tokens");
            const bool more = !chunk.value("end", false);
            // The last prediction is the next input. Each additional output
            // therefore needs one more KV position, including the first.
            const auto left = owner_.limits_.context - table.length();
            if (data.size() != 1 || !extra.is_number_integer() || extra <= 0 ||
                extra.get<uint64_t>() > left || (more && extra.get<uint64_t>() == left))
                throw std::invalid_argument("invalid generation continuation");
            limit_ += extra.get<uint32_t>();
            extend_ = more;
            waiting_ = false;
        }
        bool prefill() const { return table.length() < prompt_.size(); }
        uint32_t work() const {
            if (waiting_) throw std::logic_error("generation needs input");
            if (!prefill()) return 1;
            // Split each original window evenly. This keeps its boundaries
            // and avoids a tiny final turn just above a multiple of the cap.
            const auto window = owner_.limits_.chunk;
            // A miss uses exactly the same suffix boundary as a hit. The
            // final prompt token always runs to produce fresh logits.
            const auto end = table.length() < prefix_tokens_ ? prefix_tokens_ : prompt_.size();
            const auto left = std::min<uint32_t>(window - table.length() % window,
                                                  end - table.length());
            return owner_.limits_.prefill_work(table.length(), left, chunk_);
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
        uint32_t decode_steps(bool timed = false, size_t width = 0) const {
            if (prefill() || mixed_) return 1;
            if (held && (!timed || !width || paused_width != width || partial_ms <= 0)) return 1;
            if (timed) return automatic_ ? max_decode_steps : 1;
            return decode_steps_;
        }
        bool greedy() const { return sampler_.greedy(); }
        bool needs_ranking() const { return top_count_!=0; }
        Row row(PageView cache) {
            Row next{prefill() ? prompt_.data() + cache.committed : &output_.back(),
                     cache, cache.committed + cache.pending >= prompt_.size()};
            if (prefill()) {
                const auto window = owner_.limits_.chunk;
                const auto start = cache.committed - cache.committed % window;
                next.prefill_window = std::min<uint32_t>(window, prompt_.size() - start);
            }
            if (scored_ && next.need_logits) {
                current_score_ = std::numeric_limits<float>::quiet_NaN();
                next.greedy_logprob = &current_score_;
            }
            return next;
        }
        Json suspend(PageTable::Append& write, std::unique_ptr<PrefillState> next) {
            const auto advanced = next->layers - (state ? state->layers : 0);
            if (!held) held.emplace(std::move(write));
            state = std::move(next);
            Json reply = {{"phase", prefill() ? "prefill_layers" : "decode_layers"},
                          {"next_phase", prefill() ? "prefill" : "decode"},
                    {"work", {{"unit","layers"}, {"count",advanced}}},
                    {"telemetry", {{"cached_tokens", table.length()}, {"completed_layers",state->layers}}}};
            if (decode_steps(true, paused_width) > 1) reply["next_phase"] = "decode_auto_resume";
            if (!state->batch_key.empty()) {
                reply["batch_key"] = state->batch_key;
                reply["telemetry"]["next_batch_work"] = {{"units",work()}, {"limit",owner_.limits_.batch_tokens}};
            }
            return reply;
        }
        // Full-logit plans expose a bounded view of the raw distribution.
        // Do not append it until every row in this grant passes validation.
        void score(const std::vector<float>& logits, int32_t& pick) {
            score_greedy(logits, pick, current_score_);
            if (!top_count_) return;
            const auto ids = ranked_tokens(logits, top_count_);
            current_top_ = Json::array();
            for (auto id : ids) {
                const double offset = double(logits[id]) - double(logits[pick]);
                current_top_.push_back({{"token_id",id},{"logprob",offset + current_score_}});
            }
        }
        void sample(const Row& input, const std::vector<float>& logits) {
            if (input.need_logits)
                output_.push_back(logits.empty() ? *input.greedy_token : sampler_.pick(logits.data(), logits.size()));
            if (input.greedy_logprob) scores_.push_back(current_score_);
            if (input.greedy_logprob && top_count_) top_.push_back(std::move(current_top_));
        }
        bool stopped() const {
            return !output_.empty() && std::find(stops_.begin(), stops_.end(), output_.back()) != stops_.end();
        }
        bool done() const { return output_.size() == limit_ || stopped(); }
        Json finish(const Row& input, uint32_t previous) {
            const auto& cache = input.cache;
            // Populate nested objects in place. JSON initializer lists
            // otherwise materialize temporary arrays for every key/value.
            Json reply;
            reply["phase"] = cache.committed < prompt_.size() ? "prefill" : "decode";
            auto& progress = reply["work"];
            progress["unit"] = "tokens";
            progress["count"] = previous + cache.pending;
            auto& telemetry = reply["telemetry"];
            telemetry["cached_tokens"] = table.length();
            if (prefix_tokens_) {
                telemetry["reused_tokens"] = (prefix_hit_ || host_hit_) ? prefix_tokens_ : 0;
                if (owner_.prefixes_->host_limit()) {
                    telemetry["restored_tokens"] = host_hit_ ? prefix_tokens_ : 0;
                    telemetry["prefix_host_bytes"] = owner_.prefixes_->host_used();
                }
                telemetry["prefix_evictions"] = owner_.prefixes_->evictions();
            }
            if (input.need_logits) {
                reply["tokens"] = previous + 1;
                if (done()) {
                    if (extend_ && !stopped()) {
                        auto& update = reply["input_boundary"]["update"];
                        update["position"] = table.length();
                        update["token_ids"] = output_;
                        if (scored_) update["token_logprobs"] = scores_;
                        if (top_count_) update["top_logprobs"] = top_;
                        reply["next_phase"] = "decode";
                        waiting_ = true;
                        return reply;
                    }
                    if (store_prefix_ && !prefix_hit_) {
                        owner_.prefixes_->publish(table,prefix_scope_,chunk_,prompt_,prefix_tokens_,prefix_ns_);
                        telemetry["prefix_evictions"] = owner_.prefixes_->evictions();
                        if (owner_.prefixes_->host_limit())
                            telemetry["prefix_host_bytes"] = owner_.prefixes_->host_used();
                    }
                    reply["output"]["token_ids"] = std::move(output_);
                    if (scored_) reply["output"]["token_logprobs"] = std::move(scores_);
                    if (top_count_) reply["output"]["top_logprobs"] = std::move(top_);
                    return reply;
                }
                if (stream_) {
                    auto& delta = reply["delta"];
                    delta["index"] = output_.size() - 1;
                    delta["token_id"] = output_.back();
                    if (scored_) delta["token_logprob"] = scores_.back();
                    if (top_count_) delta["top_logprobs"] = top_.back();
                }
            }
            // Offer a common key only between complete token windows.
            // Layer continuations retain their private resume key.
            reply["next_phase"] = prefill() ? "prefill" : "decode";
            // Keep cost samples separate while preserving decode compatibility.
            if (decode_steps(true) > 1) reply["next_phase"] = "decode_auto";
            else if (decode_steps() > 1) reply["next_phase"] = "decode_" + std::to_string(decode_steps());
            reply["batch_key"] = mixed_ && !input.budget_start ? "mixed" : (prefill() ? "prefill" : "decode");
            auto& next = telemetry["next_batch_work"];
            next["units"] = work();
            next["limit"] = owner_.limits_.batch_tokens;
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
    void configure_prefix_host(PrefixTransfer& transfer, size_t bytes, size_t page_bytes) {
        if (!prefixes_) throw std::invalid_argument("host prefix cache requires enabled entries");
        prefixes_->enable_host(transfer,bytes,page_bytes);
    }
    explicit Generation(Limits limits, SessionStorage* storage = nullptr,
                        GenerationPlan schedule = {}, uint32_t prefix_entries = 0,
                        bool prefix_cost = false)
        : limits_(limits), schedule_(std::move(schedule)), storage_(storage) {
        const auto count = storage ? storage->slots() : 1;
        if (count != 1 && count != limits.sessions)
            throw std::invalid_argument("storage requires one partition per session");
        const auto pages = limits.pages() / count;
        for (uint32_t i = 0; i < count; ++i)
            pools_.push_back(std::make_unique<PagePool>(pages, limits.page_tokens, i * pages));
        if (storage) occupied_.resize(count);
        if (prefix_entries) {
            if (storage) throw std::invalid_argument("KV prefix reuse requires fixed page backing");
            prefixes_ = std::make_unique<PrefixCache>(*pools_.front(),prefix_entries,prefix_cost);
        }
    }
    // Finish device access before returning, including on failure. Rows and
    // borrowed page views are valid only for this call. Unneeded logits may be empty.
    virtual std::vector<std::vector<float>> forward(const std::vector<Row>& rows, double budget_ms) = 0;
    // Optional device clock. Called only when worker timing is enabled.
    virtual void begin_interval() {}
    virtual std::optional<int64_t> finish_interval_ns() { return std::nullopt; }
    // A backend may see a pending handoff between ordinary token forwards.
    virtual bool yield_requested() { return false; }
    uint32_t free_pages() const {
        uint32_t pages = 0;
        for (const auto& pool : pools_) pages += pool->available();
        return pages;
    }

public:
    Json load_report() const override {
        Json info = schedule_.receipt;
        if (prefixes_) {
            if (prefixes_->host_limit()) info["kv_prefix_host_bytes"] = prefixes_->host_limit();
            info["kv_prefix_entries"] = prefixes_->capacity();
            info["kv_prefix_policy"] = prefixes_->cost_aware() ? "cost" : "lru";
        }
        return info;
    }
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

    // Only an uninterrupted, nonterminal batch can continue in the same
    // dispatch. Keep its storage local to the turn so exceptions still roll
    // back all uncommitted writes and discard unclaimed layer states.
    struct TurnBuffers {
        std::vector<std::optional<PageTable::Append>> writes;
        std::vector<std::unique_ptr<PrefillState>> paused;
        std::vector<Row> rows;
        std::vector<int32_t> picks;

        explicit TurnBuffers(size_t width) : writes(width), paused(width), picks(width, -1) {
            rows.reserve(width);
        }
    };

    BatchRows run(const std::vector<Session*>& states, std::optional<double> budget) {
        DecodeWindow window(budget);
        std::optional<detail::GenerationTiming> timing;
        if (measure_) timing.emplace(window.start, max_decode_steps);
        TurnBuffers buffers(states.size());
        for (uint32_t previous = 0; ; ++previous) {
            auto replies = run_once(states, window, previous, timing ? &*timing : nullptr, buffers);
            if (!replies.empty()) {
                if (timing) timing->publish(replies, budget);
                return replies;
            }
        }
    }

    // An empty result continues the same nonempty group without publishing
    // intermediate receipts. Never silently change batch shape within a turn.
    BatchRows run_once(const std::vector<Session*>& states, DecodeWindow& window, uint32_t previous,
                       detail::GenerationTiming* timing, TurnBuffers& buffers) {
        const auto budget = window.grant;
        // A waiting sibling (including a missing storage row) needs a boundary.
        uint32_t cap = states.size() == active_ ? max_decode_steps : 1;
        auto& [writes, paused, rows, picks] = buffers;
        if (previous) {
            rows.clear();
            std::fill(picks.begin(), picks.end(), -1);
        }
        auto remaining = limits_.batch_tokens;
        for (auto* state : states) {
            if (!state) throw std::invalid_argument("missing generation session");
            auto& seq = dynamic_cast<Sequence&>(*state);
            if (!seq.belongs_to(*this)) throw std::invalid_argument("foreign generation session");
            cap = std::min(cap, seq.decode_steps(budget.has_value(), states.size()));
            if (seq.held) window.carried = std::max(window.carried, seq.partial_ms);
            const auto n = seq.work();
            if (n > remaining) throw std::length_error("token budget exceeded");
            remaining -= n;
            const auto i = rows.size();
            if (seq.held && std::find(states.begin(), states.begin()+i, state) != states.begin()+i)
                throw std::invalid_argument("duplicate suspended session");
            if (!seq.held) {
                if (prefixes_) prefixes_->make_room(seq.table.additional_pages(n));
                writes[i].emplace(seq.table.append(n));
            }
            if (!budget && states.size() == 1 && active_ > 1 && seq.offer_first())
                return {seq.reserve(*writes[i])};
            rows.push_back(seq.row(seq.held ? seq.held->view() : writes[i]->view()));
            rows.back().resume = seq.state.get();
            rows.back().budget_start = window.start;
            if (seq.prefill()) rows.back().pause = &paused[i];
            else rows.back().decode_pause = &paused[i];
        }
        for (size_t i = 0; i < rows.size(); ++i)
            if (rows[i].need_logits && static_cast<Sequence*>(states[i])->greedy() &&
                !(limits_.score_from_logits && rows[i].greedy_logprob &&
                  (!limits_.greedy_logprobs || static_cast<Sequence*>(states[i])->needs_ranking())))
                rows[i].greedy_token = &picks[i];
        const auto forward_start = timing ? timing->ns() : 0;
        if (timing) begin_interval();
        const bool measure = prefixes_ && prefixes_->cost_aware() &&
            std::any_of(rows.begin(),rows.end(),[](const auto& row) { return row.pause != nullptr; });
        const auto start = measure ? DecodeWindow::Clock::now() : DecodeWindow::Clock::time_point{};
        auto logits = forward(rows, budget.value_or(0));
        if (timing) timing->forward(forward_start, finish_interval_ns());
        if (measure) {
            // Approximate each row's share by pending token count. Charge
            // resumed slices separately, excluding time spent in the queue.
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                DecodeWindow::Clock::now() - start).count();
            uint64_t total = 0;
            for (const auto& row : rows) total += row.cache.pending;
            for (size_t i=0; i<rows.size(); ++i)
                static_cast<Sequence*>(states[i])->charge_prefix(
                    uint64_t(double(ns) * rows[i].cache.pending / total));
        }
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
            if (limits_.score_from_logits && rows[i].greedy_logprob && !logits[i].empty()) {
                static_cast<Sequence*>(states[i])->score(logits[i], picks[i]);
                rows[i].greedy_token = &picks[i];
                logits[i].clear();
            }
            if (auto score = rows[i].greedy_logprob; score &&
                (!logits[i].empty() || !std::isfinite(*score) || *score > 0))
                throw std::runtime_error("invalid greedy token log probability");
        }
        bool more = previous + 1 < cap;
        bool suspended = false;
        for (size_t i = 0; i < rows.size(); ++i) {
            if (paused[i]) {
                suspended = true;
                more = false;
                continue;
            }
            auto& seq = static_cast<Sequence&>(*states[i]);
            auto& write = seq.held ? *seq.held : *writes[i];
            const auto commit_start = timing ? timing->ns() : 0;
            write.commit(rows[i].cache.pending);
            if (timing) timing->commit(commit_start);
            seq.held.reset();
            seq.state.reset();
            seq.paused_width = 0;
            seq.partial_ms = 0;
            const auto sample_start = timing ? timing->ns() : 0;
            seq.sample(rows[i], logits[i]);
            if (timing) timing->sample(sample_start);
            if (more && seq.done()) more = false;
        }
        if (timing) timing->finish_step();
        if (more && !yield_requested() && (!budget || window.fits(DecodeWindow::Clock::now()))) return {};

        const double fragment = suspended && budget
            ? std::chrono::duration<double, std::milli>(DecodeWindow::Clock::now() - *window.start).count()
                - window.elapsed
            : 0;
        BatchRows results;
        results.reserve(rows.size());
        for (size_t i = 0; i < rows.size(); ++i) {
            auto& seq = static_cast<Sequence&>(*states[i]);
            if (!paused[i]) {
                results.emplace_back(seq.finish(rows[i], previous));
                continue;
            }
            auto& write = seq.held ? *seq.held : *writes[i];
            // A missing clock or a changed width invalidates the entire
            // estimate until this token commits, including repeated pauses.
            if (rows[i].decode_pause && fragment > 0 &&
                (!seq.held || seq.paused_width == states.size())) {
                seq.paused_width = states.size();
                seq.partial_ms += fragment;
            } else {
                seq.paused_width = 0;
                seq.partial_ms = 0;
            }
            auto reply = seq.suspend(write, std::move(paused[i]));
            if (previous) {
                // The partial next token stays pending until its layers finish.
                reply["tokens"] = previous;
                reply["work"] = {{"unit","tokens"}, {"count",previous}};
            }
            results.emplace_back(std::move(reply));
        }
        return results;
    }
};
} // namespace muxrt::llm
