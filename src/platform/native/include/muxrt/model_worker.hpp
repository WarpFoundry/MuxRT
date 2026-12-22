// Linux C++17 model-side driver for the ABI 1 cooperative worker protocol.
#pragma once
#include <nlohmann/json.hpp>
#include "command_json.hpp"
#include <fcntl.h>
#include <fstream>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace muxrt {
using Json = nlohmann::json;

class Session {
public:
    virtual ~Session() = default;
    virtual Json step() = 0;
    virtual Json step_with_budget(double /*milliseconds*/) { return step(); }
    virtual void append(const Json&) { throw std::runtime_error("session does not accept input"); }
};

// Optional provider checks shared by consecutive steps of one stream command.
// Nothing is visible to the host until finish succeeds. Failure retires the
// session, and cancel must drain outstanding work before releasing storage.
struct StreamFence {
    // A provider may prepare the next turn while the last one completes.
    // Before submitting any new work it must resolve the previous result.
    // This signal discards the uncommitted preparation on early completion.
    struct Completed { Json output; };
    virtual Json resolve() { return nullptr; }
    virtual ~StreamFence() = default;
    virtual void begin() = 0;
    virtual void finish() = 0;
    virtual void cancel() noexcept = 0;
};

// Device plugins may install a private allocator before the model factory runs.
class FixedDeviceMemory {
public:
    virtual ~FixedDeviceMemory() = default;
    virtual void prepare(const Json& grant) = 0;
    virtual Json ready(const Json& peak) = 0;
};

// Optional model-owned pool. Calls are serialized with session commands.
// Revoke returns whole unused MiB only. Grow accepts the full grant or throws.
class ResidentPool {
public:
    virtual ~ResidentPool() = default;
    virtual Json report() const = 0;
    // Physical backing is a separate offer from unallocated quota. A trim
    // transfers the returned MiB back to the host until a subsequent grant.
    virtual Json reclaimable_mib() const { return nullptr; }
    virtual uint64_t trim(const std::string&, uint64_t) { return 0; }
    virtual uint64_t revoke(const std::string& domain, uint64_t mib) = 0;
    virtual void grow(const std::string& domain, uint64_t mib) = 0;
};

// Model-owned storage may partition its backing by session. Slot numbers
// are local to one worker. A single partition gates the entire instance.
class SessionStorage {
public:
    virtual ~SessionStorage() = default;
    virtual uint32_t slots() const = 0;
    virtual bool available(uint32_t slot) const = 0;
    virtual Json wait_for(uint32_t slot) const = 0;
    virtual void touch(uint32_t slot, bool active) noexcept = 0;
};

class Model {
public:
    virtual ~Model() = default;
    virtual std::unique_ptr<Session> open(std::string task, Json input) = 0;
    // Select an opener for this initial tick only. The parent owns it and
    // continues stepping all sessions. Invalid rows are still refused by open.
    virtual Model& initial_batch(const Json&) { return *this; }
    virtual Json load_report() const { return nullptr; }
    virtual ResidentPool* resident_pool() { return nullptr; }
    virtual Json resident_pool_bytes() const { return nullptr; }
    virtual Json warmup(const Json&) { throw std::runtime_error("model has no warmup hook"); }
};

// Success carries normal step progress. An error string rejects just that position.
using BatchRows = std::vector<std::variant<Json, std::string>>;

class RequestBatch {
public:
    virtual ~RequestBatch() = default;
    virtual BatchRows predict_batch(const std::string& task, const std::vector<Json>& inputs) = 0;
};

class StepBatch {
public:
    virtual ~StepBatch() = default;
    virtual BatchRows step_batch(const std::vector<Session*>& sessions) = 0;
    // One cooperative budget for the entire batch. Existing runners keep their default step.
    virtual BatchRows step_batch_with_budget(const std::vector<Session*>& sessions, double) {
        return step_batch(sessions);
    }
};

namespace detail {
struct ActiveSession {
    std::unique_ptr<Session> state;
    uint64_t sequence = 0;
    Json boundary = nullptr;

    void append(const Json& chunk) {
        if (boundary.is_null() || chunk.at("sequence") != sequence)
            throw std::runtime_error("unexpected input sequence or session is not waiting for input");
        state->append(chunk);
        ++sequence;
        boundary = nullptr;
    }
};
using Sessions = std::map<std::string, ActiveSession>;

inline bool finished(const Json& progress) {
    if (!progress.is_object() || !progress.at("phase").is_string())
        throw std::runtime_error("step must return progress with a phase");
    return progress.contains("output") && !progress.at("output").is_null();
}

// Only a direct stream with one live session can delegate successive turns.
// Every step still commits independently. Do not advance past a client event.
inline Json stream_turns(Session& session, const Json& limit, StreamFence* fence) {
    if (!limit.is_number_unsigned() || limit < 2 || limit > 16)
        throw std::invalid_argument("invalid stream turn limit");
    Json turns = Json::array();
    Json completion;
    try {
        for (unsigned i = 0; i < limit.get<unsigned>(); ++i) {
            turns.push_back(session.step());
            const auto& row = turns.back();
            if (finished(row) || row.contains("input_boundary") || row.contains("delta") ||
                row.contains("telemetry")) break;
        }
        if (fence) completion = fence->resolve();
    } catch (StreamFence::Completed& done) {
        if (!fence || done.output.is_null()) throw std::runtime_error("invalid deferred completion");
        completion = std::move(done.output);
    }
    if (!completion.is_null()) {
        if (turns.empty() || finished(turns.back()) || turns.back().contains("input_boundary") ||
            turns.back().contains("delta")) throw std::runtime_error("conflicting deferred completion");
        auto& last = turns.back();
        last.erase("next_phase");
        last.erase("batch_key");
        last["output"] = std::move(completion);
    }
    return turns;
}

inline bool needs_batch(const Json& plan, const char* field) {
    if (!plan.contains(field)) return false;
    for (const auto& width : plan.at(field))
        if (width.get<size_t>() > 1) return true;
    return false;
}

// A failed callback can have advanced its states. Retire every participant if it
// cannot return one result per row; unrelated live sessions remain in the map.
template<class Compute>
Json batch_reply(const std::vector<std::string>& ids, Sessions* live, Compute compute) {
    BatchRows rows;
    try {
        rows = compute();
        if (rows.size() != ids.size()) throw std::runtime_error("incorrect number of batch results");
    } catch (const std::exception& error) {
        rows.assign(ids.size(), std::string(error.what()));
    }
    Json replies = Json::array();
    for (size_t i = 0; i < ids.size(); ++i) {
        const auto& id = ids[i];
        Json reply = {{"id", id}};
        bool release = true;
        if (auto error = std::get_if<std::string>(&rows[i])) {
            reply["error"] = *error;
        } else {
            try {
                auto& progress = std::get<Json>(rows[i]);
                const bool done = finished(progress);
                if (!done && !live) throw std::runtime_error("request batch must return terminal output");
                if (!done) live->at(id).boundary = progress.value("input_boundary", Json(nullptr));
                release = done;
                reply["ok"] = std::move(progress);
            } catch (const std::exception& error) {
                reply["error"] = error.what();
            }
        }
        if (live && release) live->erase(id);
        replies.push_back(std::move(reply));
    }
    return replies;
}

// Negotiate absolute deadlines only inside the host's Linux time domain.
inline void advertise_clock(Json& hello) {
    std::ifstream boot("/proc/sys/kernel/random/boot_id");
    std::string id;
    std::error_code error;
    const auto space = std::filesystem::read_symlink("/proc/self/ns/time", error);
    if (error || space.empty() || !(boot >> id)) return;
    hello["monotonic_clock"] = id + "/" + space.string();
    hello["tick_deadline"] = true;
    hello["open_tick_batch_deadline"] = true;
}

// Sample once per tick after all opens. Only a competitor's allowance
// runs down before the tick. A plain slice keeps its full duration.
inline double tick_budget(const Json& msg) {
    const double slice = msg.at("budget_ms").get<double>();
    const auto it = msg.find("deadline_monotonic_ns");
    if (it == msg.end()) return slice;
    if (!it->is_number_unsigned()) throw std::invalid_argument("invalid monotonic deadline");
    const auto cutoff = it->get<uint64_t>();
    timespec stamp{};
    if (clock_gettime(CLOCK_MONOTONIC, &stamp) != 0) return 0;
    const uint64_t now = uint64_t(stamp.tv_sec) * 1000000000 + stamp.tv_nsec;
    return cutoff <= now ? 0.0 : std::min(slice, double(cutoff - now) / 1000000);
}

inline void open_session(Model& model, Sessions& sessions, const std::string& id, Json& request) {
    if (sessions.count(id)) throw std::runtime_error("duplicate session");
    auto state = model.open(request.at("task").get<std::string>(), std::move(request.at("input")));
    if (!state) throw std::runtime_error("model returned a null session");
    sessions.emplace(id, ActiveSession{std::move(state)});
}

// Validate the envelope before opening anything. A row-local refusal must
// neither consume a slot in the model batch nor disturb a pre-existing ID.
inline Json tick_sessions(StepBatch& batch, Model& model, Sessions& sessions, Json& msg, bool opening) {
    std::vector<std::string> ids;
    std::vector<Session*> states;
    std::vector<size_t> slots;
    Json result;
    if (opening) {
        auto& jobs = msg.at("requests");
        result = Json::array();
        if (!jobs.is_array() || jobs.empty()) throw std::runtime_error("expected initial requests");
        std::vector<std::string> requested;
        for (const auto& job : jobs) {
            auto id = job.at("id").get<std::string>();
            if (std::find(requested.begin(), requested.end(), id) != requested.end())
                throw std::runtime_error("duplicate session in initial batch");
            requested.push_back(std::move(id));
        }
        auto& opener = model.initial_batch(jobs);
        for (size_t i = 0; i < jobs.size(); ++i) {
            try {
                open_session(opener, sessions, requested[i], jobs[i]);
            } catch (const std::exception& error) {
                result.push_back({{"id", requested[i]}, {"error", error.what()}});
                continue;
            }
            result.push_back(nullptr);
            slots.push_back(i);
            ids.push_back(std::move(requested[i]));
            states.push_back(sessions.at(ids.back()).state.get());
        }
        if (states.empty()) return result;
    } else {
        ids = msg.at("ids").get<std::vector<std::string>>();
        for (const auto& id : ids) {
            const auto& session = sessions.at(id);
            if (!session.boundary.is_null()) throw std::runtime_error("session is waiting for input");
            if (std::find(states.begin(), states.end(), session.state.get()) != states.end())
                throw std::runtime_error("duplicate session in step batch");
            states.push_back(session.state.get());
        }
    }
    auto rows = batch_reply(ids, &sessions, [&] {
        if (msg.contains("budget_ms"))
            return batch.step_batch_with_budget(states, tick_budget(msg));
        return batch.step_batch(states);
    });
    if (!opening) return rows;
    for (size_t i = 0; i < slots.size(); ++i) result[slots[i]] = std::move(rows[i]);
    return result;
}

}  // namespace detail

// The factory receives the installed release root and the assigned plan.
template<class Factory>
int serve_model(Factory load_model, FixedDeviceMemory* memory = nullptr, bool stream_turns = false,
                StreamFence* fence = nullptr) {
    std::cout.flush();
    std::fflush(stdout);
    int fd = fcntl(STDOUT_FILENO, F_DUPFD_CLOEXEC, 3);
    if (fd < 0) return 1;
    auto close_stream = [](FILE* stream) { std::fclose(stream); };
    std::unique_ptr<FILE, decltype(close_stream)> protocol(fdopen(fd, "w"), close_stream);
    if (!protocol) {
        close(fd);
        return 1;
    }
    if (dup2(STDERR_FILENO, STDOUT_FILENO) < 0) return 1;

    std::unique_ptr<Model> model;
    detail::Sessions sessions;
    ResidentPool* pool = nullptr;
    bool fixed = false;
    RequestBatch* request_batch = nullptr;
    StepBatch* step_batch = nullptr;
    std::string line;
    while (std::getline(std::cin, line)) {
        std::string reply;
        bool stop = false;
        bool accepting_input = false;
        try {
            auto msg = detail::parse_command(line);
            const auto op = msg.at("op").get<std::string>();
            Json result;
            if (op == "hello") {
                result = {{"abi", 1}, {"step_budget", true}, {"batch_budget", true},
                          {"open_tick", true}, {"open_tick_batch", true}};
                detail::advertise_clock(result);
                if (stream_turns) {
                    result["stream_turns"] = 16;
                    result["input_turns"] = true;
                }
            } else if (op == "prepare_fixed_pool") {
                if (!memory || model) throw std::runtime_error("fixed allocator unavailable");
                memory->prepare(msg);
                fixed = true;
            } else if (op == "fixed_ready") {
                if (!memory || !model) throw std::runtime_error("fixed model unavailable");
                result = memory->ready(msg.at("peak_mib"));
            } else if (op == "load") {
                // Active sessions may borrow page tables or buffers owned by this model.
                if (model) throw std::runtime_error("worker already loaded");
                const auto& plan = msg.at("plan");
                std::filesystem::path entry(plan.at("options").at("entry").get<std::string>());
                model = load_model(entry.parent_path(), plan);
                if (!model) throw std::runtime_error("model factory returned null");
                request_batch = dynamic_cast<RequestBatch*>(model.get());
                step_batch = dynamic_cast<StepBatch*>(model.get());
                if (detail::needs_batch(plan, "batch") && !request_batch)
                    throw std::runtime_error("model declares batch but does not implement RequestBatch");
                if (detail::needs_batch(plan, "step_batch") && !step_batch)
                    throw std::runtime_error("model declares step_batch but does not implement StepBatch");
                if (!fixed && !plan.contains("fixed_memory")) pool = model->resident_pool();
                result = model->load_report();
            } else if (op == "unload") {
                sessions.clear();
                model.reset();
                stop = true;
            } else if (!model) {
                throw std::runtime_error("model is not loaded");
            } else if (op == "revoke_pool" || op == "grow_cache" || op == "trim_memory") {
                if (!pool) throw std::runtime_error("no adjustable resident pool");
                const auto& domain = msg.at("domain").get_ref<const std::string&>();
                const auto& amount = msg.at("mib");
                if (domain.empty() || !amount.is_number_unsigned() || amount == 0)
                    throw std::invalid_argument("invalid resident pool request");
                const auto mib = amount.get<uint64_t>();
                if (op == "trim_memory") {
                    // The host may request other objects while protecting this pool.
                    const auto released = msg.value("keep_page_quota", false)
                        ? uint64_t{0} : pool->trim(domain, mib);
                    result = {{"released_mib", released}, {"cache_released_mib", released}};
                    auto offer = pool->reclaimable_mib();
                    if (!offer.is_null()) result["reclaimable_mib"] = std::move(offer);
                } else if (op == "revoke_pool") {
                    const auto revoked = pool->revoke(domain, mib);
                    if (revoked > mib) throw std::runtime_error("excessive pool revocation");
                    result = {{"revoked_mib", revoked}};
                } else {
                    pool->grow(domain, mib);
                    result = {{"granted_mib", mib}};
                }
                result["resident_pool_bytes"] = pool->report();
            } else if (op == "warmup") {
                result = model->warmup(msg.at("config"));
            } else if (op == "input") {
                sessions.at(msg.at("id").get<std::string>()).append(msg.at("chunk"));
            } else if (op == "open") {
                auto& request = msg.at("request");
                detail::open_session(*model, sessions, request.at("id").get<std::string>(), request);
            } else if ((op == "stream_turns" || op == "input_turns") && stream_turns) {
                auto it = sessions.find(msg.at("id").get<std::string>());
                accepting_input = op == "input_turns";
                if (sessions.size() != 1 || it == sessions.end() ||
                    (!accepting_input && !it->second.boundary.is_null()) ||
                    msg.contains("budget_ms") || msg.contains("deadline_monotonic_ns") || pool)
                    throw std::runtime_error("stream needs a single runnable session without a budget or resident pool");
                if (accepting_input) {
                    // A rejected chunk must leave the waiting session retryable.
                    const auto& limit = msg.at("limit");
                    if (!limit.is_number_unsigned() || limit < 2 || limit > 16)
                        throw std::invalid_argument("invalid stream turn limit");
                    it->second.append(msg.at("chunk"));
                    accepting_input = false;
                }
                try {
                    if (fence) fence->begin();
                    result = detail::stream_turns(*it->second.state, msg.at("limit"), fence);
                    if (fence) fence->finish();
                    const auto& last = result.back();
                    if (detail::finished(last)) sessions.erase(it);
                    else it->second.boundary = last.value("input_boundary", Json(nullptr));
                } catch (...) {
                    if (fence) fence->cancel();
                    sessions.erase(it);
                    throw;
                }
            } else if (op == "tick" || op == "open_tick") {
                auto& request = op == "tick" ? msg : msg.at("request");
                const auto id = request.at("id").get<std::string>();
                if (op == "open_tick") detail::open_session(*model, sessions, id, request);
                auto it = sessions.find(id);
                if (it == sessions.end()) throw std::runtime_error("unknown session");
                auto& session = it->second;
                if (!session.boundary.is_null()) {
                    result = {{"phase", "input_wait"}, {"input_boundary", session.boundary}};
                } else {
                    try {
                        result = msg.contains("budget_ms") ? session.state->step_with_budget(detail::tick_budget(msg)) : session.state->step();
                        if (detail::finished(result)) sessions.erase(it);
                        else session.boundary = result.value("input_boundary", Json(nullptr));
                    } catch (...) {
                        sessions.erase(it);
                        throw;
                    }
                }
            } else if (op == "batch") {
                if (!request_batch) throw std::runtime_error("model has no RequestBatch implementation");
                auto& jobs = msg.at("requests");
                const auto task = jobs.at(0).at("task").get<std::string>();
                std::vector<std::string> ids;
                std::vector<Json> inputs;
                for (auto& job : jobs) {
                    if (job.at("task") != task) throw std::runtime_error("mixed tasks in request batch");
                    ids.push_back(job.at("id").get<std::string>());
                    inputs.push_back(std::move(job.at("input")));
                }
                result = detail::batch_reply(ids, nullptr, [&] { return request_batch->predict_batch(task, inputs); });
            } else if (op == "tick_batch" || op == "open_tick_batch") {
                if (!step_batch) throw std::runtime_error("model has no StepBatch implementation");
                result = detail::tick_sessions(*step_batch, *model, sessions, msg, op == "open_tick_batch");
            } else if (op == "cancel") {
                sessions.erase(msg.at("id").get<std::string>());
            } else {
                throw std::runtime_error("unsupported forward worker operation: " + op);
            }
            Json envelope;
            const bool batch = op == "batch" || op == "tick_batch" || op == "open_tick_batch";
            const bool tick = op == "tick" || op == "open_tick";
            if (model && (batch || op == "load" || op == "warmup" || op == "cancel" || tick)) {
                auto pools = pool ? pool->report() : model->resident_pool_bytes();
                auto offer = pool ? pool->reclaimable_mib() : Json(nullptr);
                if (!pools.is_null() || !offer.is_null()) {
                    auto& report = batch ? envelope["batch_report"] :
                                   tick ? result["telemetry"] : result;
                    if (!pools.is_null()) report["resident_pool_bytes"] = std::move(pools);
                    if (!offer.is_null()) report["reclaimable_mib"] = std::move(offer);
                }
            }
            envelope["ok"] = std::move(result);
            reply = envelope.dump();
        } catch (const std::exception& e) {
            Json error = {{"error", e.what()}};
            if (accepting_input) error["error_kind"] = "input_rejected";
            reply = error.dump(-1, ' ', false, Json::error_handler_t::replace);
        }
        if (std::fprintf(protocol.get(), "%s\n", reply.c_str()) < 0 || std::fflush(protocol.get()) != 0)
            return 1;
        if (stop) break;
    }
    return 0;
}
}  // namespace muxrt
