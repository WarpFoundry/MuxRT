// Linux C++17 model-side driver for the ABI 1 cooperative worker protocol.
#pragma once
#include <nlohmann/json.hpp>
#include <fcntl.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace edge {
using Json = nlohmann::json;

class Session {
public:
    virtual ~Session() = default;
    virtual Json step() = 0;
    virtual void append(const Json&) { throw std::runtime_error("session does not accept input"); }
};

class Model {
public:
    virtual ~Model() = default;
    virtual std::unique_ptr<Session> open(std::string task, Json input) = 0;
    virtual Json load_report() const { return nullptr; }
    virtual Json warmup(const Json&) { throw std::runtime_error("model has no warmup hook"); }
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
}  // namespace detail

// The factory receives the installed release root and the assigned plan.
template<class Factory>
int serve_model(Factory load_model) {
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
    std::map<std::string, detail::ActiveSession> sessions;
    std::string line;
    while (std::getline(std::cin, line)) {
        std::string reply;
        bool stop = false;
        try {
            auto msg = Json::parse(line);
            const auto op = msg.at("op").get<std::string>();
            Json result;
            if (op == "hello") {
                result = {{"abi", 1}};
            } else if (op == "load") {
                const auto& plan = msg.at("plan");
                for (const char* mode : {"batch", "step_batch"}) {
                    if (plan.contains(mode)) {
                        for (const auto& width : plan.at(mode)) {
                            if (width.get<size_t>() > 1)
                                throw std::runtime_error("native model adapter requires batch width one");
                        }
                    }
                }
                std::filesystem::path entry(plan.at("options").at("entry").get<std::string>());
                model = load_model(entry.parent_path(), plan);
                if (!model) throw std::runtime_error("model factory returned null");
                result = model->load_report();
            } else if (op == "unload") {
                sessions.clear();
                model.reset();
                stop = true;
            } else if (!model) {
                throw std::runtime_error("model is not loaded");
            } else if (op == "warmup") {
                result = model->warmup(msg.at("config"));
            } else if (op == "open") {
                auto& request = msg.at("request");
                auto id = request.at("id").get<std::string>();
                if (sessions.count(id)) throw std::runtime_error("duplicate session");
                auto state = model->open(request.at("task").get<std::string>(), std::move(request.at("input")));
                if (!state) throw std::runtime_error("model returned a null session");
                sessions.emplace(std::move(id), detail::ActiveSession{std::move(state)});
            } else if (op == "input") {
                sessions.at(msg.at("id").get<std::string>()).append(msg.at("chunk"));
            } else if (op == "tick") {
                auto it = sessions.find(msg.at("id").get<std::string>());
                if (it == sessions.end()) throw std::runtime_error("unknown session");
                auto& session = it->second;
                if (!session.boundary.is_null()) {
                    result = {{"phase", "input_wait"}, {"input_boundary", session.boundary}};
                } else {
                    try {
                        result = session.state->step();
                        if (!result.is_object() || !result.at("phase").is_string())
                            throw std::runtime_error("step must return progress with a phase");
                        session.boundary = result.value("input_boundary", Json(nullptr));
                    } catch (...) {
                        sessions.erase(it);
                        throw;
                    }
                    if (result.contains("output") && !result["output"].is_null()) sessions.erase(it);
                }
            } else if (op == "cancel") {
                sessions.erase(msg.at("id").get<std::string>());
            } else {
                throw std::runtime_error("unsupported forward worker operation: " + op);
            }
            reply = Json{{"ok", std::move(result)}}.dump();
        } catch (const std::exception& e) {
            reply = Json{{"error", e.what()}}.dump(-1, ' ', false, Json::error_handler_t::replace);
        }
        if (std::fprintf(protocol.get(), "%s\n", reply.c_str()) < 0 || std::fflush(protocol.get()) != 0)
            return 1;
        if (stop) break;
    }
    return 0;
}
}  // namespace edge
