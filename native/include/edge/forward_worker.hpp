// Linux C++17 adapter for a model whose predict call completes one request.
#pragma once
#include <nlohmann/json.hpp>
#include <fcntl.h>
#include <unistd.h>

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

class ForwardModel {
public:
    virtual ~ForwardModel() = default;
    virtual Json predict(const std::string& task, const Json& input) = 0;
    virtual Json load_report() const { return nullptr; }
    virtual Json warmup(const Json&) { throw std::runtime_error("model has no warmup hook"); }
};

using LoadModel = std::unique_ptr<ForwardModel> (*)(const std::filesystem::path&, const Json&);

// The supervisor supplies the installed package root and a private device assignment.
inline int serve_forward(LoadModel load_model) {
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

    std::unique_ptr<ForwardModel> model;
    std::map<std::string, Json> sessions;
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
                                throw std::runtime_error("serve_forward requires batch width one");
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
                if (!sessions.try_emplace(id, std::move(request)).second)
                    throw std::runtime_error("duplicate session");
            } else if (op == "tick") {
                auto session = sessions.extract(msg.at("id").get<std::string>());
                if (session.empty()) throw std::runtime_error("unknown session");
                const auto& request = session.mapped();
                auto output = model->predict(request.at("task").get<std::string>(), request.at("input"));
                if (output.is_null()) throw std::runtime_error("predict must return a result");
                result = {{"phase", "forward"}, {"work", {{"unit", "calls"}, {"count", 1}}},
                          {"output", std::move(output)}};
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
