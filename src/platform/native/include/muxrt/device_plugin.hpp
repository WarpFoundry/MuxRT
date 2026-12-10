// Linux C++17 side of the device plugin protocol (ABI 1) that `device_api::process` speaks.
//
// A plugin answers one request per run: it reads a JSON line from stdin, may write
// `{"event": ...}` lines while building, and ends with `{"ok": ...}` or `{"error": "..."}`.
#pragma once
#include <nlohmann/json.hpp>

#include <exception>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>

namespace muxrt {
using Json = nlohmann::json;

class DevicePlugin {
public:
    virtual ~DevicePlugin() = default;
    // abi, id, family, class, interfaces and, for each interface, builders, program_formats or
    // operators. `serve_device_plugin` fills in `abi`.
    virtual Json hello() = 0;
    // Adds this plugin's devices to `inventory` and returns it.
    virtual Json discover(Json inventory) { return inventory; }
    // vendor, arch, driver and runtime at least, plus anything else a program depends on.
    virtual Json fingerprint(const std::string& /*domain*/) {
        throw std::runtime_error("plugin has no fingerprint");
    }
    // Writes the program into request["output"] and returns its manifest. The request carries
    // `fingerprint_digest` and `state_spec_digest`, which the manifest repeats; see
    // `program_manifest`.
    virtual Json build(const std::string& /*builder*/, const Json& /*request*/,
                       const std::function<void(const Json&)>& /*emit*/) {
        throw std::runtime_error("plugin has no builder");
    }
    // Returns the worker command, {program, args, env}, that serves ABI 1 for the program.
    virtual Json bind(const std::string& /*program*/, const Json& /*manifest*/,
                      const Json& /*plan*/) {
        throw std::runtime_error("plugin has no executor");
    }
};

// Build events.
inline Json ready_event(Json buckets) { return Json{{"ready", std::move(buckets)}}; }
inline Json progress_event(double fraction, std::string note) {
    return Json{{"progress", fraction}, {"note", std::move(note)}};
}

// The manifest of a build of `request` before files are added.
inline Json program_manifest(const Json& request, const std::string& format,
                             const std::string& builder, const std::string& version) {
    return Json{{"abi", 1},
                {"format", format},
                {"builder", builder},
                {"builder_version", version},
                {"fingerprint", request.at("fingerprint_digest")},
                {"source_digest", request.at("source").at("digest")},
                {"state_spec_digest", request.at("state_spec_digest")},
                {"buckets", request.at("buckets")},
                {"files", Json::array()}};
}

inline int serve_device_plugin(DevicePlugin& plugin, std::istream& in = std::cin,
                               std::ostream& out = std::cout) {
    auto write = [&](const Json& message) { out << message.dump() << '\n' << std::flush; };
    try {
        std::string line;
        if (!std::getline(in, line)) throw std::runtime_error("no request");
        const Json request = Json::parse(line);
        const std::string op = request.at("op").get<std::string>();
        Json result;
        if (op == "hello") {
            result = plugin.hello();
            result["abi"] = 1;
        } else if (op == "discover") {
            result = plugin.discover(request.at("inventory"));
        } else if (op == "fingerprint") {
            result = plugin.fingerprint(request.at("domain").get<std::string>());
        } else if (op == "build") {
            result = plugin.build(request.at("builder").get<std::string>(), request.at("request"),
                                  [&](const Json& event) { write(Json{{"event", event}}); });
        } else if (op == "bind") {
            result = plugin.bind(request.at("program").get<std::string>(), request.at("manifest"),
                                 request.at("plan"));
        } else {
            throw std::runtime_error("unknown op " + op);
        }
        write(Json{{"ok", result}});
        return 0;
    } catch (const std::exception& error) {
        write(Json{{"error", error.what()}});
        return 1;
    }
}
}  // namespace muxrt
