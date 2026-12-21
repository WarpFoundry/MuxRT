#pragma once
#include "operator_abi.h"
#include <dlfcn.h>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>

namespace graph {
class OperatorLibrary {
    struct Close { void operator()(void* p) const { dlclose(p); } };
    std::unique_ptr<void,Close> handle;

    template<class Fn> Fn symbol(const char* name) const {
        auto fn = reinterpret_cast<Fn>(dlsym(handle.get(),name));
        if (!fn) throw std::invalid_argument(std::string("missing operator symbol ")+name);
        return fn;
    }
public:
    decltype(&muxrt_graph_validate) validate;
    decltype(&muxrt_graph_launch) launch;

    explicit OperatorLibrary(const std::filesystem::path& root, unsigned slot=0) {
        const auto path = root/(slot ? "graph_ops_"+std::to_string(slot)+".so" : "graph_ops.so");
        if (std::filesystem::is_symlink(path) || !std::filesystem::is_regular_file(path))
            throw std::invalid_argument("expected packaged "+path.filename().string());
        handle.reset(dlopen(std::filesystem::absolute(path).c_str(),RTLD_NOW|RTLD_LOCAL));
        if (!handle) throw std::runtime_error(dlerror());
        auto abi = symbol<decltype(&muxrt_graph_operator_abi)>("muxrt_graph_operator_abi");
        if (abi()!=MUXRT_GRAPH_OPERATOR_ABI) throw std::invalid_argument("unsupported graph operator ABI");
        validate = symbol<decltype(validate)>("muxrt_graph_validate");
        launch = symbol<decltype(launch)>("muxrt_graph_launch");
    }
};
} // namespace graph
