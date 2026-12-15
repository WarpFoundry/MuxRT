#pragma once
#include <cstdlib>
#include <dlfcn.h>
#include <string>
#include <unistd.h>

namespace muxrt::cuda {
// Preserve the system loader's ordering. Only try absolute installation
// prefixes after a missing soname. Never search the checkpoint or the cwd.
inline void* open_blas(const char* soname) {
    constexpr int flags=RTLD_NOW | RTLD_LOCAL;
    if (auto handle=dlopen(soname,flags)) return handle;
    auto load=[&](const std::string& root) -> void* {
        if (root.empty() || root.front()!='/') return nullptr;
        for (const char* suffix : {"/lib64/","/lib/"}) {
            if (auto handle=dlopen((root+suffix+soname).c_str(),flags)) return handle;
        }
        return nullptr;
    };
    if (getuid()==geteuid() && getgid()==getegid()) {
        for (const char* key : {"MUXRT_CUBLAS_ROOT","CUDA_HOME"}) {
            if (auto prefix=std::getenv(key))
                if (auto handle=load(prefix)) return handle;
        }
        const char* data=std::getenv("XDG_DATA_HOME");
        const char* home=std::getenv("HOME");
        std::string root;
        if (data && data[0]=='/') root=data;
        else if (home && home[0]=='/') root=std::string(home)+"/.local/share";
        if (!root.empty()) {
            if (auto handle=load(root+"/muxrt/optional/cublas-13")) return handle;
        }
    }
    return load("/usr/local/cuda");
}
} // namespace muxrt::cuda
