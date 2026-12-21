// Linux x86-64 NVML probe. No CUDA context, toolkit headers or driver link at build time.
#pragma once
#include <nlohmann/json.hpp>
#include <dlfcn.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace muxrt::cuda::nvml {
using Json = nlohmann::json;
using Device = struct nvmlDevice_st*;
using Bytes = unsigned long long;
struct Memory {
    unsigned version;
    Bytes total, reserved, free, used;
};
struct Process {
    unsigned pid;
    Bytes used;
    unsigned gpu_instance, compute_instance;
};
static_assert(sizeof(Memory)==40 && sizeof(Process)==24);
constexpr Bytes mib = 1ull<<20;
constexpr int insufficient_size=7;

class Driver {
    void* library=dlopen("libnvidia-ml.so.1",RTLD_NOW|RTLD_LOCAL);
    int (*shutdown)()=nullptr;
public:
    template<class... Args> int invoke(const char* name,Args... args) {
        auto fn=reinterpret_cast<int(*)(Args...)>(dlsym(library,name));
        if (!fn) throw std::runtime_error(std::string("missing ")+name);
        return fn(args...);
    }
    template<class... Args> void check(const char* name,Args... args) {
        int status=invoke(name,args...);
        if (status) throw std::runtime_error(std::string(name)+" failed with "+std::to_string(status));
    }
    Driver() {
        try {
            if (!library) throw std::runtime_error("NVML unavailable");
            shutdown=reinterpret_cast<int(*)()>(dlsym(library,"nvmlShutdown"));
            if (!shutdown) throw std::runtime_error("missing nvmlShutdown");
            check("nvmlInit_v2");
        } catch (...) {
            if (library) dlclose(library);
            throw;
        }
    }
    Driver(const Driver&)=delete;
    Driver& operator=(const Driver&)=delete;
    ~Driver() { shutdown(); dlclose(library); }

    Json usage(Device device, bool exact_bytes=false) {
        unsigned count=32;
        for (unsigned attempt=0;attempt<4 && count<=1048576;++attempt) {
            std::vector<Process> rows(count);
            int status=invoke("nvmlDeviceGetComputeRunningProcesses_v3",device,&count,rows.data());
            if (status==insufficient_size) continue;
            if (status || count>rows.size()) throw std::runtime_error("invalid NVML process sample");
            Json result=Json::object();
            for (unsigned i=0;i<count;++i) {
                const auto& row=rows[i];
                if (row.used!=~Bytes(0))
                    result[std::to_string(row.pid)]=exact_bytes ? row.used : row.used/mib+(row.used%mib!=0);
            }
            return result;
        }
        throw std::runtime_error("unstable NVML process count");
    }

    Json processes(const std::string& uuid) {
        Device device=nullptr;
        check("nvmlDeviceGetHandleByUUID",uuid.c_str(),&device);
        return usage(device);
    }
};
} // namespace muxrt::cuda::nvml
