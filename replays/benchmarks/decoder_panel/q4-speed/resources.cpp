// Linux replay observer. Never creates a CUDA context in the measured service.
#include <muxrt/nvml.hpp>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <thread>

namespace fs=std::filesystem;
using namespace muxrt::cuda::nvml;

static std::string identity(unsigned pid) {
    std::string line,start;
    if (!std::getline(std::ifstream("/proc/"+std::to_string(pid)+"/stat"),line)) return {};
    auto close=line.rfind(')');
    if (close==std::string::npos) return {};
    std::istringstream fields(line.substr(close+1));
    for (int i=3;i<=22;++i) {
        if (!(fields>>start) || (i==3 && start=="Z")) return {};
    }
    return start;
}

static void descendants(unsigned pid,std::set<unsigned>& pids) {
    if (!pids.insert(pid).second) return;
    std::error_code ec;
    auto tasks="/proc/"+std::to_string(pid)+"/task";
    for (fs::directory_iterator i(tasks,ec),end; !ec && i!=end; i.increment(ec)) {
        std::ifstream children(i->path()/"children");
        unsigned child;
        while (children>>child) descendants(child,pids);
    }
    if (ec && !identity(pid).empty() && ec!=std::errc::no_such_file_or_directory)
        throw std::system_error(ec,"reading service threads");
}

static Bytes field(const std::string& data,const std::string& name) {
    auto pos=data.find("\n"+name+":");
    if (pos==std::string::npos) throw std::runtime_error("missing process counter "+name);
    return std::stoull(data.substr(pos+name.size()+2));
}

static std::string contents(const std::string& path) {
    std::ifstream file(path);
    return "\n"+std::string(std::istreambuf_iterator<char>(file),{});
}

int main(int argc,char** argv) try {
    if (argc!=3) throw std::invalid_argument("expected ROOT_PID GPU_UUID");
    const auto root=std::stoul(argv[1]);
    if (!root || root>4194304) throw std::invalid_argument("invalid PID");
    auto start=identity(root);
    if (start.empty()) throw std::runtime_error("root process missing");
    Driver driver;
    Device device=nullptr;
    driver.check("nvmlDeviceGetHandleByUUID",static_cast<const char*>(argv[2]),&device);
    while (identity(root)==start) {
        timespec now{};
        if (clock_gettime(CLOCK_MONOTONIC,&now)) throw std::runtime_error("bad clock");
        const auto mono=Bytes(now.tv_sec)*1000000000+now.tv_nsec;
        std::set<unsigned> pids;
        descendants(root,pids);
        auto gpu=driver.usage(device,true);
        Bytes rss=0,vram=0,swap=0;
        Json samples=Json::object();
        for (unsigned pid:pids) {
            const auto born=identity(pid);
            if (born.empty()) continue;
            auto key=std::to_string(pid),base="/proc/"+key;
            auto status=contents(base+"/status"),io=contents(base+"/io");
            if (identity(pid)!=born) continue;
            auto r=field(status,"VmRSS")*1024,s=field(status,"VmSwap")*1024;
            auto g=gpu.value(key,Bytes(0));
            rss+=r; swap+=s; vram+=g;
            samples[key]={{"start_ticks",born},{"rss",r},{"swap",s},{"vram",g},
                          {"peak_rss",field(status,"VmHWM")*1024},{"read_bytes",field(io,"read_bytes")},
                          {"rchar",field(io,"rchar")}};
        }
        if (identity(root)!=start) break;
        std::cout<<Json{{"mono_ns",mono},{"root",root},{"gpu",argv[2]},{"processes",samples},
                        {"rss",rss},{"swap",swap},{"vram",vram}}.dump()<<std::endl;
        if (!std::cout) throw std::runtime_error("cannot save sample");
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
    }
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
