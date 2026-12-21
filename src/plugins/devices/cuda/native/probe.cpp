// Isolated driver queries with a per-sample watchdog. The host never loads the driver.
#include "include/muxrt/nvml.hpp"
#include <signal.h>
#include <unistd.h>
#include <iostream>

namespace {
using namespace muxrt::cuda::nvml;
class Probe final : public Driver {
public:
    void monitor(const std::string& uuid) {
        Device device=nullptr;
        check("nvmlDeviceGetHandleByUUID",uuid.c_str(),&device);
        char id[96]={};
        check("nvmlDeviceGetUUID",device,+id,unsigned(sizeof(id)));
        if (uuid!=id) throw std::runtime_error("CUDA sample device mismatch");
        std::cout<<Json{{"queue",std::string("cuda:")+id},{"unit","bytes"}}<<std::endl;
        // The client owns the sampling interval. Never time out idle input.
        for (;;) {
            alarm(0);
            int command=std::cin.get();
            alarm(2);
            if (command==EOF) return;
            if (command!='\n') throw std::runtime_error("invalid sample request");
            std::cout<<usage(device,true)<<std::endl;
        }
    }
    Json sample(const std::string& mode,const std::string& uuid) {
        if (mode=="usage") return processes(uuid);
        Json result=Json::object();
        unsigned count=0;
        check("nvmlDeviceGetCount_v2",&count);
        for (unsigned i=0;i<count;++i) {
            Device device=nullptr;
            check("nvmlDeviceGetHandleByIndex_v2",i,&device);
            char id[96]={};
            check("nvmlDeviceGetUUID",device,+id,unsigned(sizeof(id)));
            const std::string key=std::string("cuda:")+id;
            if (mode=="health") {
                result[key]={{"ready",true}};
                continue;
            }
            if (!uuid.empty() && id!=uuid) continue;
            Memory memory{};
            memory.version=0x02000000u | sizeof(memory);
            check("nvmlDeviceGetMemoryInfo_v2",device,&memory);
            if (memory.reserved>memory.total || memory.free>memory.total-memory.reserved)
                throw std::runtime_error("invalid NVML memory sample");
            if (mode=="free") {
                result[key]=memory.free/mib;
                continue;
            }
            char driver[96]={};
            int major=0,minor=0;
            check("nvmlSystemGetDriverVersion",+driver,unsigned(sizeof(driver)));
            check("nvmlDeviceGetCudaComputeCapability",device,&major,&minor);
            const auto arch="sm_"+std::to_string(major)+std::to_string(minor);
            if (mode=="fingerprint") {
                char name[128]={};
                int runtime=0;
                check("nvmlDeviceGetName",device,+name,unsigned(sizeof(name)));
                check("nvmlSystemGetCudaDriverVersion_v2",&runtime);
                return {{"vendor","nvidia"},{"arch",arch},{"driver",driver},{"device",name},
                        {"runtime","cuda-"+std::to_string(runtime/1000)+"."+std::to_string(runtime%1000/10)},
                        {"memory_mib",std::to_string(memory.total/mib)}};
            }
            // Exclude the driver's reservation from the schedulable pool.
            result[key]={{"capacity",(memory.total-memory.reserved)/mib},{"arch",arch},{"driver",driver}};
        }
        if (!uuid.empty()) throw std::runtime_error("unknown CUDA UUID");
        return result;
    }
};
}

int main(int argc,char** argv) try {
    signal(SIGALRM,SIG_DFL);
    alarm(2);
    const std::string mode=argc>1 ? argv[1] : "";
    if (argc==2 && (mode=="inventory" || mode=="free" || mode=="health"))
        std::cout<<Probe().sample(mode,"")<<'\n';
    else if (argc==3 && (mode=="usage" || mode=="fingerprint") && *argv[2])
        std::cout<<Probe().sample(mode,argv[2])<<'\n';
    else if (argc==3 && mode=="monitor" && *argv[2])
        Probe().monitor(argv[2]);
    else throw std::runtime_error("invalid CUDA query");
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
