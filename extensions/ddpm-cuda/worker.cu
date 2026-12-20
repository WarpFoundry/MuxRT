#include "unet.cuh"
#include <muxrt/cuda_fixed_pool.hpp>
#include <array>
#include <random>

namespace ddpm {
constexpr size_t pixels = 32*32;
constexpr size_t elements = 3*pixels;
constexpr size_t latent_bytes = elements*sizeof(float);

static std::vector<float> initial(const Json& input) {
    std::vector<float> state(elements);
    if (input.contains("noise")) {
        require(input.at("noise").is_array() && input.at("noise").size()==elements,
                "expected 3072 CHW noise values");
        state=input.at("noise").get<std::vector<float>>();
        for (float x:state) require(std::isfinite(x) && fabsf(x)<=16,"invalid noise");
    } else {
        const auto& seed=input.at("seed");
        require(seed.is_number_unsigned() && seed<=UINT32_MAX,"invalid seed");
        std::mt19937 rng(seed.get<unsigned>());
        std::normal_distribution<float> normal;
        for (float& x:state) x=normal(rng);
    }
    return state;
}

static int timestep(const Frame& f) {
    const auto& steps=f.request.at("steps");
    require(steps.is_number_unsigned() && steps>=1 && steps<=50 && f.position<steps.get<unsigned>(),
            "expected 1 to 50 steps");
    int count=steps.get<int>();
    return (count-int(f.position)-1)*(1000/count);
}

struct Denoise {
    Graph graph;
    std::vector<uint64_t> slots;
    uint64_t bytes=2*latent_bytes; // Prior and pending iteration state.

    Denoise(const fs::path& root,const fs::path& descriptor,muxrt::CudaFixedPool* pool=nullptr) {
        UNet net(graph,root);
        if (pool) net.load(*pool,root);
        auto image=graph.emit("latent",3,32,{},[](const Frame& f,float* x) {
            if (!f.position) {
                auto state=initial(f.request);
                check(cudaMemcpy(x,state.data(),latent_bytes,cudaMemcpyHostToDevice));
            } else {
                check(cudaMemcpyAsync(x,f.state(0).value().data(),latent_bytes,cudaMemcpyDeviceToDevice));
            }
        });
        graph.nodes.back()["reads"]={"latent"};
        auto time=graph.emit("timestep",128,1,{},[](const Frame& f,float* y) {
            int t=timestep(f);
            float code[128];
            for (int i=0;i<64;++i) {
                float angle=t*expf(-logf(10000.f)*i/63.f);
                code[i]=sinf(angle); code[i+64]=cosf(angle);
            }
            check(cudaMemcpy(y,code,sizeof(code),cudaMemcpyHostToDevice));
        });
        auto noise=net.lower(image,time,descriptor);
        std::array<float,1000> alpha;
        double product=1;
        for (int i=0;i<1000;++i) alpha[i]=product*=1-(0.0001+i*0.0199/999);
        auto next=graph.emit("advance",3,32,{image.id,noise.id},[alpha](const Frame& f,float* y) {
            int t=timestep(f),stride=1000/f.request.at("steps").get<int>();
            advance<<<12,256>>>(input(f,0),input(f,1),y,alpha[t],t ? alpha[t-stride] : 1.f);
        });
        graph.nodes.back()["write"]="latent";
        graph.scratch.erase(next.id);
        slots=execution::bind_scratch(graph.nodes,graph.scratch,graph.ops,
                                      graph.scratch_plan ? &*graph.scratch_plan : nullptr);
        for (auto size:slots) bytes+=size;
    }

    Json target() const {
        auto plan=Json::parse(R"({
            "max_sessions":2, "resident_mib":{"$device":1024,"cpu:0":256},
            "work_mib":{"$device":16},
            "state_spec":{"groups":[{"kind":"recurrent","layers":1,"bytes_per_token":0,"dtype":"f32","format":"chw"}]},
            "execution_plan":{"version":1,"states":{"latent":{"group":0,"recovery":"replay"}},
                "tasks":{"diffuse":{"entry":"denoise","phases":{"denoise":{
                    "next":["denoise"],"terminal":true
                }}}}}
        })");
        plan["max_sessions"]=graph.sessions;
        if (graph.width>1) {
            plan["step_batch"]={{"diffuse",graph.width}};
            plan["open_batch"]={"diffuse"};
        }
        plan["execution_plan"]["tasks"]["diffuse"]["phases"]["denoise"]["nodes"]=graph.nodes;
        plan["state_spec"]["groups"][0]["bytes_per_seq"]=latent_bytes;
        plan["session_mib"]["$device"]=(bytes+(1<<20)-1)>>20;
        return plan;
    }
};

static execution::Decision finish(const string&, const string&, const Json& input,
                                  uint64_t pos, const execution::Tensor& result) {
    if (pos+1<input.at("steps").get<unsigned>()) {
        // Honor the scheduler's yield point and surface async errors before commit.
        check(cudaStreamSynchronize(0));
        return {"denoise",nullptr,1,"steps"};
    }
    std::vector<float> state(elements);
    check(cudaMemcpy(state.data(),result.data(),latent_bytes,cudaMemcpyDeviceToHost));
    std::vector<unsigned char> rgb;
    rgb.reserve(elements);
    for (size_t i=0;i<pixels;++i) for (size_t c=0;c<3;++c) {
        float v=state[i+pixels*c];
        require(std::isfinite(v),"non-finite image");
        rgb.push_back(std::lround((std::clamp(v,-1.f,1.f)+1)*127.5f));
    }
    return {"",Json{{"width",32},{"height",32},{"rgb",std::move(rgb)}},1,"steps"};
}
} // namespace ddpm

int main(int argc, char** argv) try {
    using namespace ddpm;
    if (argc==4 && string(argv[1])=="--inspect") {
        Denoise inspected{argv[2],argv[3]};
        std::cout << Json{{"files",{"config.json","scheduler_config.json",filename}},{"target",inspected.target()}} << '\n';
        return 0;
    }
    require(argc==1,"invalid arguments");
    auto pool=std::make_shared<muxrt::CudaFixedPool>();
    return muxrt::serve_model([&](const fs::path& root, const Json& plan) {
        auto domain=plan.at("compute").at(0).get<string>();
        Denoise program(root,root/"plugin.json",pool.get());
        auto expected=program.target();
        require(plan.at("execution_plan")==expected.at("execution_plan") &&
                plan.at("state_spec")==expected.at("state_spec"),"DDPM graph or state mismatch");
        require(plan.value("step_batch",Json::object()).value("diffuse",Json(1u))==program.graph.width,
                "DDPM batch width mismatch");
        execution::SessionMemory memory(plan,domain,pool,program.bytes,std::move(program.slots));
        return std::make_unique<execution::BatchedTensorModel>(plan,program.graph.ops,finish,
            execution::TensorModel::AllowReuse{},memory);
    }, pool.get());
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
