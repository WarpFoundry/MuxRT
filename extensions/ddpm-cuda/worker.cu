#include "unet.cuh"
#include <muxrt/tensor_planner.hpp>
#include <muxrt/cuda_fixed_pool.hpp>
#include <array>
#include <random>

namespace ddpm {
namespace execution = muxrt::execution;
constexpr size_t pixels = 32*32;
constexpr size_t elements = 3*pixels;
constexpr size_t latent_bytes = elements*sizeof(float);

static Json target() {
    auto plan = Json::parse(R"({
        "max_sessions":2, "resident_mib":{"$device":1280,"cpu:0":256},
        "work_mib":{"$device":16}, "session_mib":{"$device":1},
        "state_spec":{"groups":[{"kind":"recurrent","layers":1,"dtype":"f32","format":"chw"}]},
        "execution_plan":{"version":1,"states":{"latent":{"group":0,"recovery":"replay"}},
            "tasks":{"diffuse":{"entry":"denoise","phases":{"denoise":{
                "nodes":[{"id":"image","op":"ddpm.update","reads":["latent"],"write":"latent"}],
                "next":["denoise"],"terminal":true
            }}}}}
    })");
    plan["state_spec"]["groups"][0]["bytes_per_seq"] = latent_bytes;
    return plan;
}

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

// Weights and activation scratch are shared by the serialized worker. Each
// cursor owns two disjoint latent buffers for committed and pending values.
struct Denoise {
    UNet net;
    std::array<float,1000> alpha;
    Denoise(muxrt::CudaFixedPool& pool, const fs::path& root) : net(root) {
        net.load(pool,root);
        double product=1;
        for (int i=0;i<1000;++i) alpha[i]=product*=1-(0.0001+i*0.0199/999);
    }

    void update(const execution::TensorModel::Frame& f, float* x) {
        const auto& steps=f.request.at("steps");
        require(steps.is_number_unsigned() && steps>=1 && steps<=50 && f.position<steps.get<unsigned>(),
                "expected 1 to 50 steps");
        const int count=steps.get<int>(), stride=1000/count;
        const int t=(count-int(f.position)-1)*stride;
        if (!f.position) {
            auto state=initial(f.request);
            check(cudaMemcpy(x,state.data(),latent_bytes,cudaMemcpyHostToDevice));
        } else {
            const auto& prior=f.state(0).value();
            check(cudaMemcpyAsync(x,prior.data(),latent_bytes,cudaMemcpyDeviceToDevice));
        }
        auto noise=net.predict(x,t);
        advance<<<12,256>>>(x,noise,alpha[t],t ? alpha[t-stride] : 1.f);
        check(cudaGetLastError());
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
        UNet inspected{argv[2]};
        std::cout << Json{{"files",{"config.json","scheduler_config.json",filename}},{"target",target()}} << '\n';
        return 0;
    }
    require(argc==1,"invalid arguments");
    auto pool=std::make_shared<muxrt::CudaFixedPool>();
    return muxrt::serve_model([&](const fs::path& root, const Json& plan) {
        auto domain=plan.at("compute").at(0).get<string>();
        execution::SessionMemory memory(plan,domain,pool,2*latent_bytes);
        auto op=std::make_shared<Denoise>(*pool,root);
        execution::TensorRegistry ops(std::make_shared<execution::TensorProfiles>(
            2, [](const Json&,uint64_t) { return execution::Shape{3,32,32}; }));
        ops.add("ddpm.update","",[](const execution::ShapeContext& c) {
            return execution::TensorSpec(execution::DType::F32,c.domain,{3,32,32});
        },{{"cuda",[](auto&,auto&) { return true; },
            [op](const auto& f, const auto&, void* out) { op->update(f,static_cast<float*>(out)); }}});
        return std::make_unique<execution::TensorModel>(plan,ops,finish,
            execution::TensorModel::AllowReuse{},memory);
    }, pool.get());
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
