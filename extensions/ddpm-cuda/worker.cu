#include "unet.cuh"
#include <muxrt/model_worker.hpp>
#include <muxrt/cuda_fixed_pool.hpp>
#include <random>

namespace ddpm {
class Denoise final : public muxrt::Model {
    UNet net;
    float* device;
    float alpha[1000];
    struct Image final : muxrt::Session {
        Denoise& model;
        int remaining, stride;
        std::vector<float> state;
        Image(Denoise& owner, const Json& input) : model(owner), state(3072) {
            const auto& steps=input.at("steps");
            require(steps.is_number_unsigned() && steps>=1 && steps<=50,"expected 1 to 50 steps");
            remaining=steps.get<int>(); stride=1000/remaining;
            if (input.contains("noise")) {
                require(input.at("noise").is_array() && input.at("noise").size()==state.size(),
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
        }
        Json step() override {
            int t=(remaining-1)*stride;
            auto x=model.device;
            check(cudaMemcpy(x,state.data(),4*state.size(),cudaMemcpyHostToDevice));
            auto noise=model.net.predict(x,t);
            advance<<<12,256>>>(x,noise,model.alpha[t],t ? model.alpha[t-stride] : 1.f);
            check(cudaGetLastError());
            check(cudaMemcpy(state.data(),x,4*state.size(),cudaMemcpyDeviceToHost));
            Json reply={{"phase","denoise"},{"work",{{"unit","steps"},{"count",1}}}};
            if (--remaining) reply["next_phase"]="denoise";
            else {
                std::vector<unsigned char> rgb;
                for (int i=0;i<1024;++i) for (int c=0;c<3;++c) {
                    float v=state[i+1024*c];
                    require(std::isfinite(v),"non-finite image");
                    rgb.push_back(std::lround((std::clamp(v,-1.f,1.f)+1)*127.5f));
                }
                reply["output"]={{"width",32},{"height",32},{"rgb",rgb}};
            }
            return reply;
        }
    };
public:
    Denoise(muxrt::CudaFixedPool& pool, const fs::path& root) : net(root) {
        net.load(pool,root);
        device=static_cast<float*>(pool.take(3072*4,"latent"));
        double product=1;
        for (int i=0;i<1000;++i) alpha[i]=product*=1-(0.0001+i*0.0199/999);
    }
    std::unique_ptr<muxrt::Session> open(string task, Json input) override {
        require(task=="diffuse","expected diffuse task");
        return std::make_unique<Image>(*this,input);
    }
};
}

int main(int argc, char** argv) try {
    using namespace ddpm;
    if (argc==4 && string(argv[1])=="--inspect") {
        UNet inspected{argv[2]};
        Json target={{"max_sessions",2},{"resident_mib",{{"$device",1280},{"cpu:0",256}}},
                     {"work_mib",{{"$device",16}}},{"session_mib",Json::object()}};
        std::cout << Json{{"files",{"config.json","scheduler_config.json",filename}},{"target",target}} << '\n';
        return 0;
    }
    require(argc==1,"invalid arguments");
    muxrt::CudaFixedPool pool;
    return muxrt::serve_model([&](const fs::path& root, const Json&) {
        return std::make_unique<Denoise>(pool,root);
    }, &pool);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
