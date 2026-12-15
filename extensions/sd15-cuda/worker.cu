#include "pipeline.cuh"
#include <muxrt/model_worker.hpp>
#include <muxrt/cuda_fixed_pool.hpp>
#include <random>
#include <chrono>

namespace sd15 {
void validate(const fs::path& root) {
    auto text=metadata(root/"text_encoder/config.json");
    auto net=metadata(root/"unet/config.json");
    auto vae=metadata(root/"vae/config.json");
    require(text.at("hidden_act")=="quick_gelu" && text.at("num_attention_heads")==12 &&
            text.at("num_hidden_layers")==12 && text.at("max_position_embeddings")==77 &&
            text.at("layer_norm_eps")==1e-5,"expected SD 1.5 CLIP");
    require(net.at("sample_size")==64 && net.at("attention_head_dim")==8 &&
            net.at("block_out_channels")==Json({320,640,1280,1280}) &&
            net.at("cross_attention_dim")==768 && net.at("norm_num_groups")==32 &&
            net.at("norm_eps")==1e-5 && net.at("flip_sin_to_cos")==true &&
            net.at("freq_shift")==0 && net.at("center_input_sample")==false &&
            net.at("layers_per_block")==2 && net.at("act_fn")=="silu","expected SD 1.5 UNet");
    require(vae.at("sample_size")==512 && vae.at("latent_channels")==4 &&
            vae.at("norm_num_groups")==32 && vae.value("scaling_factor",0.18215)==0.18215 &&
            vae.at("block_out_channels")==Json({128,256,512,512}),"expected SD 1.5 VAE");
}

class Image final:public muxrt::Session {
    Pipeline& pipeline;
    std::vector<half> noise;
    string prompt,negative;
    Tensor latent,context;
    int index=0,steps;
    float guidance;
    bool cooperative;
    double slice_ms;
    UNet::State unet;
    VAE::State vae;
    static Json yielded(const char* phase,const char* next,int blocks=1) {
        return {{"phase",phase},{"work",{{"unit","blocks"},{"count",blocks}}},{"next_phase",next}};
    }
public:
    Image(Pipeline& model,const Json& input): pipeline(model),noise(16384) {
        cooperative=input.value("cooperative",false);
        slice_ms=input.value("slice_ms",0.);
        require(slice_ms>=0 && slice_ms<=100 && (!slice_ms || cooperative),
                "slice_ms requires cooperative mode and must be in [0,100]");
        prompt=input.at("prompt").get<string>();
        negative=input.value("negative_prompt","");
        require(prompt.size()<=4096 && negative.size()<=4096,"prompt too long");
        auto count=input.value("steps",Json(20u));
        require(count.is_number_unsigned() && count>=1 && count<=100,"expected 1 to 100 steps");
        steps=count.get<int>();
        guidance=input.value("guidance",7.5f);
        require(guidance>=1 && guidance<=30,"expected guidance from 1 to 30");
        if(input.contains("noise")) {
            require(!input.contains("seed"),"supply either noise or seed");
            auto& values=input.at("noise");
            require(values.is_array() && values.size()==noise.size(),"expected 16384 CHW noise values");
            for(size_t i=0;i<noise.size();i++) {
                float v=values[i].get<float>();
                if(!std::isfinite(v) || std::abs(v)>16) throw std::runtime_error("invalid noise");
                noise[i]=__float2half(v);
            }
        } else {
            auto seed=input.value("seed",Json(42u));
            require(seed.is_number_unsigned() && seed<=UINT32_MAX,"invalid seed");
            std::mt19937 rng(seed.get<unsigned>());
            std::normal_distribution<float> normal;
            for(auto& v:noise) v=__float2half(normal(rng));
        }
    }
    Json step() override { return step_with_budget(slice_ms); }
    Json step_with_budget(double budget_ms) override {
        using Clock=std::chrono::steady_clock;
        auto until=Clock::now()+std::chrono::duration<double,std::milli>(std::min(slice_ms,budget_ms));
        Json work={{"unit","steps"},{"count",1}};
        if(!context.data) {
            context=pipeline.condition(prompt,negative);
            latent=pipeline.noise(noise);
            return {{"phase","condition"},{"work",work},{"next_phase",cooperative?"unet_block":"denoise"}};
        }
        if(index<steps) {
            if(cooperative) {
                int blocks=0;
                while(!pipeline.denoise_block(unet,latent,context,index,steps,guidance)) {
                    ++blocks;
                    // Keep the final latent update a separate, predictable phase.
                    if(unet.block==20 || Clock::now()>=until)
                        return yielded("unet_block",unet.block==20 ? "denoise" : "unet_block",blocks);
                }
            } else pipeline.denoise(latent,context,index,steps,guidance);
            ++index;
            return {{"phase","denoise"},{"work",work},{"next_phase",index==steps?(cooperative?"vae_block":"decode_image"):(cooperative?"unet_block":"denoise")}};
        }
        if(cooperative) {
            int blocks=0;
            while(!pipeline.decode_block(vae,latent)) {
                ++blocks;
                if(vae.block==13 || Clock::now()>=until)
                    return yielded("vae_block",vae.block==13 ? "decode_image" : "vae_block",blocks);
            }
        }
        auto pixels=cooperative ? pipeline.pixels(vae.x) : pipeline.decode(latent);
        return {{"phase","decode_image"},{"work",work},
                {"output",{{"width",512},{"height",512},{"rgb",pixels}}}};
    }
};

class Model final:public muxrt::Model {
    Pipeline pipeline;
public:
    Model(muxrt::CudaFixedPool& pool,const fs::path& root):pipeline(root) {
        validate(root);
        pipeline.load([&](size_t n,const char* label){return pool.take(n,label);});
    }
    std::unique_ptr<muxrt::Session> open(string task,Json input) override {
        require(task=="text-to-image","expected text-to-image task");
        return std::make_unique<Image>(pipeline,input);
    }
};
}

int main(int argc,char** argv) try {
    using namespace sd15;
    if(argc==4 && string(argv[1])=="--inspect") {
        validate(argv[2]);
        Pipeline inspected{argv[2]};
        Json files={"model_index.json","scheduler/scheduler_config.json","tokenizer/merges.txt",
            "tokenizer/vocab.json","text_encoder/config.json","text_encoder/model.fp16.safetensors",
            "unet/config.json","unet/diffusion_pytorch_model.fp16.safetensors",
            "vae/config.json","vae/diffusion_pytorch_model.fp16.safetensors"};
        auto mib=muxrt::CudaFixedPool::resident_mib(inspected.bytes());
        Json target={{"max_sessions",1},{"resident_mib",{{"$device",mib},{"cpu:0",512}}},
                     {"work_mib",{{"$device",16}}},{"session_mib",Json::object()}};
        std::cout<<Json{{"files",files},{"target",target}}<<'\n';
        return 0;
    }
    require(argc==1,"invalid arguments");
    muxrt::CudaFixedPool pool;
    return muxrt::serve_model([&](const fs::path& root,const Json&) {
        return std::make_unique<Model>(pool,root);
    },&pool);
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
