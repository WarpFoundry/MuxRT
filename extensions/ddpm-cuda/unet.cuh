#pragma once
#include "ops.cuh"
#include <nlohmann/json.hpp>
#include <fstream>
#include <filesystem>
#include <map>

namespace ddpm {
using Json=nlohmann::json;
using std::string;
namespace fs=std::filesystem;
inline void require(bool ok, const string& reason) {
    if (!ok) throw std::runtime_error(reason);
}
constexpr size_t capacity=64*1024*1024;
constexpr auto filename="diffusion_pytorch_model.safetensors";

struct Tensor {
    float* p;
    int channels, side;
    int pixels() const { return side*side; }
    int size() const { return channels*pixels(); }
};

// A single instance owns the workspace. The shape-only walk at inspection
// uses the same layer sequence and validates every operand without CUDA.
class UNet {
    Json meta;
    float *weights=nullptr, *arena=nullptr, *columns=nullptr;
    size_t cursor=0, bytes=0, offset=0;

    float* take(int n) {
        require(n>0 && cursor+n<=capacity,"UNet workspace exhausted");
        cursor+=n;
        return arena ? arena+cursor-n : nullptr;
    }
    const float* param(const string& name, Json shape) const {
        const auto& item=meta.at(name);
        auto bounds=item.at("data_offsets");
        require(item.at("dtype")=="F32" && item.at("shape")==shape && bounds.is_array() &&
                bounds.size()==2 && bounds[0].is_number_unsigned() && bounds[1].is_number_unsigned(),
                "invalid tensor "+name);
        size_t begin=bounds[0], end=bounds[1], length=sizeof(float);
        for (const auto& d:shape) length*=d.get<unsigned>();
        require(begin%4==0 && begin<end && end<=bytes && end-begin==length,"bad range "+name);
        return weights ? weights+begin/4 : nullptr;
    }
    Tensor project(const string& name, Tensor x, int out, int kernel=0, int stride=1,
                   float* skip=nullptr, bool activate=false) {
        Json shape={out,x.channels};
        if (kernel) { shape.push_back(kernel); shape.push_back(kernel); }
        auto w=param(name+".weight",shape), bias=param(name+".bias",{out});
        int side=x.side/stride, pixels=side*side;
        int in=x.channels*(kernel==3 ? 9 : 1);
        float* dest=take(out*pixels);
        if (arena) {
            auto input=x.p;
            if (kernel==3) {
                require(in*pixels<=512*9*1024,"convolution too large");
                unfold<<<(in*pixels+255)/256,256>>>(input,columns,x.side,stride,in*pixels);
                input=columns;
            }
            gemm<<<dim3((pixels+31)/32,(out+63)/64),dim3(32,8)>>>(
                w,input,dest,bias,out,in,pixels,skip,activate);
        }
        return {dest,out,side};
    }
    Tensor normalize(const string& name, Tensor x, bool activate=true, float* t=nullptr) {
        auto g=param(name+".weight",{x.channels}), b=param(name+".bias",{x.channels});
        auto y=take(x.size());
        if (arena) norm<<<32,256>>>(x.p,y,g,b,x.size()/32,x.pixels(),activate,t);
        return {y,x.channels,x.side};
    }
    Tensor residual(const string& name, Tensor x, int out, Tensor time) {
        auto h=project(name+".conv1",normalize(name+".norm1",x),out,3);
        auto t=project(name+".time_emb_proj",time,out);
        auto y=normalize(name+".norm2",h,true,t.p);
        auto skip=x.channels==out ? x : project(name+".conv_shortcut",x,out,1);
        return project(name+".conv2",y,out,3,1,skip.p);
    }
    Tensor attention(const string& name, Tensor x) {
        require(x.channels==256 && x.pixels()<=256,"unsupported attention dimensions");
        auto h=normalize(name+".group_norm",x,false);
        auto q=project(name+".query",h,256), k=project(name+".key",h,256);
        auto v=project(name+".value",h,256);
        if (arena) attend<<<x.pixels(),256>>>(q.p,k.p,v.p,h.p,x.pixels());
        return project(name+".proj_attn",h,256,0,1,x.p);
    }
public:
    explicit UNet(const fs::path& root) {
        auto read=[&](const char* name) {
            require(fs::file_size(root/name)<65536,"oversized configuration");
            return Json::parse(std::ifstream(root/name));
        };
        auto c=read("config.json"), s=read("scheduler_config.json");
        require(c.at("_class_name")=="UNet2DModel" && c.at("sample_size")==32 &&
                c.at("layers_per_block")==2 && c.at("norm_num_groups")==32 &&
                c.at("block_out_channels")==Json::array({128,256,256,256}) &&
                c.at("downsample_padding")==0 && c.at("act_fn")=="silu" &&
                c.at("freq_shift")==1 && c.at("flip_sin_to_cos")==false &&
                c.at("norm_eps")==1e-6 && c.at("attention_head_dim").is_null() &&
                c.at("center_input_sample")==false && c.at("time_embedding_type")=="positional" &&
                c.at("down_block_types")==Json::array({"DownBlock2D","AttnDownBlock2D","DownBlock2D","DownBlock2D"}) &&
                c.at("up_block_types")==Json::array({"UpBlock2D","UpBlock2D","AttnUpBlock2D","UpBlock2D"}) &&
                s.at("beta_start")==0.0001 && s.at("beta_end")==0.02 &&
                s.at("beta_schedule")=="linear" && s.at("num_train_timesteps")==1000 &&
                s.at("clip_sample")==true && s.at("trained_betas").is_null(),"unsupported DDPM configuration");
        std::ifstream file(root/filename,std::ios::binary);
        uint64_t size=0;
        file.read(reinterpret_cast<char*>(&size),8);
        require(file && size>0 && size<=1048576,"bad tensor header");
        string header(size,' ');
        require(bool(file.read(header.data(),size)),"short tensor header");
        meta=Json::parse(header);
        offset=8+size;
        require(fs::file_size(root/filename)==143020084,"expected CIFAR-10 checkpoint");
        bytes=fs::file_size(root/filename)-offset;
        predict(nullptr,0);
    }
    template<class Pool> void load(Pool& pool, const fs::path& root) {
        weights=static_cast<float*>(pool.take(bytes,"UNet"));
        arena=static_cast<float*>(pool.take(4*capacity,"activations"));
        columns=static_cast<float*>(pool.take(512*9*1024*4,"convolution"));
        std::ifstream file(root/filename,std::ios::binary);
        file.seekg(offset);
        std::vector<char> chunk(4<<20);
        for (size_t i=0; i<bytes; i+=chunk.size()) {
            size_t n=std::min(chunk.size(),bytes-i);
            require(bool(file.read(chunk.data(),n)),"truncated weights");
            check(cudaMemcpy(weights+i/4,chunk.data(),n,cudaMemcpyHostToDevice));
        }
    }
    float* predict(float* image, int t) {
        cursor=0;
        Tensor time{take(128),128,1};
        if (arena) {
            float code[128];
            for (int i=0;i<64;++i) {
                float angle=t*expf(-logf(10000.f)*i/63.f);
                code[i]=sinf(angle); code[i+64]=cosf(angle);
            }
            check(cudaMemcpy(time.p,code,sizeof(code),cudaMemcpyHostToDevice));
        }
        for (int i=1;i<=2;++i)
            time=project("time_embedding.linear_"+std::to_string(i),time,512,0,1,nullptr,true);
        auto x=project("conv_in",{image,3,32},128,3);
        std::vector<Tensor> stored{x};
        for (int i=0;i<4;++i) {
            string p="down_blocks."+std::to_string(i)+".";
            for (int j=0;j<2;++j) {
                x=residual(p+"resnets."+std::to_string(j),x,i ? 256 : 128,time);
                if (i==1) x=attention(p+"attentions."+std::to_string(j),x);
                stored.push_back(x);
            }
            if (i<3) {
                x=project(p+"downsamplers.0.conv",x,x.channels,3,2);
                stored.push_back(x);
            }
        }
        x=residual("mid_block.resnets.0",x,256,time);
        x=attention("mid_block.attentions.0",x);
        x=residual("mid_block.resnets.1",x,256,time);
        for (int i=0;i<4;++i) {
            string p="up_blocks."+std::to_string(i)+".";
            for (int j=0;j<3;++j) {
                auto skip=stored.back(); stored.pop_back();
                require(x.side==skip.side,"UNet skip mismatch");
                auto joined=take(x.size()+skip.size());
                if (arena) {
                    check(cudaMemcpyAsync(joined,x.p,4*x.size(),cudaMemcpyDeviceToDevice));
                    check(cudaMemcpyAsync(joined+x.size(),skip.p,4*skip.size(),cudaMemcpyDeviceToDevice));
                }
                x=residual(p+"resnets."+std::to_string(j),{joined,x.channels+skip.channels,x.side},
                           i==3 ? 128 : 256,time);
                if (i==2) x=attention(p+"attentions."+std::to_string(j),x);
            }
            if (i<3) {
                auto up=take(4*x.size());
                if (arena) nearest<<<(4*x.size()+255)/256,256>>>(x.p,up,x.side,4*x.size());
                x=project(p+"upsamplers.0.conv",{up,x.channels,x.side*2},x.channels,3);
            }
        }
        return project("conv_out",normalize("conv_norm_out",x),3,3).p;
    }
};
} // namespace ddpm
